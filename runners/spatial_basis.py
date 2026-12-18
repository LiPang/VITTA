"""Exact physical-operator Gram construction with bounded basis batches."""

from __future__ import annotations

import time

import torch
from tqdm import tqdm


class SpatialSingularBasis:
    """Build the exact spatial Gram matrix and its numerical singular basis."""

    def __init__(
        self,
        downsampler,
        *,
        channels: int,
        device: torch.device | str,
        dtype: torch.dtype = torch.float32,
        gram_chunk_size: int = 16,
        eigenvalue_rtol: float = 1e-8,
        show_progress: bool = True,
    ) -> None:
        self.downsampler = downsampler
        self.channels = int(channels)
        self.device = torch.device(device)
        self.dtype = dtype
        self.hr_shape = tuple(downsampler.hr_shape)
        self.lr_shape = tuple(downsampler.lr_shape)
        self.hr_count = int(self.hr_shape[0] * self.hr_shape[1])
        self.lr_count = int(self.lr_shape[0] * self.lr_shape[1])
        self.precision_floor = 1e-12
        if self.channels <= 0:
            raise ValueError("The spectral channel count must be positive")
        if int(gram_chunk_size) <= 0:
            raise ValueError("The Gram construction chunk size must be positive")
        if not 0.0 < float(eigenvalue_rtol) < 1.0:
            raise ValueError("The eigenvalue relative tolerance must lie in (0, 1)")
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        setup_start = time.perf_counter()
        with torch.no_grad():
            # A chunk contains independent one-channel basis images. Neither
            # the full LR-by-HR operator nor any HR singular basis is stored.
            gram = torch.empty(
                self.lr_count,
                self.lr_count,
                device=self.device,
                dtype=torch.float64,
            )
            self.device = gram.device
            chunks = range(0, self.lr_count, int(gram_chunk_size))
            for start in tqdm(
                chunks,
                desc="Known-operator spatial Gram",
                disable=not show_progress,
            ):
                end = min(start + int(gram_chunk_size), self.lr_count)
                basis = torch.zeros(
                    end - start,
                    self.lr_count,
                    device=self.device,
                    dtype=self.dtype,
                )
                basis[
                    torch.arange(end - start, device=self.device),
                    torch.arange(start, end, device=self.device),
                ] = 1.0
                basis_lr = basis.reshape(end - start, 1, *self.lr_shape)
                applied = downsampler.forward_chw(
                    downsampler.backproject_chw(basis_lr)
                ).reshape(end - start, self.lr_count)
                gram[:, start:end] = applied.transpose(0, 1).double()
            symmetry_residual = torch.linalg.vector_norm(gram - gram.T) / (
                torch.linalg.vector_norm(gram).clamp_min(1e-30)
            )
            gram = 0.5 * (gram + gram.T)
            eigenvalues, eigenvectors = torch.linalg.eigh(gram)
            maximum_eigenvalue = eigenvalues[-1]
            if not bool(torch.isfinite(eigenvalues).all().item()):
                raise ValueError("The physical operator Gram spectrum is not finite")
            if float(maximum_eigenvalue.item()) <= 0.0:
                raise ValueError("The physical operator has no positive singular modes")
            if float(eigenvalues[0].item()) < -1e-5 * float(maximum_eigenvalue.item()):
                raise ValueError(
                    "The physical operator Gram matrix is materially indefinite; "
                    "check that the supplied backprojector is its adjoint"
                )
            threshold = float(eigenvalue_rtol) * maximum_eigenvalue
            retained = eigenvalues > threshold
            self.rank = int(torch.count_nonzero(retained).item())
            positive_eigenvalues = eigenvalues[retained]
            vectors = eigenvectors[:, retained]
            orthogonality_residual = torch.linalg.vector_norm(
                vectors.T @ vectors
                - torch.eye(self.rank, device=self.device, dtype=torch.float64)
            ) / max(float(self.rank) ** 0.5, 1.0)
            self.gram = gram.detach()
            self.left_vectors = vectors.to(dtype=self.dtype).contiguous()
            self.singular_values = positive_eigenvalues.sqrt().to(
                dtype=self.dtype
            ).contiguous()
            self._left_over_s = (
                self.left_vectors / self.singular_values.unsqueeze(0)
            ).contiguous()
            self._squared_left = self.left_vectors.square()
            modal_probe = torch.cos(
                0.5 * torch.arange(self.rank, device=self.device, dtype=self.dtype)
            )
            probe_lr = (self._left_over_s @ modal_probe).reshape(1, 1, *self.lr_shape)
            recovered_probe = downsampler.forward_chw(
                downsampler.backproject_chw(probe_lr)
            ).reshape(self.lr_count) @ self._left_over_s
            mode_reconstruction_residual = torch.linalg.vector_norm(
                recovered_probe - modal_probe
            ) / torch.linalg.vector_norm(modal_probe).clamp_min(1e-30)
            hr_ones = torch.ones(
                1, 1, *self.hr_shape, device=self.device, dtype=self.dtype
            )
            self._affine_offset_lr = downsampler.forward_chw(hr_ones)[0, 0]
            self.observation_modes = None
            self.noise_std_over_s = None
            self.observed_mode_mask = None
            self._conditioning_enabled = False
            self._zero_precision_count = 0
            self._observed_mode_count = 0
            self._refresh_count = 0
            self._uses_reliability_precision = False
            self._projection_stats = {}
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.setup_stats = {
            "linear_bridge_setup_seconds": float(time.perf_counter() - setup_start),
            "linear_bridge_spatial_rank": int(self.rank),
            "linear_bridge_lr_spatial_dims": int(self.lr_count),
            "linear_bridge_hr_spatial_dims": int(self.hr_count),
            "linear_bridge_gram_chunk_size": int(gram_chunk_size),
            "linear_bridge_eigenvalue_rtol": float(eigenvalue_rtol),
            "linear_bridge_eigenvalue_min": float(eigenvalues[0].item()),
            "linear_bridge_retained_eigenvalue_min": float(
                positive_eigenvalues[0].item()
            ),
            "linear_bridge_eigenvalue_max": float(maximum_eigenvalue.item()),
            "linear_bridge_gram_symmetry_relative_error": float(
                symmetry_residual.item()
            ),
            "linear_bridge_left_orthogonality_relative_error": float(
                orthogonality_residual.item()
            ),
            "linear_bridge_project_lift_relative_error": float(
                mode_reconstruction_residual.item()
            ),
        }

    def _validate_bchw(self, value: torch.Tensor) -> None:
        if value.ndim != 4:
            raise ValueError("The linear bridge expects explicit BCHW tensors")
        if tuple(value.shape[1:]) != (self.channels, *self.hr_shape):
            raise ValueError("The bridge tensor does not match its spectral/HR shape")
        if value.device != self.device or value.dtype != self.dtype:
            raise ValueError("The bridge tensor must use its configured device and dtype")

