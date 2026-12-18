"""Exact physical-operator Gram construction with bounded basis batches."""

from __future__ import annotations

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
        self.lr_count = int(self.lr_shape[0] * self.lr_shape[1])
        if self.channels <= 0:
            raise ValueError("The spectral channel count must be positive")
        if int(gram_chunk_size) <= 0:
            raise ValueError("The Gram construction chunk size must be positive")
        if not 0.0 < float(eigenvalue_rtol) < 1.0:
            raise ValueError("The eigenvalue relative tolerance must lie in (0, 1)")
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
            self.gram = gram.detach()
            self.left_vectors = vectors.to(dtype=self.dtype).contiguous()
            self.singular_values = positive_eigenvalues.sqrt().to(
                dtype=self.dtype
            ).contiguous()
            self._left_over_s = (
                self.left_vectors / self.singular_values.unsqueeze(0)
            ).contiguous()
            hr_ones = torch.ones(
                1, 1, *self.hr_shape, device=self.device, dtype=self.dtype
            )
            self._affine_offset_lr = downsampler.forward_chw(hr_ones)[0, 0]
            self.observation_modes = None
            self.noise_std_over_s = None
            self.observed_mode_mask = None
            self._conditioning_enabled = False

    def _validate_bchw(self, value: torch.Tensor) -> None:
        if value.ndim != 4:
            raise ValueError("The linear bridge expects explicit BCHW tensors")
        if tuple(value.shape[1:]) != (self.channels, *self.hr_shape):
            raise ValueError("The bridge tensor does not match its spectral/HR shape")
        if value.device != self.device or value.dtype != self.dtype:
            raise ValueError("The bridge tensor must use its configured device and dtype")
