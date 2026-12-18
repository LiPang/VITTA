"""Exact reliability-whitened singular channels for a known spatial operator.

For each band, A = W D, W = diag(sqrt(precision_01) / 2), b = W (2 y - D 1).
The full weighted LR Gram is diagonalized when its weights change. F = W U/S
applies V.T through D and V through D.T without storing an HR singular basis.
Orthogonal-row operators use DDS2M's analytic independent-block principle.
"""

from __future__ import annotations

import torch
from tqdm import tqdm

from runners.reliability_bridge import observed_reliability_three_case_bridge_update
from runners.spatial_basis import SpatialSingularBasis


class LinearObservationBridge(SpatialSingularBasis):
    """Stream exact weighted singular channels through the shared bridge."""

    def __init__(self, downsampler, *, channels, device, dtype=torch.float32,
                 gram_chunk_size=16, eigenvalue_rtol=1e-12, show_progress=True,
                 band_chunk_size=4, gpu_cache_mb=256.0, eigh_dtype="auto"):
        if int(band_chunk_size) < 1 or float(gpu_cache_mb) < 0:
            raise ValueError("The band chunk must be positive and the GPU cache nonnegative")
        if eigh_dtype not in {"auto", "float64"}:
            raise ValueError("The weighted eigensolver must use auto or float64 precision")
        super().__init__(downsampler, channels=channels, device=device, dtype=dtype,
                         gram_chunk_size=gram_chunk_size, eigenvalue_rtol=eigenvalue_rtol,
                         show_progress=show_progress)
        self.physical_rank = self.rank
        self.rank = self.lr_count
        self.band_chunk_size = int(band_chunk_size)
        self.gpu_cache_mb = float(gpu_cache_mb)
        self.eigh_dtype = str(eigh_dtype)
        self.eigenvalue_rtol = float(eigenvalue_rtol)
        self.show_progress = bool(show_progress)
        self._unit_factors = torch.zeros(self.lr_count, self.rank, device=self.device, dtype=self.dtype)
        self._unit_factors[:, :self.physical_rank] = self._left_over_s
        self._unit_singulars = torch.zeros(self.rank, device=self.device, dtype=self.dtype)
        self._unit_singulars[:self.physical_rank] = self.singular_values
        self._weighted_singulars = self._unit_singulars.expand(self.channels, -1).clone()
        self.observed_mode_mask = self._weighted_singulars > 0
        self._factor_cache = None
        self._cache_kind = "shared"
        self._cached_precision = None
        diagonal = self.gram.diagonal()
        self._orthogonal_rows = bool(torch.count_nonzero(self.gram - torch.diag(diagonal)).item() == 0)
        self._row_norm = diagonal.clamp_min(0).sqrt().to(dtype=self.dtype)
        self._row_inverse = torch.where(self._row_norm > 0, self._row_norm.reciprocal(), 0)

    def _allocate_cache(self):
        shape = (self.channels, self.lr_count, self.rank)
        byte_count = self.channels * self.lr_count * self.rank * torch.empty((), dtype=self.dtype).element_size()
        use_gpu = self.device.type == "cuda" and byte_count <= self.gpu_cache_mb * 2**20
        location = self.device if use_gpu else torch.device("cpu")
        if self._factor_cache is None or self._factor_cache.device != location:
            self._factor_cache = torch.empty(shape, device=location, dtype=self.dtype,
                                             pin_memory=location.type == "cpu" and self.device.type == "cuda")
        self._cache_kind = "per_band_cuda" if use_gpu else "per_band_cpu"

    def _factor_chunks(self):
        for start in range(0, self.channels, self.band_chunk_size):
            end = min(start + self.band_chunk_size, self.channels)
            if self._cache_kind == "shared":
                factors = self._unit_factors.unsqueeze(0).expand(end - start, -1, -1)
            else:
                factors = self._factor_cache[start:end].to(device=self.device, non_blocking=True)
            yield start, end, factors

    def _weighted_band(self, precision, *, force_double=False):
        active = torch.nonzero(precision > 0).flatten()
        factor = torch.zeros(self.lr_count, self.rank, device=self.device, dtype=self.dtype)
        singulars = torch.zeros(self.rank, device=self.device, dtype=self.dtype)
        if active.numel() == 0:
            return factor, singulars
        gram = self.gram if active.numel() == self.lr_count else self.gram[active[:, None], active[None, :]]
        root = (precision[active].double() / 4.0).sqrt()
        weighted = root[:, None] * gram * root[None, :]
        scale = weighted.diagonal().max()
        if float(scale.item()) <= 0:
            return factor, singulars
        normalized = weighted / scale
        use_double = force_double or self.dtype == torch.float64 or self.eigh_dtype == "float64"
        values, vectors = torch.linalg.eigh(normalized if use_double else normalized.float())
        # Rank-deficient or poorly conditioned spectra need double precision.
        if not use_double and float(values[0].item()) <= 1e-4 * float(values[-1].item()):
            values, vectors = torch.linalg.eigh(normalized)
            use_double = True
        if not bool(torch.isfinite(values).all().item()):
            raise ValueError("The weighted Gram spectrum is not finite")
        if float(values[0].item()) < -1e-7 * float(values[-1].item()):
            raise ValueError("The weighted Gram is materially indefinite; check the physical adjoint")
        retained = values > self.eigenvalue_rtol * values[-1]
        count = int(retained.sum().item())
        scales = (values[retained].double() * scale).sqrt()
        local_factor = (root[:, None] * vectors[:, retained].double() / scales).to(dtype=self.dtype)
        factor[active, :count] = local_factor
        singulars[:count] = scales.to(dtype=self.dtype)
        probe = torch.cos(torch.arange(count, device=self.device, dtype=self.dtype))
        recovered = local_factor.T @ (gram.to(dtype=self.dtype) @ (local_factor @ probe))
        error = torch.linalg.vector_norm(recovered - probe) / torch.linalg.vector_norm(probe).clamp_min(1e-30)
        if float(error.item()) > (2e-4 if self.dtype == torch.float32 else 1e-7):
            if not use_double:
                return self._weighted_band(precision, force_double=True)
            raise ValueError("Weighted singular vectors failed the physical project/lift check")
        return factor, singulars

    @torch.no_grad()
    def refresh(self, observation_hwc, precision_hwc=None):
        """Freeze an exact whitened operator for the current VEM precision."""
        expected = (*self.lr_shape, self.channels)
        if observation_hwc.ndim != 3 or tuple(observation_hwc.shape) != expected:
            raise ValueError("The observation must have its declared LR HWC shape")
        observation = observation_hwc.detach().to(device=self.device, dtype=self.dtype)
        if not bool(torch.isfinite(observation).all().item()):
            raise ValueError("The LR observation must be finite")
        if precision_hwc is None:
            precision = torch.full_like(observation, 4.0)
        else:
            if precision_hwc.ndim != 3 or tuple(precision_hwc.shape) != expected:
                raise ValueError("The LR precision and observation must share their declared shape")
            precision = precision_hwc.detach().to(device=self.device, dtype=self.dtype)
            if not bool(torch.isfinite(precision).all().item()) or bool((precision < 0).any().item()):
                raise ValueError("The observation precision must be finite and nonnegative")
        precision_cr = precision.permute(2, 0, 1).reshape(self.channels, self.lr_count)
        changed = self._cached_precision is None or not torch.equal(precision_cr, self._cached_precision)
        if changed:
            if self._orthogonal_rows:
                self._cache_kind = "orthogonal_rows"
                self._weighted_singulars = precision_cr.sqrt() * 0.5 * self._row_norm
            elif bool((precision_cr == precision_cr[:, :1]).all().item()):
                self._cache_kind = "shared"
                self._weighted_singulars = precision_cr[:, :1].sqrt() * 0.5 * self._unit_singulars
            else:
                self._allocate_cache()
                for band in tqdm(range(self.channels), desc="Exact whitened LR SVD", unit="band", disable=not self.show_progress):
                    factor, singulars = self._weighted_band(precision_cr[band])
                    self._factor_cache[band].copy_(factor)
                    self._weighted_singulars[band] = singulars
            self._cached_precision = precision_cr.clone()
        self.observed_mode_mask = self._weighted_singulars > 0
        self.noise_std_over_s = torch.where(self.observed_mode_mask, self._weighted_singulars.reciprocal(), 0)
        y_diffusion = (2.0 * observation - self._affine_offset_lr[..., None]).permute(2, 0, 1).reshape(self.channels, self.lr_count)
        self.observation_modes = self._project_lr(y_diffusion.unsqueeze(0))[0]
        self._observed_mode_count = int(self.observed_mode_mask.sum().item())
        self._conditioning_enabled = self._observed_mode_count > 0

    def _project_lr(self, values):
        if self._cache_kind == "orthogonal_rows":
            return values * self._row_inverse * self.observed_mode_mask
        projected = torch.empty(*values.shape[:-1], self.rank, device=self.device, dtype=self.dtype)
        for start, end, factor in self._factor_chunks():
            projected[:, start:end] = torch.einsum("bcm,cmr->bcr", values[:, start:end], factor)
        return projected * self.observed_mode_mask

    @torch.no_grad()
    def step(self, x0_bchw, estimated_noise_bchw, sigma_next, eta_c):
        """Apply the shared transition while streaming each band's basis once."""
        self._validate_bchw(x0_bchw)
        self._validate_bchw(estimated_noise_bchw)
        if x0_bchw.shape != estimated_noise_bchw.shape:
            raise ValueError("The endpoint and estimated noise must share BCHW shape")
        if self.observation_modes is None:
            raise RuntimeError("Refresh the observation before sampling")
        if not 0.0 <= float(eta_c) <= 1.0:
            raise ValueError("The bridge stochasticity must lie in [0, 1]")
        sigma = torch.as_tensor(sigma_next, device=self.device, dtype=self.dtype)
        if sigma.numel() != 1 or not bool(torch.isfinite(sigma).all().item()) or float(sigma.item()) < 0:
            raise ValueError("The next diffusion sigma must be a finite nonnegative scalar")
        sigma = sigma.reshape(())
        if float(sigma.item()) == 0:
            return x0_bchw.detach().clone()
        gaussian_noise_bchw = torch.randn_like(x0_bchw)
        deterministic_std = sigma * (1.0 - float(eta_c)**2)**0.5
        ambient = x0_bchw + deterministic_std * estimated_noise_bchw + sigma * float(eta_c) * gaussian_noise_bchw
        if not self._conditioning_enabled:
            return ambient
        batch = x0_bchw.shape[0]
        inputs = [x0_bchw, ambient]
        if float(eta_c) != 1.0:
            inputs.append(estimated_noise_bchw)
        lr_values = self.downsampler.forward_chw(torch.cat(inputs, dim=0)).reshape(len(inputs), batch, self.channels, self.lr_count)
        lr_correction = torch.empty(batch, self.channels, self.lr_count, device=self.device, dtype=self.dtype)
        chunks = ((0, self.channels, None),) if self._cache_kind == "orthogonal_rows" else self._factor_chunks()
        for start, end, factor in chunks:
            mask = self.observed_mode_mask[start:end]
            modes = (lr_values[:, :, start:end] * self._row_inverse if factor is None
                     else torch.einsum("kbcm,cmr->kbcr", lr_values[:, :, start:end], factor)) * mask
            endpoint = modes[0].reshape(batch, -1)
            ambient_modes = modes[1]
            et_modes = modes[2].reshape(batch, -1) if len(inputs) == 3 else torch.zeros_like(endpoint)
            singulars = self._weighted_singulars[start:end].reshape(-1)
            observation = self.observation_modes[start:end].reshape(1, -1).expand(batch, -1)
            next_modes = observed_reliability_three_case_bridge_update(
                endpoint, sigma, singulars, observation,
                self.noise_std_over_s[start:end].reshape(-1), (observation - endpoint) * singulars,
                eta_c, et_v=et_modes, observed_mask=mask.reshape(-1), streaming=True)
            correction = (next_modes.reshape(batch, end - start, self.rank) - ambient_modes) * mask
            lr_correction[:, start:end] = (correction * self._row_inverse if factor is None
                                          else torch.einsum("bcr,cmr->bcm", correction, factor))
        result = ambient + self.downsampler.backproject_chw(lr_correction.reshape(batch, self.channels, *self.lr_shape))
        return result
