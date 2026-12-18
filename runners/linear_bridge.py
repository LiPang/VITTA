"""Exact reliability-whitened singular channels for a known spatial operator.

For each band, A = W D, W = diag(sqrt(precision_01) / 2), b = W (2 y - D 1).
The full weighted LR Gram is diagonalized when its weights change. F = W U/S
applies V.T through D and V through D.T without storing an HR singular basis.
Orthogonal-row operators use DDS2M's analytic independent-block principle.
"""

from __future__ import annotations

import time

import torch
from tqdm import tqdm

from runners.reliability_bridge import _bridge_stats, observed_reliability_three_case_bridge_update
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
        self._eigh_count = 0
        self._double_count = 0
        self._max_probe_error = 0.0
        self._refresh_seconds = 0.0
        diagonal = self.gram.diagonal()
        self._orthogonal_rows = bool(torch.count_nonzero(self.gram - torch.diag(diagonal)).item() == 0)
        self._row_norm = diagonal.clamp_min(0).sqrt().to(dtype=self.dtype)
        self._row_inverse = torch.where(self._row_norm > 0, self._row_norm.reciprocal(), 0)
        self.setup_stats.update({
            "linear_bridge_spatial_rank": self.physical_rank,
            "linear_bridge_covariance_projection": "exact_precision_whitened_operator",
            "linear_bridge_covariance_cross_terms_retained": True,
            "linear_bridge_measurement_center": "raw_lrms",
            "linear_bridge_affine_offset": "D_of_hr_ones",
            "linear_bridge_precision_floor": 0.0,
            "linear_bridge_zero_precision_policy": "remove_only_unobserved_weighted_rows",
            "linear_bridge_eigh_dtype": self.eigh_dtype,
            "linear_bridge_band_chunk_size": self.band_chunk_size,
            "linear_bridge_gpu_cache_mb": self.gpu_cache_mb,
        })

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
        self._eigh_count += 1
        # Rank-deficient or poorly conditioned spectra need double precision.
        if not use_double and float(values[0].item()) <= 1e-4 * float(values[-1].item()):
            values, vectors = torch.linalg.eigh(normalized)
            use_double = True
        self._double_count += int(use_double)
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
        self._max_probe_error = max(self._max_probe_error, float(error.item()))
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
        started = time.perf_counter()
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
        self._uses_reliability_precision = precision_hwc is not None
        self._zero_precision_count = int((precision_cr == 0).sum().item())
        self._observed_mode_count = int(self.observed_mode_mask.sum().item())
        self._conditioning_enabled = self._observed_mode_count > 0
        self._refresh_count += 1
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self._refresh_seconds += time.perf_counter() - started

    def _project_lr(self, values):
        if self._cache_kind == "orthogonal_rows":
            return values * self._row_inverse * self.observed_mode_mask
        projected = torch.empty(*values.shape[:-1], self.rank, device=self.device, dtype=self.dtype)
        for start, end, factor in self._factor_chunks():
            projected[:, start:end] = torch.einsum("bcm,cmr->bcr", values[:, start:end], factor)
        return projected * self.observed_mode_mask

    @torch.no_grad()
    def project(self, value_bchw):
        """Apply the current weighted V.T with padded null modes."""
        self._validate_bchw(value_bchw)
        return self._project_lr(self.downsampler.forward_chw(value_bchw).reshape(value_bchw.shape[0], self.channels, self.lr_count))

    @torch.no_grad()
    def lift(self, modes_bcr):
        """Apply the current V without allocating an HR singular-vector basis."""
        if modes_bcr.ndim != 3 or tuple(modes_bcr.shape[1:]) != (self.channels, self.rank):
            raise ValueError("The modal tensor must have its declared BCR shape")
        if modes_bcr.device != self.device or modes_bcr.dtype != self.dtype:
            raise ValueError("The modal tensor must use the bridge device and dtype")
        modes = modes_bcr * self.observed_mode_mask
        if self._cache_kind == "orthogonal_rows":
            lr = modes * self._row_inverse
        else:
            lr = torch.empty(modes.shape[0], self.channels, self.lr_count, device=self.device, dtype=self.dtype)
            for start, end, factor in self._factor_chunks():
                lr[:, start:end] = torch.einsum("bcr,cmr->bcm", modes[:, start:end], factor)
        return self.downsampler.backproject_chw(lr.reshape(modes.shape[0], self.channels, *self.lr_shape))

    def _stats(self, sigma):
        thresholds = self.noise_std_over_s[self.observed_mode_mask]
        data, noise = sigma > thresholds, sigma < thresholds
        variance = sigma.square() - thresholds[data].square()
        count = self._observed_mode_count
        stats = _bridge_stats(mode="exact_whitened_reliability_three_case_with_nullspace",
                              observed_noise_std=thresholds if count else sigma.new_zeros(1),
                              observed_transition_variance=variance,
                              data_count=float(data.sum().item()), noise_count=float(noise.sum().item()),
                              equal_count=float((~(data | noise)).sum().item()), observed_count=count,
                              unobserved_count=self.channels * self.hr_count - count)
        stats.update(self.setup_stats)
        stats.update({
            "nullspace_bridge_dims": float(self.channels * self.hr_count - count),
            "observed_bridge_uses_reliability_precision": float(self._uses_reliability_precision),
            "observed_bridge_uses_two_state_target": 0.0,
            "linear_bridge_conditioning_enabled": self._conditioning_enabled,
            "linear_bridge_zero_precision_site_count": self._zero_precision_count,
            "linear_bridge_unsupported_modal_count": self.channels * self.rank - count,
            "linear_bridge_precision_refresh_count": self._refresh_count,
            "linear_bridge_weighted_eigendecomposition_count": self._eigh_count,
            "linear_bridge_double_precision_eigendecomposition_count": self._double_count,
            "linear_bridge_weighted_project_lift_max_relative_error": self._max_probe_error,
            "linear_bridge_refresh_seconds_total": self._refresh_seconds,
            "linear_bridge_factor_cache": self._cache_kind,
        })
        return stats

    @torch.no_grad()
    def step(self, x0_bchw, estimated_noise_bchw, sigma_next, eta_c, *, gaussian_noise_bchw=None):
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
            return x0_bchw.detach().clone(), self._stats(sigma)
        if gaussian_noise_bchw is None:
            gaussian_noise_bchw = torch.randn_like(x0_bchw)
        else:
            self._validate_bchw(gaussian_noise_bchw)
            if gaussian_noise_bchw.shape != x0_bchw.shape:
                raise ValueError("The Gaussian noise must share the endpoint BCHW shape")
        deterministic_std = sigma * (1.0 - float(eta_c)**2)**0.5
        ambient = x0_bchw + deterministic_std * estimated_noise_bchw + sigma * float(eta_c) * gaussian_noise_bchw
        if not self._conditioning_enabled:
            return ambient, self._stats(sigma)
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
            next_modes, _ = observed_reliability_three_case_bridge_update(
                endpoint, sigma, singulars, observation,
                self.noise_std_over_s[start:end].reshape(-1), (observation - endpoint) * singulars,
                eta_c, et_v=et_modes, observed_mask=mask.reshape(-1), collect_stats=False)
            correction = (next_modes.reshape(batch, end - start, self.rank) - ambient_modes) * mask
            lr_correction[:, start:end] = (correction * self._row_inverse if factor is None
                                          else torch.einsum("bcr,cmr->bcm", correction, factor))
        result = ambient + self.downsampler.backproject_chw(lr_correction.reshape(batch, self.channels, *self.lr_shape))
        return result, self._stats(sigma)
