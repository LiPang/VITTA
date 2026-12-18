from pathlib import Path
import resource
import time

import numpy as np
import scipy.io
import torch

from functions.denoising import efficient_generalized_steps
from functions.pansharpening import efficient_pansharpening_steps
from runners.bandmiss import (
    build_band_missing_observation,
    infer_mask_channel_count,
    normalize_observed_band_mask,
    observed_mask_from_missing_indices,
    parse_band_index_spec,
)
from runners.VS2M import VS2M
from runners.metrics import compute_metrics_batch
from runners.pansharpening import (
    KnownDownsamplingOperator,
    estimate_blind_pan_response,
    gradient_components,
    prepare_pansharpening_observation,
    scalar_ratio_from_array,
)
from runners.release_surface import VITTA_VERSION


def get_beta_schedule(*, beta_start, beta_end, num_diffusion_timesteps):
    """Return the fixed linear diffusion schedule used by the release."""
    return np.linspace(
        beta_start,
        beta_end,
        num_diffusion_timesteps,
        dtype=np.float64,
    )


def sync_if_cuda(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def reset_restore_peak_stats(device):
    """Reset CUDA peaks after host data are loaded, before per-image work."""
    sync_if_cuda(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def snapshot_restore_resources(device):
    """Read restoration-phase peaks after the output is frozen, before GT."""
    sync_if_cuda(device)
    allocated = 0
    reserved = 0
    if device.type == "cuda":
        allocated = int(torch.cuda.max_memory_allocated(device))
        reserved = int(torch.cuda.max_memory_reserved(device))
    rss_kb = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return {
        "peak_gpu_memory_allocated_bytes": allocated,
        "peak_gpu_memory_reserved_bytes": reserved,
        "peak_host_rss_bytes": rss_kb * 1024,
    }


def attach_restore_resources(metrics, device, restore_start):
    metrics.update(snapshot_restore_resources(device))
    metrics["time_restore_full_seconds"] = float(
        time.perf_counter() - restore_start
    )


def _initial_diffusion_noise(shape, device):
    return torch.randn(*shape, device=device)


def _candidate_keys(primary_keys, fallback_keys):
    keys = []
    for key_text in (primary_keys, fallback_keys):
        for key in str(key_text).split(","):
            clean_key = key.strip()
            if clean_key and clean_key not in keys:
                keys.append(clean_key)
    return keys


def _key_from_available_candidates(
    available_keys,
    primary_keys,
    fallback_keys,
    label,
    *,
    required=True,
):
    available = set(available_keys)
    for key in _candidate_keys(primary_keys, fallback_keys):
        if key in available:
            return key
    if required:
        raise KeyError(
            f"No {label} key found. Tried: "
            f"{', '.join(_candidate_keys(primary_keys, fallback_keys))}"
        )
    return None


def _mat_array_from_candidates(mat, primary_keys, fallback_keys, label):
    for key in _candidate_keys(primary_keys, fallback_keys):
        if key in mat:
            return np.asarray(mat[key], dtype=np.float32)
    raise KeyError(
        f"No {label} key found. Tried: "
        f"{', '.join(_candidate_keys(primary_keys, fallback_keys))}"
    )


def _optional_mat_array_from_candidates(mat, primary_keys, fallback_keys):
    for key in _candidate_keys(primary_keys, fallback_keys):
        if key in mat:
            return np.asarray(mat[key], dtype=np.float32)
    return None


def _uniform_exact_timestep_sequence(num_timesteps, requested_steps):
    step_count = min(max(int(requested_steps), 1), int(num_timesteps))
    sequence = (
        torch.linspace(0, int(num_timesteps) - 1, step_count)
        .round()
        .long()
        .unique(sorted=True)
    )
    return [int(value) for value in sequence.cpu().tolist()]


def _make_timestep_sequence(args, num_timesteps):
    if args.timestep_grid == "uniform_exact":
        return _uniform_exact_timestep_sequence(
            num_timesteps,
            args.timesteps,
        )
    skip = max(int(num_timesteps) // int(args.timesteps), 1)
    return list(range(0, int(num_timesteps), skip))


def _validate_chw(name, array):
    if array.ndim != 3:
        raise ValueError(f"Expected {name} with CHW shape, got {array.shape}")
    channels, height, width = (int(value) for value in array.shape)
    if height != width:
        raise ValueError(
            f"VITTA restoration expects square crops, got {height}x{width}"
        )
    return channels, height, width


def _prepare_denoising_observation(inputs):
    channels, height, width = _validate_chw("inputs", inputs)
    if not np.all(np.isfinite(inputs)):
        raise ValueError("Denoising inputs contain NaN or infinite values")
    observed_band_mask = np.ones((channels,), dtype=bool)
    return {
        "observation_chw": np.ascontiguousarray(inputs, dtype=np.float32),
        "initial_reconstruction_chw": np.ascontiguousarray(
            inputs,
            dtype=np.float32,
        ),
        "observed_band_mask": observed_band_mask,
        "input_was_compact": False,
        "channels": channels,
        "height": height,
        "width": width,
    }


def _missing_indices_from_mat(values, channel_count):
    raw = np.asarray(values)
    if not np.all(np.isfinite(raw)):
        raise ValueError("Missing-band indices contain NaN or infinite values")
    rounded = np.rint(raw)
    if not np.allclose(raw, rounded, atol=1e-6, rtol=0.0):
        raise ValueError("Missing-band indices must contain integers")
    indices = rounded.astype(np.int64, copy=False).reshape(-1)
    if indices.size == 0:
        raise ValueError("The missing-band index array is empty")
    indices = np.unique(indices)
    if int(indices[0]) < 0 or int(indices[-1]) >= int(channel_count):
        raise ValueError(
            "A missing-band index lies outside the full spectral range"
        )
    return indices


def _prepare_bandmiss_observation(mat, inputs, args):
    input_channels, height, width = _validate_chw("inputs", inputs)
    missing_spec = str(args.missing_bands).strip()
    if missing_spec:
        # CLI indices refer to the full input cube.
        full_channels = input_channels
        missing_indices = parse_band_index_spec(
            missing_spec,
            index_base=int(args.band_index_base),
            channel_count=int(full_channels),
        )
        observed_band_mask = observed_mask_from_missing_indices(
            int(full_channels),
            missing_indices,
        )
        mask_source = "cli_missing_bands"
    else:
        mask_array = _optional_mat_array_from_candidates(
            mat,
            args.mask_key,
            "bandmiss_mask,mask",
        )
        missing_index_array = _optional_mat_array_from_candidates(
            mat,
            args.missing_indices_key,
            "bandmiss_indices,missing_band_indices",
        )
        if mask_array is None and missing_index_array is None:
            raise KeyError(
                "--operator bandmiss requires known missing locations. Supply "
                "a MAT mask, MAT missing-band indices, or --missing_bands."
            )
        full_channels = (
            infer_mask_channel_count(mask_array, spatial_shape=(height, width))
            if mask_array is not None else input_channels
        )
        mask_from_array = None
        if mask_array is not None:
            mask_from_array = normalize_observed_band_mask(
                mask_array,
                channel_count=int(full_channels),
                spatial_shape=(height, width),
                convention=str(args.mask_convention),
            )
        mask_from_indices = None
        if missing_index_array is not None:
            mat_missing_indices = _missing_indices_from_mat(
                missing_index_array,
                int(full_channels),
            )
            mask_from_indices = observed_mask_from_missing_indices(
                int(full_channels),
                mat_missing_indices,
            )
        if mask_from_array is not None and mask_from_indices is not None:
            if not np.array_equal(mask_from_array, mask_from_indices):
                raise ValueError(
                    "The MAT missing-band mask and missing-band indices disagree"
                )
            observed_band_mask = mask_from_indices
            mask_source = "mat_mask_and_missing_indices"
        elif mask_from_indices is not None:
            observed_band_mask = mask_from_indices
            mask_source = "mat_missing_indices"
        else:
            observed_band_mask = mask_from_array
            mask_source = "mat_mask"

    prepared = build_band_missing_observation(
        inputs,
        observed_band_mask,
        initialization=str(args.bandmiss_init),
    )
    return {
        "observation_chw": prepared.observation_chw,
        "initial_reconstruction_chw": prepared.initial_reconstruction_chw,
        "observed_band_mask": prepared.observed_band_mask,
        "input_was_compact": prepared.input_was_compact,
        "channels": int(prepared.observation_chw.shape[0]),
        "height": int(prepared.observation_chw.shape[1]),
        "width": int(prepared.observation_chw.shape[2]),
        "mask_source": mask_source,
    }


def _load_observations(path, keys, gt_key):
    """Read only designated measurements, masks and operator metadata."""
    reserved = {"gt", "i_gt", "img_clean", "ground_truth", "i_lrhs", "srf_weights"}
    reserved.update(key.casefold() for key in _candidate_keys(gt_key, ""))
    names = list(dict.fromkeys(keys))
    if not names or any(key.casefold() in reserved for key in names):
        raise ValueError("Reference variables cannot be used as observations.")
    return scipy.io.loadmat(str(path), variable_names=names)


def _evaluate_final(path, final_hwc, args):
    """Score the frozen full cube once, independently of restoration."""
    result = {
        "ground_truth_metrics_skipped": args.skip_gt_metrics,
        "ground_truth_available": False,
        "ground_truth_loaded_after_output_freeze": False,
        "gt_shape": [],
    }
    if args.skip_gt_metrics:
        return result

    fallback = "I_GT,gt" if args.operator == "pansharpening" else "gt"
    keys = _candidate_keys(args.gt_key, fallback)
    start = time.perf_counter()
    references = scipy.io.loadmat(str(path), variable_names=keys)
    result["time_gt_load_seconds"] = time.perf_counter() - start
    key = next((name for name in keys if name in references), None)
    if key is None:
        return result

    target = np.asarray(references[key], dtype=np.float32)
    height, width, channels = final_hwc.shape
    expected = (channels, height, width)
    if target.shape != expected or not np.isfinite(target).all():
        raise ValueError(f"Expected a finite CHW reference of shape {expected}, got {target.shape}")
    quality = compute_metrics_batch(
        final_hwc, target.transpose(1, 2, 0), device=args.metrics_device
    )[0]
    result.update(quality)
    result.update(
        ground_truth_available=True,
        ground_truth_loaded_after_output_freeze=True,
        gt_shape=list(target.shape),
        gt_key=key,
    )
    return result


class Diffusion:
    """One self-contained trajectory for every supported observation model."""

    def __init__(self, args, config, device=None):
        self.args = args
        self.config = config
        if device is None:
            device = config.device
        self.device = torch.device(device)
        betas = get_beta_schedule(
            beta_start=config.diffusion.beta_start,
            beta_end=config.diffusion.beta_end,
            num_diffusion_timesteps=config.diffusion.num_diffusion_timesteps,
        )
        self.betas = torch.from_numpy(betas).float().to(self.device)
        self.num_timesteps = int(self.betas.shape[0])

    def sample(self, logger, image_folder):
        metrics, final_hwc = self._restore(image_folder)
        metrics.update(_evaluate_final(self.args.data_path, final_hwc, self.args))
        if logger is not None:
            if metrics["ground_truth_available"]:
                logger.info(
                    "Final PSNR %.6f dB, SSIM %.6f, SAM %.6f rad",
                    metrics["psnr"], metrics["ssim"], metrics["sam"],
                )
            else:
                logger.info("Restoration complete. No reference metrics computed.")
        return metrics

    def _restore(self, image_folder):
        sample_start = time.perf_counter()
        args = self.args
        config = self.config
        data_path = Path(config.data.root) / config.data.filename

        load_start = time.perf_counter()
        if args.operator == "pansharpening":
            return self._sample_pansharpening_sequence(
                data_path=data_path,
                load_start=load_start,
                sample_start=sample_start,
                image_folder=image_folder,
            )
        observation_keys = _candidate_keys(args.input_key, "inputs,input")
        if args.operator == "bandmiss":
            observation_keys.extend(_candidate_keys(args.mask_key, "bandmiss_mask,mask"))
            observation_keys.extend(
                _candidate_keys(args.missing_indices_key, "bandmiss_indices,missing_band_indices")
            )
        mat = _load_observations(data_path, observation_keys, args.gt_key)
        inputs = _mat_array_from_candidates(
            mat,
            args.input_key,
            "inputs,input",
            "input",
        )
        if args.operator == "bandmiss":
            prepared = _prepare_bandmiss_observation(
                mat,
                inputs,
                args,
            )
        else:
            prepared = _prepare_denoising_observation(inputs)
        del mat
        data_load_seconds = time.perf_counter() - load_start
        reset_restore_peak_stats(self.device)
        restore_start = time.perf_counter()

        channels = int(prepared["channels"])
        height = int(prepared["height"])
        width = int(prepared["width"])
        observed_band_mask_np = np.asarray(
            prepared["observed_band_mask"],
            dtype=bool,
        )
        missing_band_mask_np = np.logical_not(observed_band_mask_np)

        sync_if_cuda(self.device)
        measurement_start = time.perf_counter()
        observation_chw = torch.from_numpy(
            prepared["observation_chw"]
        ).unsqueeze(0).to(self.device)
        initial_reconstruction_chw = torch.from_numpy(
            prepared["initial_reconstruction_chw"]
        ).unsqueeze(0).to(self.device)
        observation_hwc = observation_chw[0].permute(1, 2, 0)
        initial_reconstruction_hwc = initial_reconstruction_chw[0].permute(
            1,
            2,
            0,
        )
        observed_band_mask = torch.from_numpy(
            observed_band_mask_np
        ).to(self.device)
        observation_mask_hwc = observed_band_mask.reshape(1, 1, -1).expand(
            height,
            width,
            channels,
        )
        sync_if_cuda(self.device)
        measurement_seconds = time.perf_counter() - measurement_start

        sync_if_cuda(self.device)
        noise_start = time.perf_counter()
        initial_sample = _initial_diffusion_noise(
            (1, channels, height, width),
            self.device,
        )
        sync_if_cuda(self.device)
        initial_noise_seconds = time.perf_counter() - noise_start

        timestep_sequence = _make_timestep_sequence(
            args,
            self.num_timesteps,
        )
        trajectory_length = len(timestep_sequence)
        sync_if_cuda(self.device)
        model_start = time.perf_counter()
        model = VS2M(
            args.rank,
            initial_reconstruction_hwc,
            args.beta,
            config.model.lr,
            device=self.device,
            vs2m_trajectory_length=trajectory_length,
            vs2m_model=args.vs2m_model,
            vs2m_time_rank=args.vs2m_time_rank,
            vs2m_spatial_rank=args.vs2m_spatial_rank,
            vs2m_spectral_rank=args.vs2m_spectral_rank,
            vs2m_data_loss_weight=1.0,
            vs2m_kl_weight=args.vs2m_kl_weight,
            vs2m_spectral_smooth=args.vs2m_spectral_smooth,
            vs2m_bias_spectral_smooth_scale=(
                args.vs2m_bias_spectral_smooth_scale
            ),
            vs2m_two_state_spectral=args.vs2m_two_state_spectral,
            vs2m_two_state_spectral_power=(
                args.vs2m_two_state_spectral_power
            ),
            vs2m_trajectory_curvature=args.vs2m_trajectory_curvature,
            vs2m_trajectory_spectral_proximal=(
                args.vs2m_trajectory_spectral_proximal
            ),
            vs2m_trajectory_spectral_smooth_proximal=(
                args.vs2m_trajectory_spectral_smooth_proximal
            ),
            vs2m_trajectory_spectral_proximal_start=(
                args.vs2m_trajectory_spectral_proximal_start
            ),
            vs2m_bias_init=args.vs2m_bias_init,
            vs2m_bias_value=args.vs2m_bias_value,
            vs2m_ema_weight=args.vs2m_ema_weight,
            vs2m_spectral_freeze_until=(
                args.vs2m_spectral_freeze_until
            ),
            vs2m_spectral_slow_until=args.vs2m_spectral_slow_until,
            vs2m_spectral_slow_lr_mult=(
                args.vs2m_spectral_slow_lr_mult
            ),
        )
        sync_if_cuda(self.device)
        model_init_seconds = time.perf_counter() - model_start

        metrics, final_hwc = self.sample_image(
            initial_reconstruction_hwc,
            observation_hwc,
            observation_mask_hwc,
            initial_sample,
            model,
            timestep_sequence,
        )
        metrics.update(model.get_diagnostics())
        final_hwc = final_hwc.detach()
        attach_restore_resources(metrics, self.device, restore_start)
        observed_band_mask_cpu = torch.from_numpy(observed_band_mask_np)
        observed_prediction = final_hwc[..., observed_band_mask_cpu]
        observed_measurement = observation_hwc.detach().cpu()[
            ...,
            observed_band_mask_cpu,
        ]
        observed_difference = observed_prediction - observed_measurement
        metrics["observed_measurement_rmse"] = float(
            torch.sqrt(torch.mean(torch.square(observed_difference))).item()
        )
        metrics["observed_measurement_mae"] = float(
            torch.mean(torch.abs(observed_difference)).item()
        )

        output_directory = Path(image_folder)
        if not args.skip_mat_output:
            output_values = final_hwc.detach().cpu().numpy().astype(
                np.float32,
                copy=False,
            )
            save_payload = {
                "x_recon": output_values,
                "output": output_values.transpose(2, 0, 1),
                "observed_band_mask": observed_band_mask_np.astype(np.uint8),
                "observed_band_indices": np.flatnonzero(
                    observed_band_mask_np
                ).astype(np.int64),
                "missing_band_indices": np.flatnonzero(
                    missing_band_mask_np
                ).astype(np.int64),
            }
            scipy.io.savemat(
                str(output_directory / "restoration.mat"),
                save_payload,
            )

        metrics.update(
            {
                "dataset": data_path.stem,
                "data_path": str(data_path),
                "input_shape": [int(value) for value in inputs.shape],
                "restoration_shape": [channels, height, width],
                "operator": str(args.operator),
                "mask_source": str(prepared.get("mask_source", "all_observed")),
                "mask_convention": str(args.mask_convention),
                "bandmiss_init": str(args.bandmiss_init),
                "input_was_compact": bool(prepared["input_was_compact"]),
                "observed_band_count": int(np.count_nonzero(observed_band_mask_np)),
                "missing_band_count": int(np.count_nonzero(missing_band_mask_np)),
                "observed_band_fraction": float(np.mean(observed_band_mask_np)),
                "observed_band_indices": [
                    int(value) for value in np.flatnonzero(observed_band_mask_np)
                ],
                "missing_band_indices": [
                    int(value) for value in np.flatnonzero(missing_band_mask_np)
                ],
                "seed": int(args.seed),
                "timesteps": int(args.timesteps),
                "timestep_grid": str(args.timestep_grid),
                "rank": int(args.rank),
                "vs2m_model": str(args.vs2m_model),
                "vs2m_spatial_rank": int(args.vs2m_spatial_rank),
                "vs2m_spectral_rank": int(args.vs2m_spectral_rank),
                "vs2m_time_rank": int(args.vs2m_time_rank),
                "vs2m_spectral_smooth": float(
                    args.vs2m_spectral_smooth
                ),
                "vs2m_bias_spectral_smooth_scale": float(
                    args.vs2m_bias_spectral_smooth_scale
                ),
                "vs2m_two_state_spectral": float(
                    args.vs2m_two_state_spectral
                ),
                "vs2m_two_state_spectral_power": float(
                    args.vs2m_two_state_spectral_power
                ),
                "vs2m_trajectory_curvature": float(
                    args.vs2m_trajectory_curvature
                ),
                "vs2m_trajectory_spectral_proximal": float(
                    args.vs2m_trajectory_spectral_proximal
                ),
                "vs2m_trajectory_spectral_smooth_proximal": float(
                    args.vs2m_trajectory_spectral_smooth_proximal
                ),
                "vs2m_trajectory_spectral_proximal_start": float(
                    args.vs2m_trajectory_spectral_proximal_start
                ),
                "vem_noise_model": (
                    "bandwise_gaussian_plus_spike_student_t"
                ),
                "sampling_bridge_mode": (
                    "reliability_three_case_with_nullspace"
                    if args.operator == "bandmiss"
                    else "reliability_three_case"
                ),
                "bridge_observation_center": (
                    "raw_measurement_on_observed_bands"
                    if args.operator == "bandmiss"
                    else "raw_measurement"
                ),
                "vitta_version": VITTA_VERSION,
                "output_dir": str(output_directory),
                "time_data_load_seconds": float(data_load_seconds),
                "time_measurement_seconds": float(measurement_seconds),
                "time_initial_noise_seconds": float(initial_noise_seconds),
                "time_model_init_seconds": float(model_init_seconds),
                "time_sample_sequence_seconds": float(
                    time.perf_counter() - sample_start
                ),
            }
        )
        return metrics, final_hwc

    def _sample_pansharpening_sequence(
        self,
        *,
        data_path,
        load_start,
        sample_start,
        image_folder,
    ):
        """Run blind noisy pansharpening from NLRMS, PAN, and known D only."""
        args = self.args
        config = self.config
        names = _candidate_keys(args.input_key, "N_LRHS,N_LRMS,inputs,lrms")
        names.extend(_candidate_keys(args.pan_key, "I_PAN,PAN,pan"))
        if not args.pansharpen_ratio:
            names.extend(_candidate_keys(args.ratio_key, "ratio,scale,scale_factor"))
        observation_mat = _load_observations(data_path, names, args.gt_key)
        available_keys = set(observation_mat)
        lrms_key = _key_from_available_candidates(
            available_keys,
            args.input_key,
            "N_LRHS,N_LRMS,inputs,lrms",
            "noisy LRMS",
        )
        pan_key = _key_from_available_candidates(
            available_keys,
            args.pan_key,
            "I_PAN,PAN,pan",
            "PAN",
        )
        inference_keys = [lrms_key, pan_key]
        ratio_key = None
        if int(args.pansharpen_ratio) > 0:
            ratio = int(args.pansharpen_ratio)
            ratio_source = "cli"
        else:
            ratio_key = _key_from_available_candidates(
                available_keys,
                args.ratio_key,
                "ratio,scale,scale_factor",
                "pansharpening ratio",
            )
            inference_keys.append(ratio_key)
            ratio_source = "mat"

        lrms = np.asarray(observation_mat[lrms_key], dtype=np.float32)
        pan = np.asarray(observation_mat[pan_key], dtype=np.float32)
        if ratio_key is not None:
            ratio = scalar_ratio_from_array(observation_mat[ratio_key])
        del observation_mat
        prepared = prepare_pansharpening_observation(
            lrms,
            pan,
            ratio,
            initialization=str(args.pansharpen_init),
        )
        # Only the observation keys above are loaded before inference.  Ground
        # truth, when present, is loaded in a separate MAT read after the HR
        # reconstruction and blind PAN parameters have been frozen.
        data_load_seconds = time.perf_counter() - load_start
        reset_restore_peak_stats(self.device)
        restore_start = time.perf_counter()

        sync_if_cuda(self.device)
        measurement_start = time.perf_counter()
        lrms_chw = torch.from_numpy(prepared.lrms_chw).unsqueeze(0).to(
            self.device
        )
        lrms_hwc = lrms_chw[0].permute(1, 2, 0)
        pan_hw = torch.from_numpy(prepared.pan_hw).to(self.device)
        initial_hr_chw = torch.from_numpy(
            prepared.initial_hr_chw
        ).unsqueeze(0).to(self.device)
        initial_hr_hwc = initial_hr_chw[0].permute(1, 2, 0)
        downsampler = KnownDownsamplingOperator(
            ratio=prepared.ratio,
            hr_shape=(prepared.hr_height, prepared.hr_width),
            mode=str(args.downsample_operator),
            mtf_gnyq=float(args.mtf_gnyq),
            mtf_kernel_size=int(args.mtf_kernel_size),
            device=self.device,
        )
        sync_if_cuda(self.device)
        measurement_seconds = time.perf_counter() - measurement_start

        sync_if_cuda(self.device)
        response_start = time.perf_counter()
        low_resolution_pan = downsampler.downsample_pan(pan_hw)
        if args.pan_response_init == "lowres_robust":
            response_initialization = estimate_blind_pan_response(
                lrms_hwc,
                low_resolution_pan,
                steps=int(args.pan_response_init_steps),
                learning_rate=float(args.pan_response_init_lr),
                smoothness_weight=float(
                    args.pan_response_init_smoothness
                ),
                max_points=int(args.pan_response_init_max_points),
            )
        else:
            # Keep the spectral response uniform, but still calibrate the
            # observed PAN gain and bias robustly from the available LR data.
            # ``steps=0`` performs no response optimization and also yields
            # honest initialization residual diagnostics.
            response_initialization = estimate_blind_pan_response(
                lrms_hwc,
                low_resolution_pan,
                steps=0,
                learning_rate=float(args.pan_response_init_lr),
                smoothness_weight=float(
                    args.pan_response_init_smoothness
                ),
                max_points=int(args.pan_response_init_max_points),
            )
        sync_if_cuda(self.device)
        response_init_seconds = time.perf_counter() - response_start

        sync_if_cuda(self.device)
        noise_start = time.perf_counter()
        initial_sample = _initial_diffusion_noise(
            (
                1,
                prepared.channels,
                prepared.hr_height,
                prepared.hr_width,
            ),
            self.device,
        )
        sync_if_cuda(self.device)
        initial_noise_seconds = time.perf_counter() - noise_start

        timestep_sequence = _make_timestep_sequence(args, self.num_timesteps)
        trajectory_length = len(timestep_sequence)
        sync_if_cuda(self.device)
        model_start = time.perf_counter()
        model = VS2M(
            args.rank,
            initial_hr_hwc,
            args.beta,
            config.model.lr,
            device=self.device,
            vs2m_trajectory_length=trajectory_length,
            vs2m_model=args.vs2m_model,
            vs2m_time_rank=args.vs2m_time_rank,
            vs2m_spatial_rank=args.vs2m_spatial_rank,
            vs2m_spectral_rank=args.vs2m_spectral_rank,
            vs2m_data_loss_weight=1.0,
            vs2m_kl_weight=args.vs2m_kl_weight,
            vs2m_spectral_smooth=args.vs2m_spectral_smooth,
            vs2m_bias_spectral_smooth_scale=(
                args.vs2m_bias_spectral_smooth_scale
            ),
            vs2m_two_state_spectral=args.vs2m_two_state_spectral,
            vs2m_two_state_spectral_power=(
                args.vs2m_two_state_spectral_power
            ),
            vs2m_trajectory_curvature=args.vs2m_trajectory_curvature,
            vs2m_trajectory_spectral_proximal=(
                args.vs2m_trajectory_spectral_proximal
            ),
            vs2m_trajectory_spectral_smooth_proximal=(
                args.vs2m_trajectory_spectral_smooth_proximal
            ),
            vs2m_trajectory_spectral_proximal_start=(
                args.vs2m_trajectory_spectral_proximal_start
            ),
            vs2m_bias_init=args.vs2m_bias_init,
            vs2m_bias_value=args.vs2m_bias_value,
            vs2m_ema_weight=args.vs2m_ema_weight,
            vs2m_spectral_freeze_until=args.vs2m_spectral_freeze_until,
            vs2m_spectral_slow_until=args.vs2m_spectral_slow_until,
            vs2m_spectral_slow_lr_mult=args.vs2m_spectral_slow_lr_mult,
            pansharpening=True,
            pan_response_init=response_initialization["response"],
            pan_gain_init=float(response_initialization["gain"].item()),
            pan_bias_init=float(response_initialization["bias"].item()),
            pansharpen_lr_weight=args.pansharpen_lr_weight,
            pansharpen_pan_intensity_weight=(
                args.pansharpen_pan_intensity_weight
            ),
            pansharpen_pan_gradient_weight=(
                args.pansharpen_pan_gradient_weight
            ),
            pansharpen_pan_response_smooth=(
                args.pansharpen_pan_response_smooth
            ),
            pansharpen_pan_schedule_power=(
                args.pansharpen_pan_schedule_power
            ),
            pansharpen_pan_response_lr_mult=(
                args.pansharpen_pan_response_lr_mult
            ),
            pansharpen_pan_response_freeze_until=(
                args.pansharpen_pan_response_freeze_until
            ),
            pansharpen_lr_precision_quantile=(
                args.pansharpen_lr_precision_quantile
            ),
            physical_loss_weight=args.physical_loss_weight,
        )
        sync_if_cuda(self.device)
        model_init_seconds = time.perf_counter() - model_start

        model.configure_trajectory_length(trajectory_length)
        metrics, final_hwc = efficient_pansharpening_steps(
            initial_hr_hwc,
            lrms_hwc,
            pan_hw,
            initial_sample,
            timestep_sequence,
            model,
            downsampler,
            self.betas,
            eta_c=args.eta,
            args=args,
        )
        metrics.update(model.get_diagnostics())
        attach_restore_resources(metrics, self.device, restore_start)
        artifacts = model.get_pansharpening_artifacts()
        response = artifacts["estimated_pan_response"].to(
            device=self.device,
            dtype=torch.float32,
        )
        pan_gain = float(artifacts["estimated_pan_gain"])
        pan_bias = float(artifacts["estimated_pan_bias"])
        metrics["pansharpen_pan_intensity_loss_scale"] = float(
            artifacts["pan_intensity_loss_scale"]
        )
        metrics["pansharpen_pan_gradient_loss_scale"] = float(
            artifacts["pan_gradient_loss_scale"]
        )

        final_device = final_hwc.to(self.device)
        final_lr = downsampler.forward_hwc(final_device)
        raw_lr_difference = final_lr - lrms_hwc
        metrics["pansharpen_lr_measurement_rmse"] = float(
            torch.sqrt(torch.mean(torch.square(raw_lr_difference))).cpu().item()
        )
        metrics["pansharpen_lr_measurement_mae"] = float(
            torch.mean(torch.abs(raw_lr_difference)).cpu().item()
        )
        clean_lr_target = model.pansharpen_lr_target.detach()
        clean_lr_difference = final_lr - clean_lr_target
        initial_lr = downsampler.forward_hwc(initial_hr_hwc)
        initial_clean_lr_difference = initial_lr - clean_lr_target
        final_lr_weights = model.pansharpen_lr_weight_map.detach().to(
            device=self.device,
            dtype=torch.float32,
        ).clamp_min(0.0)
        final_lr_weight_sum = final_lr_weights.sum().clamp_min(1.0)
        weighted_clean_lr_rmse = torch.sqrt(
            torch.sum(
                final_lr_weights * torch.square(clean_lr_difference)
            )
            / final_lr_weight_sum
        )
        initial_weighted_clean_lr_rmse = torch.sqrt(
            torch.sum(
                final_lr_weights
                * torch.square(initial_clean_lr_difference)
            )
            / final_lr_weight_sum
        )
        metrics["pansharpen_lr_posterior_target_rmse"] = float(
            torch.sqrt(torch.mean(torch.square(clean_lr_difference))).cpu().item()
        )
        metrics["pansharpen_lr_posterior_target_mae"] = float(
            torch.mean(torch.abs(clean_lr_difference)).cpu().item()
        )
        metrics["pansharpen_lr_posterior_weighted_rmse"] = float(
            weighted_clean_lr_rmse.cpu().item()
        )
        metrics["pansharpen_lr_initial_weighted_rmse"] = float(
            initial_weighted_clean_lr_rmse.cpu().item()
        )
        metrics["pansharpen_lr_weighted_rmse_ratio_to_initial"] = float(
            (
                weighted_clean_lr_rmse
                / initial_weighted_clean_lr_rmse.clamp_min(1e-12)
            )
            .cpu()
            .item()
        )
        information_precision = model.pansharpen_lr_information_precision
        if information_precision is not None:
            information_precision = information_precision.detach().to(
                device=self.device,
                dtype=torch.float32,
            ).clamp_min(0.0)
            positive_information = information_precision > 0.0
            positive_information_count = (
                positive_information.to(dtype=torch.float32)
                .sum()
                .clamp_min(1.0)
            )
            final_standardized_error = torch.sqrt(
                torch.sum(
                    information_precision
                    * torch.square(clean_lr_difference)
                )
                / positive_information_count
            )
            initial_standardized_error = torch.sqrt(
                torch.sum(
                    information_precision
                    * torch.square(initial_clean_lr_difference)
                )
                / positive_information_count
            )
            metrics["pansharpen_lr_standardized_discrepancy"] = float(
                final_standardized_error.cpu().item()
            )
            metrics[
                "pansharpen_lr_initial_standardized_discrepancy"
            ] = float(initial_standardized_error.cpu().item())
        predicted_pan = pan_gain * torch.sum(
            final_device * response.reshape(1, 1, -1),
            dim=-1,
        ) + pan_bias
        pan_difference = predicted_pan - pan_hw
        metrics["pansharpen_pan_rmse"] = float(
            torch.sqrt(torch.mean(torch.square(pan_difference))).cpu().item()
        )
        metrics["pansharpen_pan_mae"] = float(
            torch.mean(torch.abs(pan_difference)).cpu().item()
        )
        predicted_dx, predicted_dy = gradient_components(predicted_pan)
        observed_dx, observed_dy = gradient_components(pan_hw)
        metrics["pansharpen_pan_gradient_rmse"] = float(
            torch.sqrt(
                0.5
                * (
                    torch.mean(torch.square(predicted_dx - observed_dx))
                    + torch.mean(torch.square(predicted_dy - observed_dy))
                )
            )
            .cpu()
            .item()
        )
        metrics["pansharpen_pan_normalized_rmse"] = float(
            metrics["pansharpen_pan_rmse"]
            / max(metrics["pansharpen_pan_intensity_loss_scale"], 1e-12)
        )
        metrics["pansharpen_pan_gradient_normalized_rmse"] = float(
            metrics["pansharpen_pan_gradient_rmse"]
            / max(metrics["pansharpen_pan_gradient_loss_scale"], 1e-12)
        )
        final_change = final_device - initial_hr_hwc
        metrics["pansharpen_final_change_rms"] = float(
            torch.sqrt(torch.mean(torch.square(final_change))).cpu().item()
        )
        metrics["pansharpen_final_min"] = float(final_device.min().cpu().item())
        metrics["pansharpen_final_max"] = float(final_device.max().cpu().item())
        metrics["pansharpen_final_mean"] = float(
            final_device.mean().cpu().item()
        )
        metrics["pansharpen_final_std"] = float(final_device.std().cpu().item())
        saturation = torch.logical_or(
            final_device <= 1e-4,
            final_device >= 1.0 - 1e-4,
        )
        metrics["pansharpen_final_saturation_fraction"] = float(
            saturation.to(dtype=torch.float32).mean().cpu().item()
        )

        output_directory = Path(image_folder)
        if not args.skip_mat_output:
            output_values = final_hwc.detach().cpu().numpy().astype(
                np.float32,
                copy=False,
            )
            scipy.io.savemat(
                str(output_directory / "restoration.mat"),
                {
                    "x_recon": output_values,
                    "output": output_values.transpose(2, 0, 1),
                    "estimated_pan_response": response.detach()
                    .cpu()
                    .numpy()
                    .astype(np.float32),
                    "estimated_pan_gain": np.float32(pan_gain),
                    "estimated_pan_bias": np.float32(pan_bias),
                    "estimated_pan": predicted_pan.detach()
                    .cpu()
                    .numpy()
                    .astype(np.float32),
                    "downsampled_reconstruction": final_lr.detach()
                    .cpu()
                    .permute(2, 0, 1)
                    .numpy()
                    .astype(np.float32),
                    "posterior_clean_lrms_target": clean_lr_target.detach()
                    .cpu()
                    .permute(2, 0, 1)
                    .numpy()
                    .astype(np.float32),
                    "ratio": np.int32(prepared.ratio),
                },
            )

        metrics.update(
            {
                "dataset": data_path.stem,
                "data_path": str(data_path),
                "input_shape": [int(value) for value in lrms.shape],
                "pan_shape": [int(value) for value in prepared.pan_hw.shape],
                "restoration_shape": [
                    prepared.channels,
                    prepared.hr_height,
                    prepared.hr_width,
                ],
                "operator": "pansharpening",
                "pansharpen_metrics_schema_version": 3,
                "pansharpen_ratio": int(prepared.ratio),
                "pansharpen_ratio_source": str(ratio_source),
                "pansharpen_init": str(args.pansharpen_init),
                "downsample_operator": str(args.downsample_operator),
                "mtf_gnyq": float(args.mtf_gnyq),
                "mtf_kernel_size": int(args.mtf_kernel_size),
                "pan_response_known": False,
                "pan_srf_weights_used": False,
                "clean_lrms_used_for_inference": False,
                "pansharpen_inference_loaded_mat_keys": [
                    str(key) for key in inference_keys
                ],
                "pan_response_init": str(args.pan_response_init),
                "pan_response_init_loss": float(
                    response_initialization["loss"]
                ),
                "pan_response_init_rmse": float(
                    response_initialization["rmse"]
                ),
                "pan_response_init_mae": float(
                    response_initialization["mae"]
                ),
                "pan_response_init_sample_count": int(
                    response_initialization["sample_count"]
                ),
                "pan_response_init_underdetermined": bool(
                    response_initialization["underdetermined"]
                ),
                "estimated_pan_response": [
                    float(value)
                    for value in response.detach().cpu().tolist()
                ],
                "estimated_pan_gain": float(pan_gain),
                "estimated_pan_bias": float(pan_bias),
                "seed": int(args.seed),
                "timesteps": int(args.timesteps),
                "timestep_grid": str(args.timestep_grid),
                "vem_update_interval": int(args.vem_update_interval),
                "rank": int(args.rank),
                "vs2m_model": str(args.vs2m_model),
                "vs2m_spatial_rank": int(args.vs2m_spatial_rank),
                "vs2m_spectral_rank": int(args.vs2m_spectral_rank),
                "vs2m_time_rank": int(args.vs2m_time_rank),
                "vs2m_spectral_smooth": float(
                    args.vs2m_spectral_smooth
                ),
                "vs2m_bias_spectral_smooth_scale": float(
                    args.vs2m_bias_spectral_smooth_scale
                ),
                "vs2m_two_state_spectral": float(
                    args.vs2m_two_state_spectral
                ),
                "vs2m_two_state_spectral_power": float(
                    args.vs2m_two_state_spectral_power
                ),
                "vs2m_trajectory_curvature": float(
                    args.vs2m_trajectory_curvature
                ),
                "vs2m_trajectory_spectral_proximal": float(
                    args.vs2m_trajectory_spectral_proximal
                ),
                "vs2m_trajectory_spectral_smooth_proximal": float(
                    args.vs2m_trajectory_spectral_smooth_proximal
                ),
                "vs2m_trajectory_spectral_proximal_start": float(
                    args.vs2m_trajectory_spectral_proximal_start
                ),
                "vs2m_bias_init": str(args.vs2m_bias_init),
                "pansharpen_lr_weight": float(args.pansharpen_lr_weight),
                "physical_loss_weight": float(
                    args.physical_loss_weight
                ),
                "pansharpen_pan_intensity_weight": float(
                    args.pansharpen_pan_intensity_weight
                ),
                "pansharpen_pan_gradient_weight": float(
                    args.pansharpen_pan_gradient_weight
                ),
                "pansharpen_pan_response_smooth": float(
                    args.pansharpen_pan_response_smooth
                ),
                "pansharpen_pan_schedule_power": float(
                    args.pansharpen_pan_schedule_power
                ),
                "pansharpen_pan_response_lr_mult": float(
                    args.pansharpen_pan_response_lr_mult
                ),
                "pansharpen_pan_response_freeze_until": float(
                    args.pansharpen_pan_response_freeze_until
                ),
                "pansharpen_lr_precision_quantile": float(
                    args.pansharpen_lr_precision_quantile
                ),
                "pansharpen_dc_weight": float(args.pansharpen_dc_weight),
                "pansharpen_dc_start_fraction": float(
                    args.pansharpen_dc_start_fraction
                ),
                "pansharpen_dc_power": float(args.pansharpen_dc_power),
                "pan_response_init_steps": int(
                    args.pan_response_init_steps
                ),
                "pan_response_init_lr": float(
                    args.pan_response_init_lr
                ),
                "pan_response_init_smoothness": float(
                    args.pan_response_init_smoothness
                ),
                "pan_response_init_max_points": int(
                    args.pan_response_init_max_points
                ),
                "vitta_version": VITTA_VERSION,
                "output_dir": str(output_directory),
                "time_data_load_seconds": float(data_load_seconds),
                "time_measurement_seconds": float(measurement_seconds),
                "time_pan_response_init_seconds": float(
                    response_init_seconds
                ),
                "time_initial_noise_seconds": float(initial_noise_seconds),
                "time_model_init_seconds": float(model_init_seconds),
                "time_sample_sequence_seconds": float(
                    time.perf_counter() - sample_start
                ),
            }
        )
        return metrics, final_hwc.detach()

    def sample_image(
        self,
        initial_reconstruction_hwc,
        observation_hwc,
        observation_mask_hwc,
        initial_sample,
        model,
        timestep_sequence,
    ):
        model.configure_trajectory_length(len(timestep_sequence))
        return efficient_generalized_steps(
            initial_reconstruction_hwc,
            observation_hwc,
            observation_mask_hwc,
            initial_sample,
            timestep_sequence,
            model,
            self.betas,
            etaC=self.args.eta,
            args=self.args,
        )
