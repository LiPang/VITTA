import argparse
import copy
import json
import os
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from runners.diffusion import Diffusion

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = {
    "data": {
        "root": ".",
        "filename": "",
    },
    "model": {
        "lr": 0.0005,
    },
    "diffusion": {
        "beta_start": 0.0001,
        "beta_end": 0.005,
        "num_diffusion_timesteps": 3000,
    },
}


def dict2namespace(config):
    namespace = argparse.Namespace()
    for key, value in config.items():
        if isinstance(value, dict):
            value = dict2namespace(value)
        setattr(namespace, key, value)
    return namespace


def _positive(parser, value, option):
    if float(value) <= 0.0 or not np.isfinite(float(value)):
        parser.error(f"{option} must be finite and positive")


def _nonnegative(parser, value, option):
    if float(value) < 0.0 or not np.isfinite(float(value)):
        parser.error(f"{option} must be finite and nonnegative")


def _config_arguments(parser, argv):
    config_parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    config_parser.add_argument("--config")
    config_args, _ = config_parser.parse_known_args(argv)
    if not config_args.config:
        return []

    config_path = Path(config_args.config)
    try:
        with config_path.open(encoding="utf-8") as handle:
            values = yaml.safe_load(handle)
    except (OSError, yaml.YAMLError) as exc:
        parser.error(f"cannot read --config {config_path}: {exc}")
    if not isinstance(values, dict):
        parser.error("--config must contain a mapping of CLI option names to values")

    def expand_env(match):
        name = match.group(1)
        if name not in os.environ:
            parser.error(f"--config requires environment variable {name}")
        return os.environ[name]

    arguments = []
    for name, value in values.items():
        option = f"--{name}"
        if option == "--config" or option not in parser._option_string_actions:
            parser.error(f"unknown --config option: {name}")
        if value is None or isinstance(value, (bool, list, dict)):
            parser.error(f"--config option {name} must have a scalar value")
        if isinstance(value, str):
            value = re.sub(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}", expand_env, value)
        arguments.extend((option, str(value)))
    return arguments


def parse_args_and_config(argv=None):
    parser = argparse.ArgumentParser(
        allow_abbrev=False,
        description=(
            "Run VITTA for complex-noise denoising, "
            "known-band-missing restoration, or blind noisy pansharpening."
        )
    )
    parser.add_argument("--config", help="YAML file containing CLI option values.")
    parser.add_argument(
        "--data_path",
        required=True,
        help="Path to the task-specific MATLAB input file.",
    )
    parser.add_argument("--input_key", default="inputs")
    parser.add_argument(
        "--gt_key",
        default="gt",
        help="Optional ground-truth key used only after restoration.",
    )
    parser.add_argument(
        "--skip_gt_metrics",
        action="store_true",
        help="Skip the optional final reference read and PSNR, SSIM and SAM for any task.",
    )
    parser.add_argument(
        "--operator",
        choices=["denoising", "bandmiss", "pansharpening"],
        default="denoising",
        help=(
            "Restoration operator. 'bandmiss' treats complete spectral bands "
            "as unobserved. 'pansharpening' uses noisy LRMS, an observed HR "
            "PAN image, and only the known spatial downsampling operator; the "
            "PAN spectral response is estimated blindly."
        ),
    )
    parser.add_argument(
        "--mask_key",
        default="bandmiss_mask,mask",
        help=(
            "Comma-separated MAT keys tried for the known band mask. The mask "
            "may be C, Cx1, 1xC, CHW, or HWC and must be bandwise constant."
        ),
    )
    parser.add_argument(
        "--missing_indices_key",
        default="bandmiss_indices,missing_band_indices",
        help=(
            "Comma-separated MAT keys tried for zero-based known missing-band "
            "indices. When both a mask and indices are present, they must agree."
        ),
    )
    parser.add_argument(
        "--mask_convention",
        choices=["observed_one", "missing_one"],
        default="missing_one",
        help="Whether mask value 1 denotes an observed or missing band.",
    )
    parser.add_argument(
        "--pan_key",
        default="I_PAN",
        help="Comma-separated MAT keys tried for the observed HR PAN image.",
    )
    parser.add_argument(
        "--ratio_key",
        default="ratio",
        help="Comma-separated MAT keys tried for the known pansharpening ratio.",
    )
    parser.add_argument("--mtf_gnyq", type=float, default=0.3)
    parser.add_argument("--mtf_kernel_size", type=int, default=41)
    parser.add_argument("--pan_response_init_steps", type=int, default=120)
    parser.add_argument("--pan_response_init_lr", type=float, default=0.05)
    parser.add_argument(
        "--pan_response_init_smoothness",
        type=float,
        default=1e-3,
    )
    parser.add_argument(
        "--pan_response_init_max_points",
        type=int,
        default=65536,
    )
    parser.add_argument("--pansharpen_lr_weight", type=float, default=1.0)
    parser.add_argument(
        "--pansharpen_pan_intensity_weight",
        type=float,
        default=0.25,
    )
    parser.add_argument(
        "--pansharpen_pan_gradient_weight",
        type=float,
        default=1.0,
    )
    parser.add_argument(
        "--pansharpen_pan_response_smooth",
        type=float,
        default=1e-3,
    )
    parser.add_argument(
        "--pansharpen_pan_schedule_power",
        type=float,
        default=2.0,
        help="Power-law schedule that introduces PAN detail along the trajectory.",
    )
    parser.add_argument(
        "--pansharpen_pan_response_lr_mult",
        type=float,
        default=0.25,
    )
    parser.add_argument(
        "--pansharpen_pan_response_freeze_until",
        type=float,
        default=0.05,
    )
    parser.add_argument(
        "--pansharpen_lr_precision_quantile",
        type=float,
        default=0.95,
    )
    parser.add_argument(
        "--pansharpen_bridge_chunk_size",
        type=int,
        default=16,
        help="Number of LR basis images per exact downsampling Gram batch.",
    )
    parser.add_argument("--pansharpen_bridge_band_chunk_size", type=int, default=4)
    parser.add_argument("--pansharpen_bridge_gpu_cache_mb", type=float, default=256.0)
    parser.add_argument("--pansharpen_bridge_eigh_dtype", choices=["auto", "float64"], default="auto")
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument(
        "--metrics_device",
        choices=["cuda", "cpu"],
        default=None,
        help="Final evaluation device (defaults to --device).",
    )
    parser.add_argument("--timesteps", type=int, default=1400)
    parser.add_argument("--eta", type=float, default=1.0)
    parser.add_argument("--vs2m_spatial_rank", type=int, default=16)
    parser.add_argument("--vs2m_spectral_rank", type=int, default=6)
    parser.add_argument("--vs2m_time_rank", type=int, default=3)
    parser.add_argument("--vs2m_spectral_smooth", type=float, default=0.05)
    parser.add_argument(
        "--vs2m_bias_spectral_smooth_scale",
        type=float,
        default=1.0,
    )
    parser.add_argument(
        "--vs2m_two_state_spectral",
        type=float,
        default=2.0,
    )
    parser.add_argument(
        "--vs2m_two_state_spectral_power",
        type=float,
        default=2.0,
    )
    parser.add_argument(
        "--vs2m_trajectory_curvature",
        type=float,
        default=0.01,
    )
    parser.add_argument(
        "--vs2m_bias_init",
        choices=[
            "auto",
            "constant",
            "robust_band_median",
        ],
        default="auto",
    )
    parser.add_argument("--vs2m_bias_value", type=float, default=0.5)
    parser.add_argument("--vs2m_ema_weight", type=float, default=None)
    parser.add_argument(
        "--vs2m_spectral_freeze_until",
        type=float,
        default=0.06,
    )
    parser.add_argument(
        "--vs2m_spectral_slow_until",
        type=float,
        default=0.30,
    )
    parser.add_argument(
        "--vs2m_spectral_slow_lr_mult",
        type=float,
        default=0.25,
    )
    parser.add_argument(
        "--vs2m_late_shift_late_start",
        type=float,
        default=0.8,
    )
    parser.add_argument(
        "--vs2m_late_shift_late_inner",
        type=int,
        default=2,
    )

    parser.add_argument("--vem_inner_steps", type=int, default=2)
    parser.add_argument("--vem_sparse_local_steps", type=int, default=2)
    parser.add_argument("--vem_update_interval", type=int, default=1)
    parser.add_argument("--vem_start_fraction", type=float, default=0.0)
    parser.add_argument(
        "--vem_update_end_fraction",
        type=float,
        default=0.8,
    )
    parser.add_argument(
        "--vem_clean_prior",
        type=float,
        default=0.94,
    )
    parser.add_argument(
        "--vem_mixture_prior_strength",
        type=float,
        default=64.0,
    )
    parser.add_argument(
        "--vem_sparse_student_nu",
        type=float,
        default=4.0,
    )
    parser.add_argument(
        "--vem_outlier_component_sigma",
        type=float,
        default=0.45,
    )
    parser.add_argument("--vem_sigma_a0", type=float, default=2.0)
    parser.add_argument("--vem_sigma_b0", type=float, default=1e-4)
    parser.add_argument("--vem_min_variance", type=float, default=1e-5)
    parser.add_argument("--vem_eps", type=float, default=1e-6)
    parser.add_argument("--vem_init_sparse_threshold", type=float, default=3.0)
    parser.add_argument("--vem_init_sparse_slope", type=float, default=1.0)
    parser.add_argument("--vem_init_spatial_window", type=int, default=5)
    parser.add_argument("--vem_init_spectral_window", type=int, default=7)
    parser.add_argument("--vem_init_spectral_mix", type=float, default=0.3)
    parser.add_argument(
        "--physical_loss_weight",
        type=float,
        default=1.0,
    )

    parser.add_argument("--show_progress", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--skip_mat_output",
        action="store_true",
        default=False,
    )
    parser.add_argument(
        "--output_root",
        default=str(BASE_DIR / "results" / "single_trajectory"),
    )
    parser.add_argument("--output_dir", default="")
    argv_tokens = list(argv) if argv is not None else sys.argv[1:]
    argv_tokens = _config_arguments(parser, argv_tokens) + argv_tokens
    args = parser.parse_args(argv_tokens)
    if args.vs2m_ema_weight is None:
        args.vs2m_ema_weight = (
            0.95 if args.operator == "pansharpening" else 0.98
        )
    if args.vs2m_bias_init == "auto":
        args.vs2m_bias_init = (
            "robust_band_median"
            if args.operator in {"bandmiss", "pansharpening"}
            else "constant"
        )

    if args.timesteps < 3:
        parser.error("Temporal Tucker requires at least three timesteps")
    if args.vs2m_spatial_rank <= 0:
        parser.error("VS2M ranks must be positive")
    if args.vs2m_spectral_rank <= 0:
        parser.error("--vs2m_spectral_rank must be positive")
    if args.vs2m_time_rank < 1:
        parser.error("Temporal Tucker requires --vs2m_time_rank >= 1")
    if not 0.0 <= args.eta <= 1.0:
        parser.error("--eta must lie in [0, 1]")
    if not 0.0 <= args.vs2m_ema_weight < 1.0:
        parser.error("--vs2m_ema_weight must lie in [0, 1)")
    if not 0.0 <= args.vs2m_late_shift_late_start <= 1.0:
        parser.error("--vs2m_late_shift_late_start must lie in [0, 1]")
    if args.vs2m_late_shift_late_inner <= 0:
        parser.error("--vs2m_late_shift_late_inner must be positive")
    if args.vem_inner_steps <= 0 or args.vem_sparse_local_steps <= 0:
        parser.error("VEM iteration counts must be positive")
    if args.vem_update_interval <= 0:
        parser.error("--vem_update_interval must be positive")
    if not 0.0 <= args.vem_start_fraction < args.vem_update_end_fraction <= 1.0:
        parser.error(
            "VEM update fractions must satisfy "
            "0 <= start < end <= 1"
        )
    if not 0.0 < args.vem_clean_prior < 1.0:
        parser.error("--vem_clean_prior must lie in (0, 1)")
    if not 0.0 < args.mtf_gnyq < 1.0:
        parser.error("--mtf_gnyq must lie strictly in (0, 1)")
    if args.mtf_kernel_size <= 0 or args.mtf_kernel_size % 2 != 1:
        parser.error("--mtf_kernel_size must be a positive odd integer")
    if args.pan_response_init_steps < 0:
        parser.error("--pan_response_init_steps must be nonnegative")
    if args.pan_response_init_max_points <= 0:
        parser.error("--pan_response_init_max_points must be positive")
    if args.pansharpen_bridge_chunk_size <= 0:
        parser.error("--pansharpen_bridge_chunk_size must be positive")
    if args.pansharpen_bridge_band_chunk_size <= 0:
        parser.error("--pansharpen_bridge_band_chunk_size must be positive")
    _nonnegative(parser, args.pansharpen_bridge_gpu_cache_mb, "--pansharpen_bridge_gpu_cache_mb")
    if not 0.0 <= args.pansharpen_pan_response_freeze_until <= 1.0:
        parser.error(
            "--pansharpen_pan_response_freeze_until must lie in [0, 1]"
        )
    if not 0.0 < args.pansharpen_lr_precision_quantile <= 1.0:
        parser.error(
            "--pansharpen_lr_precision_quantile must lie in (0, 1]"
        )

    positive_values = (
        (args.vem_sparse_student_nu - 1.0, "--vem_sparse_student_nu - 1"),
        (
            args.vs2m_two_state_spectral_power,
            "--vs2m_two_state_spectral_power",
        ),
        (args.vem_sigma_a0 - 1.0, "--vem_sigma_a0 - 1"),
        (args.vem_sigma_b0, "--vem_sigma_b0"),
        (args.vem_min_variance, "--vem_min_variance"),
        (args.vem_eps, "--vem_eps"),
        (args.vem_init_sparse_slope, "--vem_init_sparse_slope"),
        (args.pan_response_init_lr, "--pan_response_init_lr"),
        (
            args.pansharpen_pan_schedule_power,
            "--pansharpen_pan_schedule_power",
        ),
    )
    for value, option in positive_values:
        _positive(parser, value, option)
    nonnegative_values = (
        (args.vs2m_spectral_smooth, "--vs2m_spectral_smooth"),
        (
            args.vs2m_bias_spectral_smooth_scale,
            "--vs2m_bias_spectral_smooth_scale",
        ),
        (args.vs2m_two_state_spectral, "--vs2m_two_state_spectral"),
        (
            args.vs2m_trajectory_curvature,
            "--vs2m_trajectory_curvature",
        ),
        (args.physical_loss_weight, "--physical_loss_weight"),
        (
            args.pan_response_init_smoothness,
            "--pan_response_init_smoothness",
        ),
        (args.pansharpen_lr_weight, "--pansharpen_lr_weight"),
        (
            args.pansharpen_pan_intensity_weight,
            "--pansharpen_pan_intensity_weight",
        ),
        (
            args.pansharpen_pan_gradient_weight,
            "--pansharpen_pan_gradient_weight",
        ),
        (
            args.pansharpen_pan_response_smooth,
            "--pansharpen_pan_response_smooth",
        ),
        (
            args.pansharpen_pan_response_lr_mult,
            "--pansharpen_pan_response_lr_mult",
        ),
    )
    for value, option in nonnegative_values:
        _nonnegative(parser, value, option)
    if args.vem_init_spatial_window <= 0:
        parser.error("--vem_init_spatial_window must be positive")
    if args.vem_init_spectral_window <= 0:
        parser.error("--vem_init_spectral_window must be positive")
    if not 0.0 <= args.vem_init_spectral_mix <= 1.0:
        parser.error("--vem_init_spectral_mix must lie in [0, 1]")

    config = dict2namespace(copy.deepcopy(DEFAULT_CONFIG))
    data_path = Path(args.data_path)
    config.data.root = str(data_path.parent)
    config.data.filename = data_path.name
    if args.device == "cuda":
        if not torch.cuda.is_available():
            parser.error("--device cuda requires an available CUDA device")
        config.device = torch.device("cuda")
    else:
        config.device = torch.device("cpu")
    args.metrics_device = args.metrics_device or args.device
    if not args.skip_gt_metrics and args.metrics_device == "cuda" and not torch.cuda.is_available():
        parser.error(
            "--metrics_device cuda requires an available CUDA device"
        )
    configure_reproducibility(args.seed)
    return args, config


def configure_reproducibility(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["VITTA_DETERMINISTIC"] = "1"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)


def main(argv=None):
    main_start = time.perf_counter()
    args, config = parse_args_and_config(argv)
    data_stem = Path(config.data.filename).stem
    if args.output_dir:
        output_directory = Path(args.output_dir)
    else:
        output_directory = Path(args.output_root) / args.operator / data_stem
    output_directory.mkdir(parents=True, exist_ok=True)

    print(f"VITTA output: {output_directory}")
    runner = Diffusion(args, config, device=config.device)
    metrics = runner.sample(output_directory)
    metrics["time_main_seconds"] = float(
        time.perf_counter() - main_start
    )

    metrics_path = output_directory / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
