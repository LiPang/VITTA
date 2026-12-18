"""Single-trajectory noisy pansharpening for VITTA."""

from __future__ import annotations

import time

import torch
from tqdm import tqdm

from functions.denoising import (
    _bridge_observation_reliability_precision,
    compute_alpha,
)
from runners.linear_bridge import LinearObservationBridge
from runners.latent_em import latent_em_step
from runners.pansharpening import (
    iterative_backprojection_update,
    normalized_precision_weights,
    vem_clean_observation,
)


def _hwc_from_chw_batch(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.squeeze(0).permute(1, 2, 0)


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _should_run_diffusion_prefit(vem_update_due, vem_state, args) -> bool:
    return bool(
        vem_update_due
        and args.vem_residual_reference == "diffusion_prefit"
        and vem_state is not None
    )


def _vs2m_inner_budget(iteration_index, total_iterations, args) -> int:
    step_index = int(iteration_index) - 1
    total_steps = max(int(total_iterations), 1)
    progress = float(step_index) / float(max(total_steps - 1, 1))
    if progress >= float(args.vs2m_late_shift_late_start):
        return max(int(args.vs2m_late_shift_late_inner), 1)
    return 1


def _backprojection_step(iteration_index, total_iterations, args) -> float:
    maximum = float(args.pansharpen_dc_weight)
    if maximum <= 0.0:
        return 0.0
    total_steps = max(int(total_iterations), 1)
    progress = float(max(int(iteration_index) - 1, 0)) / float(
        max(total_steps - 1, 1)
    )
    start = float(args.pansharpen_dc_start_fraction)
    if progress < start:
        return 0.0
    if start >= 1.0:
        normalized = 1.0
    else:
        normalized = (progress - start) / max(1.0 - start, 1e-12)
    return maximum * normalized ** float(args.pansharpen_dc_power)


def _final_vem_stats(vem_history):
    if not vem_history:
        return {}
    return {
        name: float(value)
        for name, value in vem_history[-1][1].items()
    }


def efficient_pansharpening_steps(
    initial_reconstruction_hwc,
    lr_observation_hwc,
    pan_observation_hw,
    initial_noise,
    seq,
    model,
    downsampler,
    betas,
    *,
    eta_c,
    args,
):
    """Restore an HR spectral cube from noisy LRMS and an observed PAN image.

    The LR two-state posterior, trajectory-aware Tucker reconstruction, blind PAN
    projection, and known-downsampling consistency are all updated within one
    reverse-diffusion trajectory. The raw LR observation and frozen Gaussian
    variances also condition each nonterminal transition through the same
    three-case bridge as denoising and band-missing restoration. No SRF weights
    or clean LRMS values enter the procedure.
    """
    seq_list = list(seq)
    if not seq_list:
        raise ValueError("The diffusion timestep sequence is empty")
    device = initial_noise.device
    initial_reconstruction_hwc = torch.as_tensor(
        initial_reconstruction_hwc,
        device=device,
        dtype=torch.float32,
    )
    lr_observation_hwc = torch.as_tensor(
        lr_observation_hwc,
        device=device,
        dtype=torch.float32,
    )
    pan_observation_hw = torch.as_tensor(
        pan_observation_hw,
        device=device,
        dtype=torch.float32,
    )
    if initial_reconstruction_hwc.ndim != 3:
        raise ValueError("Pansharpening initialization must use HWC layout")
    if lr_observation_hwc.ndim != 3:
        raise ValueError("Noisy LRMS observation must use HWC layout")
    if pan_observation_hw.ndim != 2:
        raise ValueError("PAN observation must use HW layout")

    model.configure_pansharpening(
        downsampler,
        lr_observation_hwc,
        pan_observation_hw,
    )
    model.set_pansharpening_vem(None)

    largest_alpha = compute_alpha(
        betas,
        (torch.ones(initial_noise.size(0), device=device) * seq_list[-1]).long(),
    )
    initial_diffusion = (
        initial_reconstruction_hwc.permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0
    )
    x = (
        largest_alpha.sqrt() * initial_diffusion
        + (1.0 - largest_alpha).sqrt() * initial_noise
    )

    n = int(x.size(0))
    seq_next = [-1] + seq_list[:-1]
    xt_next = x
    x0_t = initial_diffusion
    average_hwc = initial_reconstruction_hwc.detach().clone()
    vem_state = None
    vem_result = None
    vem_history = []
    lr_clean_target = lr_observation_hwc.detach()
    lr_loss_weight = torch.ones_like(lr_observation_hwc)
    hr_reliability = None
    latest_backprojection_stats = {}
    _sync_if_cuda(device)
    setup_start = time.perf_counter()
    observation_bridge = LinearObservationBridge(
        downsampler,
        channels=int(initial_reconstruction_hwc.shape[-1]),
        device=device,
        dtype=initial_noise.dtype,
        gram_chunk_size=args.pansharpen_bridge_chunk_size,
        band_chunk_size=args.pansharpen_bridge_band_chunk_size,
        gpu_cache_mb=args.pansharpen_bridge_gpu_cache_mb,
        eigh_dtype=args.pansharpen_bridge_eigh_dtype,
        show_progress=args.show_progress,
    )
    observation_bridge.refresh(lr_observation_hwc)
    _sync_if_cuda(device)
    observation_setup_seconds = time.perf_counter() - setup_start
    bridge_history = []
    bridge_transition_count = 0

    executed_diffusion_step_count = 0
    vs2m_update_call_count = 0
    vs2m_diffusion_prefit_call_count = 0
    vs2m_late_shift_extra_update_count = 0
    vem_posterior_update_count = 0
    vem_posterior_first_update_iteration = 0
    backprojection_update_count = 0
    step_budget_stop = False

    all_pairs = list(zip(reversed(seq_list), reversed(seq_next)))
    progress_bar = tqdm(
        all_pairs,
        total=len(all_pairs),
        desc=f"VITTA {args.vs2m_model} pansharpening trajectory",
        disable=not args.show_progress,
    )
    _sync_if_cuda(device)
    diffusion_start = time.perf_counter()
    for iteration_index, (current_step, next_step) in enumerate(
        progress_bar,
        start=1,
    ):
        executed_diffusion_step_count = int(iteration_index)
        with torch.no_grad():
            current_t = (
                torch.ones(n, device=device) * int(current_step)
            ).long()
            next_t = (
                torch.ones(n, device=device) * int(next_step)
            ).long()
            alpha = compute_alpha(betas, current_t)
            alpha_next = compute_alpha(betas, next_t)
            if iteration_index == 1:
                xt = x
            else:
                xt = xt_next
                average_hwc = _hwc_from_chw_batch(
                    ((x0_t + 1.0) / 2.0).clamp(0.0, 1.0)
                ).detach()

        trajectory_fraction = float(iteration_index) / float(len(seq_list))
        use_vem = bool(
            trajectory_fraction >= float(args.vem_start_fraction)
            and trajectory_fraction <= float(args.vem_update_end_fraction)
        )
        vem_update_due = bool(
            use_vem
            and (iteration_index - 1) % max(int(args.vem_update_interval), 1)
            == 0
        )
        residual_reference_hr = average_hwc
        if _should_run_diffusion_prefit(vem_update_due, vem_state, args):
            model.set_trajectory_context(iteration_index, len(seq_list))
            residual_reference_hr = model.diffusion_prefit_reference(
                _hwc_from_chw_batch(xt).detach(),
                alpha,
                average_hwc,
            )
            vs2m_update_call_count += 1
            vs2m_diffusion_prefit_call_count += 1

        if vem_update_due:
            residual_reference_lr = downsampler.forward_hwc(
                residual_reference_hr
            ).detach()
            vem_result = latent_em_step(
                residual_reference_lr,
                lr_observation_hwc,
                vem_state,
                args,
            )
            vem_posterior_update_count += 1
            if vem_posterior_first_update_iteration == 0:
                vem_posterior_first_update_iteration = int(iteration_index)
            vem_state = vem_result["state"]
            vem_history.append(
                [int(iteration_index), dict(vem_result["stats"])]
            )
            observation_bridge.refresh(
                lr_observation_hwc,
                _bridge_observation_reliability_precision(vem_result, args),
            )

        model.set_pansharpening_vem(vem_result)
        lr_clean_target = vem_clean_observation(
            lr_observation_hwc,
            vem_result,
        )
        if vem_result is None:
            lr_loss_weight = torch.ones_like(lr_observation_hwc)
            hr_reliability = None
        else:
            lr_loss_weight = normalized_precision_weights(
                vem_result.get("precision"),
                vem_result.get("reliability"),
                quantile=float(args.pansharpen_lr_precision_quantile),
            )
            if lr_loss_weight is None:
                lr_loss_weight = torch.ones_like(lr_observation_hwc)
            hr_reliability = downsampler.upsample_hwc(
                vem_result["reliability"],
                mode="nearest",
            ).clamp(0.0, 1.0)

        model.set_trajectory_context(iteration_index, len(seq_list))
        inner_budget = _vs2m_inner_budget(
            iteration_index,
            len(seq_list),
            args,
        )
        recon_hwc = average_hwc
        current_average_hwc = average_hwc
        for budget_index in range(inner_budget):
            recon_hwc = model.optimize(
                _hwc_from_chw_batch(xt).detach(),
                alpha,
                hr_reliability,
                current_average_hwc,
            )
            vs2m_update_call_count += 1
            if budget_index > 0:
                vs2m_late_shift_extra_update_count += 1
            current_average_hwc = recon_hwc.detach()

        dc_step = _backprojection_step(
            iteration_index,
            len(seq_list),
            args,
        ) * float(args.physical_loss_weight)
        if dc_step > 0.0:
            recon_hwc, latest_backprojection_stats = (
                iterative_backprojection_update(
                    recon_hwc,
                    lr_clean_target,
                    lr_loss_weight,
                    downsampler,
                    step_size=dc_step,
                )
            )
            backprojection_update_count += 1

        x0_t = (
            recon_hwc.permute(2, 0, 1).unsqueeze(0).to(device) * 2.0 - 1.0
        )
        estimated_noise = (
            xt - alpha.sqrt() * x0_t
        ) / (1.0 - alpha).sqrt().clamp_min(1e-8)
        with torch.no_grad():
            sigma_next = (
                (1.0 - alpha_next).sqrt()[0, 0, 0, 0]
                / alpha_next.sqrt()[0, 0, 0, 0].clamp_min(1e-8)
            )
            next_coordinates, bridge_stats = observation_bridge.step(
                x0_t, estimated_noise, sigma_next, eta_c,
            )
            if int(next_step) >= 0:
                bridge_transition_count += 1
                bridge_stats["observed_bridge_uses_reliability_precision"] = float(
                    vem_result is not None
                )
                bridge_history.append([int(iteration_index), bridge_stats])
            xt_next = alpha_next.sqrt() * next_coordinates

        if (
            int(args.max_diffusion_steps) > 0
            and int(iteration_index) >= int(args.max_diffusion_steps)
        ):
            step_budget_stop = True
            break

    if vem_result is not None:
        final_vem_record = [
            int(executed_diffusion_step_count),
            dict(vem_result["stats"]),
        ]
        if (
            vem_history
            and int(vem_history[-1][0])
            == int(executed_diffusion_step_count)
        ):
            vem_history[-1] = final_vem_record
        else:
            vem_history.append(final_vem_record)

    _sync_if_cuda(device)
    diffusion_seconds = time.perf_counter() - diffusion_start
    if step_budget_stop:
        final_hwc = _hwc_from_chw_batch(
            ((x0_t.detach() + 1.0) / 2.0).clamp(0.0, 1.0)
        ).detach()
        final_source = "x0_declared_endpoint"
    else:
        final_hwc = _hwc_from_chw_batch(
            ((xt_next.detach() + 1.0) / 2.0).clamp(0.0, 1.0)
        ).detach()
        final_source = "xt_next"

    metrics = {
        "diffusion_step_count": int(len(seq_list)),
        "executed_diffusion_step_count": int(executed_diffusion_step_count),
        "max_diffusion_steps": int(args.max_diffusion_steps),
        "step_budget_stop": bool(step_budget_stop),
        "final_source": str(final_source),
        "executed_steps": int(executed_diffusion_step_count),
        "requested_steps": int(args.timesteps),
        "vs2m_update_call_count": int(vs2m_update_call_count),
        "vs2m_diffusion_prefit_call_count": int(
            vs2m_diffusion_prefit_call_count
        ),
        "vs2m_late_shift_extra_update_count": int(
            vs2m_late_shift_extra_update_count
        ),
        "vem_posterior_update_count": int(vem_posterior_update_count),
        "vem_posterior_first_update_iteration": int(
            vem_posterior_first_update_iteration
        ),
        "pansharpen_backprojection_update_count": int(
            backprojection_update_count
        ),
        "pansharpen_initialization": "forward_diffusion_from_upsampled_lrms",
        "sampling_bridge_mode": (
            "exact_whitened_downsampling_reliability_three_case"
        ),
        "pansharpen_bridge_transition_count": int(bridge_transition_count),
        "pansharpen_bridge_history": bridge_history,
        "pansharpen_bridge_chunk_size": int(args.pansharpen_bridge_chunk_size),
        "pansharpen_bridge_observation_center": "raw_lrms",
        "pansharpen_bridge_covariance_projection": "exact_precision_whitened_operator",
        "pansharpen_bridge_precision_policy": "raw_observation_precision",
        "pansharpen_vem_domain": "noisy_lrms_grid",
        "pansharpen_pan_response_mode": "blind_nonnegative_simplex",
        "vem_history": vem_history,
        "time_observation_setup_seconds": float(observation_setup_seconds),
        "time_diffusion_seconds": float(diffusion_seconds),
        "vem_residual_reference": str(args.vem_residual_reference),
        "vem_prefit_residual_envelope": "removed",
    }
    metrics.update(latest_backprojection_stats)
    if bridge_history:
        metrics.update(bridge_history[-1][1])
    metrics.update(_final_vem_stats(vem_history))
    return metrics, final_hwc.detach().cpu()
