"""Single-trajectory noisy pansharpening for VITTA."""

from __future__ import annotations

import time

import torch
from tqdm import tqdm

from functions.denoising import (
    _bridge_observation_reliability_precision,
    _hwc_from_chw_batch,
    _sync_if_cuda,
    _vs2m_inner_budget,
    compute_alpha,
)
from runners.linear_bridge import LinearObservationBridge
from runners.latent_em import latent_em_step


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
    bridge_transition_count = 0

    executed_diffusion_step_count = 0
    vs2m_update_call_count = 0
    vs2m_diffusion_prefit_call_count = 0
    vs2m_late_shift_extra_update_count = 0
    vem_posterior_update_count = 0
    vem_posterior_first_update_iteration = 0

    all_pairs = list(zip(reversed(seq_list), reversed(seq_next), strict=True))
    progress_bar = tqdm(
        all_pairs,
        total=len(all_pairs),
        desc="VITTA pansharpening",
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
        if vem_update_due and vem_state is not None:
            model.set_trajectory_context(iteration_index, len(seq_list))
            residual_reference_hr = model.diffusion_prefit_reference(
                _hwc_from_chw_batch(xt).detach(),
                alpha,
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
            observation_bridge.refresh(
                lr_observation_hwc,
                _bridge_observation_reliability_precision(vem_result),
            )

        model.set_pansharpening_vem(vem_result)
        if vem_result is None:
            hr_reliability = None
        else:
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
            next_coordinates = observation_bridge.step(
                x0_t, estimated_noise, sigma_next, eta_c,
            )
            if int(next_step) >= 0:
                bridge_transition_count += 1
            xt_next = alpha_next.sqrt() * next_coordinates

    _sync_if_cuda(device)
    diffusion_seconds = time.perf_counter() - diffusion_start
    final_hwc = _hwc_from_chw_batch(
        ((xt_next.detach() + 1.0) / 2.0).clamp(0.0, 1.0)
    )

    metrics = {
        "diffusion_step_count": int(len(seq_list)),
        "executed_diffusion_step_count": int(executed_diffusion_step_count),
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
        "pansharpen_initialization": "forward_diffusion_from_upsampled_lrms",
        "sampling_bridge_mode": (
            "exact_whitened_downsampling_reliability_three_case"
        ),
        "pansharpen_bridge_transition_count": int(bridge_transition_count),
        "pansharpen_bridge_chunk_size": int(args.pansharpen_bridge_chunk_size),
        "pansharpen_bridge_observation_center": "raw_lrms",
        "pansharpen_bridge_covariance_projection": "exact_precision_whitened_operator",
        "pansharpen_bridge_precision_policy": "raw_observation_precision",
        "pansharpen_vem_domain": "noisy_lrms_grid",
        "pansharpen_pan_response_mode": "blind_nonnegative_simplex",
        "time_observation_setup_seconds": float(observation_setup_seconds),
        "time_diffusion_seconds": float(diffusion_seconds),
    }
    return metrics, final_hwc.detach().cpu()
