import time

import torch
from tqdm import tqdm

from runners.latent_em import latent_em_step
from runners.reliability_bridge import (
    observed_reliability_three_case_bridge_update,
)


# This module owns the reverse diffusion trajectory orchestration. The latent
# corruption model, Tucker tensor model, and reliability bridge live in runners.
def compute_alpha(beta, t):
    beta = torch.cat([torch.zeros(1).to(beta.device), beta], dim=0)
    alpha = (1 - beta).cumprod(dim=0).index_select(0, t + 1).view(-1, 1, 1, 1)
    return alpha


def _hwc_from_chw_batch(tensor):
    return tensor.squeeze(0).permute(1, 2, 0)


def _measurement_consistent_initial_state(
    observation_diffusion,
    initial_noise,
    remaining_noise_scale,
    largest_sigmas,
    observed_mask_chw=None,
):
    """Initialize observed modes from data and nullspace modes from noise."""
    observed_initial = (
        observation_diffusion + remaining_noise_scale * initial_noise
    ) / largest_sigmas
    if observed_mask_chw is None:
        return observed_initial
    mask = torch.as_tensor(
        observed_mask_chw,
        device=initial_noise.device,
        dtype=torch.bool,
    )
    if tuple(mask.shape) != tuple(initial_noise.shape):
        shape_delta = int(initial_noise.ndim) - int(mask.ndim)
        if shape_delta < 0:
            raise ValueError(
                "Observed-coordinate mask cannot be broadcast to the initial "
                "diffusion sample"
            )
        aligned_shape = (1,) * shape_delta + tuple(mask.shape)
        broadcastable = all(
            int(mask_size) in (1, int(sample_size))
            for mask_size, sample_size in zip(
                aligned_shape,
                initial_noise.shape,
            )
        )
        if not broadcastable:
            raise ValueError(
                "Observed-coordinate mask cannot be broadcast to the initial "
                "diffusion sample"
            )
        mask = mask.reshape(aligned_shape).expand_as(initial_noise)
    return torch.where(mask, observed_initial, initial_noise)


def _sync_if_cuda(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _should_run_diffusion_prefit(vem_update_due, vem_state, args):
    """Select prefit only when its reference will be consumed by latent inference."""
    if not vem_update_due:
        return False
    if args.vem_residual_reference != "diffusion_prefit":
        return False
    if vem_state is None:
        return False
    return True


def _quantile_for_stats(values, q_value):
    flat_values = values.detach().float().reshape(-1)
    return torch.quantile(flat_values, float(q_value))


def _vs2m_inner_budget(iteration_index, total_iterations, args):
    step_index = int(iteration_index) - 1
    total_steps = max(int(total_iterations), 1)
    progress = float(step_index) / float(max(total_steps - 1, 1))
    late_start = float(args.vs2m_late_shift_late_start)
    late_inner = max(int(args.vs2m_late_shift_late_inner), 1)
    if progress >= late_start:
        return late_inner
    return 1


def _final_vem_stats(vem_history):
    if not vem_history:
        return {}
    final_stats = vem_history[-1][1]
    return {name: float(value) for name, value in final_stats.items()}


def _should_use_observation_reliability(vem_result):
    """Use the shared endpoint-free precision in the raw-centered denoising bridge."""
    return vem_result is not None


def _observation_reliability_precision(vem_result):
    """Return the frozen endpoint-free observation precision."""
    return vem_result["precision"]


def _bridge_observation_reliability_precision(vem_result, args):
    """Apply the same site scale and cap used by the Tucker objective."""
    reference_sigma = float(args.vem_bridge_reference_sigma)
    if reference_sigma > 0.0:
        hard_threshold = float(args.vem_bridge_hard_sparse_threshold)
        if hard_threshold > 0.0:
            sparse_probability = vem_result.get("sparse_probability")
            if sparse_probability is None:
                sparse_probability = vem_result["state"]["responsibility"][..., 1]
            relative_reliability = (
                sparse_probability < hard_threshold
            ).to(dtype=sparse_probability.dtype)
        else:
            relative_reliability = vem_result["reliability"].clamp(
                min=0.0,
                max=1.0,
            )
        reference_precision_01 = 4.0 / (reference_sigma * reference_sigma)
        precision = reference_precision_01 * relative_reliability
    else:
        precision = _observation_reliability_precision(vem_result)
    return precision.detach().clamp_min(0.0)


def efficient_generalized_steps(
    initial_reconstruction_hwc,
    observation_hwc,
    observation_mask_hwc,
    x,
    seq,
    model,
    b,
    etaC,
    args=None,
):
    seq_list = list(seq)
    _sync_if_cuda(x.device)
    setup_start = time.perf_counter()
    largest_alphas = compute_alpha(
        b,
        (torch.ones(x.size(0)) * seq_list[-1])
        .to(x.device)
        .long(),
    )
    largest_sigmas = (1 - largest_alphas).sqrt() / largest_alphas.sqrt()
    coordinate_count = x.shape[1] * x.shape[2] * x.shape[3]
    init_variance_raw = (
        largest_sigmas.view(-1, 1) ** 2
        - torch.ones(
            x.shape[0],
            coordinate_count,
            device=x.device,
        )
    )
    bridge_init_stats = {
        "bridge_init_variance_min": float(
            torch.min(init_variance_raw).detach().cpu().item()
        ),
        "bridge_init_variance_negative_count": float(
            torch.sum(init_variance_raw < 0).detach().cpu().item()
        ),
        "bridge_init_variance_negative_rate": float(
            torch.mean((init_variance_raw < 0).float())
            .detach()
            .cpu()
            .item()
        ),
    }

    observation_hwc = torch.as_tensor(
        observation_hwc,
        device=x.device,
        dtype=torch.float32,
    )
    initial_reconstruction_hwc = torch.as_tensor(
        initial_reconstruction_hwc,
        device=x.device,
        dtype=torch.float32,
    )
    observation_mask_hwc = torch.as_tensor(
        observation_mask_hwc,
        device=x.device,
        dtype=torch.bool,
    )
    if tuple(observation_mask_hwc.shape) != tuple(observation_hwc.shape):
        raise ValueError(
            "Observation and known-band mask must share the same HWC shape"
        )
    has_missing_observations = not bool(
        torch.all(observation_mask_hwc).detach().cpu().item()
    )
    if not bool(torch.any(observation_mask_hwc).detach().cpu().item()):
        raise ValueError("At least one observation coordinate is required")
    observed_coordinate_mask = (
        observation_mask_hwc.permute(2, 0, 1).reshape(-1)
        if has_missing_observations
        else None
    )
    vem_observation_mask = (
        observation_mask_hwc if has_missing_observations else None
    )
    observation_diffusion = (
        observation_hwc.permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0
    )
    remaining_s = init_variance_raw
    remaining_s = (
        remaining_s.view(x.shape[0], x.shape[1], x.shape[2], x.shape[3])
        .clamp_min(0.0)
        .sqrt()
    )
    initialization_mask_chw = (
        observation_mask_hwc.permute(2, 0, 1).unsqueeze(0)
        if has_missing_observations
        else None
    )
    x = _measurement_consistent_initial_state(
        observation_diffusion,
        x,
        remaining_s,
        largest_sigmas,
        initialization_mask_chw,
    )
    bridge_init_stats["bridge_init_observed_coordinate_count"] = float(
        torch.count_nonzero(observation_mask_hwc).detach().cpu().item()
    )
    bridge_init_stats["bridge_init_nullspace_coordinate_count"] = float(
        torch.count_nonzero(~observation_mask_hwc).detach().cpu().item()
    )
    bridge_init_stats["bridge_init_uses_nullspace_gaussian"] = float(
        has_missing_observations
    )

    n = x.size(0)
    seq_next = [-1] + seq_list[:-1]

    xt_next = x
    x0_t = x
    vem_state = None
    vem_result = None
    vem_history = []
    bridge_posterior_stats = {}
    observed_case_data_consistency_sum = 0.0
    observed_case_noise_dominated_sum = 0.0
    observed_case_equal_sum = 0.0
    observed_case_observed_sum = 0.0
    observed_case_step_count = 0
    average_hwc = initial_reconstruction_hwc.detach().clone()

    _sync_if_cuda(x.device)
    observation_setup_seconds = time.perf_counter() - setup_start
    diffusion_start = time.perf_counter()
    step_budget_stop = False
    executed_diffusion_step_count = 0
    vs2m_update_call_count = 0
    vs2m_diffusion_prefit_call_count = 0
    vem_posterior_update_count = 0
    vem_posterior_first_update_iteration = 0
    vs2m_late_shift_extra_update_count = 0
    all_pairs = list(zip(reversed(seq_list), reversed(seq_next)))
    progress = tqdm(
        all_pairs,
        total=len(all_pairs),
        desc=f"VITTA {args.vs2m_model} trajectory",
        disable=not args.show_progress,
    )
    for iteration_index, (i, j) in enumerate(progress, start=1):
        executed_diffusion_step_count = int(iteration_index)
        with torch.no_grad():
            t = (torch.ones(n) * i).to(x.device)
            next_t = (torch.ones(n) * j).to(x.device)
            at = compute_alpha(b, t.long())
            at_next = compute_alpha(b, next_t.long())
            if iteration_index == 1:
                xt = x.to(x.device)
            else:
                xt = xt_next.to(x.device)
                average_hwc = _hwc_from_chw_batch(torch.clamp((x0_t + 1.0) / 2.0, 0.0, 1.0)).detach()
        use_vem = (
            float(iteration_index) / float(len(seq_list)) >= float(args.vem_start_fraction)
            and float(iteration_index) / float(len(seq_list)) <= float(args.vem_update_end_fraction)
        )
        vem_interval = max(int(args.vem_update_interval), 1)
        base_vem_update_due = bool(
            use_vem
            and (iteration_index - 1) % vem_interval == 0
        )
        vem_update_due = base_vem_update_due
        residual_reference_hwc = average_hwc
        ran_diffusion_prefit = False
        if _should_run_diffusion_prefit(vem_update_due, vem_state, args):
            model.set_trajectory_context(iteration_index, len(seq_list))
            residual_reference_hwc = model.diffusion_prefit_reference(
                _hwc_from_chw_batch(xt).detach(),
                at,
                average_hwc,
            )
            ran_diffusion_prefit = True
            vs2m_update_call_count += 1
            vs2m_diffusion_prefit_call_count += 1
        if vem_update_due:
            vem_result = latent_em_step(
                residual_reference_hwc,
                observation_hwc,
                vem_state,
                args,
                observation_mask=vem_observation_mask,
            )
            vem_posterior_update_count += 1
            if vem_posterior_first_update_iteration == 0:
                vem_posterior_first_update_iteration = int(iteration_index)
            vem_state = vem_result["state"]
        if vem_update_due:
            vem_history.append([int(iteration_index), dict(vem_result["stats"])])

        model.set_trajectory_context(iteration_index, len(seq_list))
        if vem_result is None:
            vem_precision = None
        else:
            vem_precision = vem_result["reliability"]
        vs2m_inner_budget = _vs2m_inner_budget(
            iteration_index,
            len(seq_list),
            args,
        )
        recon_hwc = average_hwc
        current_average_hwc = average_hwc
        for budget_index in range(vs2m_inner_budget):
            recon_hwc = model.optimize(
                _hwc_from_chw_batch(xt).detach(),
                at,
                vem_precision,
                current_average_hwc,
            )
            vs2m_update_call_count += 1
            if budget_index > 0:
                vs2m_late_shift_extra_update_count += 1
            current_average_hwc = recon_hwc.detach()
            x0_t = (
                recon_hwc.permute(2, 0, 1)
                .unsqueeze(0)
                .to(x.device)
                * 2.0
                - 1.0
            )

        use_observation_reliability = (
            _should_use_observation_reliability(vem_result)
        )

        et = (xt - at.sqrt() * x0_t) / (1 - at).sqrt()
        with torch.no_grad():
            sigma_next = (1 - at_next).sqrt()[0, 0, 0, 0] / at_next.sqrt()[0, 0, 0, 0]
            x0_coordinates = x0_t.reshape(x.shape[0], -1)
            noise_coordinates = et.reshape(x.shape[0], -1)
            observation_coordinates = observation_diffusion.reshape(
                x.shape[0],
                -1,
            )
            observed_residual = (
                observation_coordinates - x0_coordinates
            )
            bridge_singulars = torch.ones(
                coordinate_count,
                device=x.device,
                dtype=x.dtype,
            )
            bridge_observed_residual_normalized = observed_residual
            bridge_uses_reliability_precision = 0.0
            bridge_reliability_precision_flat = None
            if use_observation_reliability:
                reliability_precision_hwc = _bridge_observation_reliability_precision(
                    vem_result,
                    args,
                )
                reliability_precision_flat = (
                    0.25
                    * reliability_precision_hwc.permute(2, 0, 1).reshape(-1).to(
                        device=x.device,
                        dtype=x.dtype,
                    )
                ).clamp_min(0.0)
                if int(reliability_precision_flat.shape[0]) != int(
                    coordinate_count
                ):
                    raise ValueError(
                        "Reliability precision must contain one value "
                        "per restoration coordinate."
                    )
                bridge_singulars = torch.sqrt(
                    reliability_precision_flat.clamp_min(1e-12)
                )
                bridge_observed_residual_normalized = (
                    bridge_singulars.view(1, -1)
                    * observed_residual
                )
                bridge_uses_reliability_precision = 1.0
                bridge_reliability_precision_flat = (
                    reliability_precision_flat.detach()
                )
            observed_noise_std_over_s = torch.reciprocal(
                bridge_singulars.clamp_min(1e-12)
            )
            delta_hwc = (
                observed_noise_std_over_s.reshape(
                    x.shape[1],
                    x.shape[2],
                    x.shape[3],
                )
                .permute(1, 2, 0)
                .contiguous()
            )
            delta_hwc = torch.where(
                observation_mask_hwc,
                delta_hwc,
                torch.full_like(delta_hwc, float("inf")),
            )
            next_coordinates, bridge_posterior_stats = observed_reliability_three_case_bridge_update(
                x0_coordinates,
                sigma_next,
                bridge_singulars,
                observation_coordinates,
                observed_noise_std_over_s,
                bridge_observed_residual_normalized,
                etaC,
                et_v=noise_coordinates,
                observed_mask=observed_coordinate_mask,
            )
            bridge_posterior_stats["observed_bridge_uses_reliability_precision"] = float(
                bridge_uses_reliability_precision
            )
            bridge_posterior_stats["observed_bridge_uses_two_state_target"] = 0.0
            if bridge_reliability_precision_flat is not None:
                bridge_posterior_stats["observed_bridge_reliability_precision_mean"] = float(
                    torch.mean(bridge_reliability_precision_flat).detach().cpu().item()
                )
                bridge_posterior_stats["observed_bridge_reliability_precision_min"] = float(
                    torch.min(bridge_reliability_precision_flat).detach().cpu().item()
                )
                bridge_posterior_stats["observed_bridge_reliability_precision_p50"] = float(
                    _quantile_for_stats(bridge_reliability_precision_flat, 0.5).detach().cpu().item()
                )
                bridge_posterior_stats["observed_bridge_reliability_precision_max"] = float(
                    torch.max(bridge_reliability_precision_flat).detach().cpu().item()
                )
            observed_case_data_consistency_sum += float(bridge_posterior_stats["observed_case_data_consistency_count"])
            observed_case_noise_dominated_sum += float(bridge_posterior_stats["observed_case_noise_dominated_count"])
            observed_case_equal_sum += float(bridge_posterior_stats["observed_case_equal_count"])
            observed_case_observed_sum += float(bridge_posterior_stats["observed_bridge_dims"])
            observed_case_step_count += 1

            xt_next = (
                at_next.sqrt()[0, 0, 0, 0]
                * next_coordinates
            ).view(*x.shape)
            step_budget_reached = (
                int(args.max_diffusion_steps) > 0
                and int(iteration_index) >= int(args.max_diffusion_steps)
            )
            if step_budget_reached:
                step_budget_stop = True
                progress.update(1)
                break

    if vem_result is not None:
        final_vem_record = [
            int(executed_diffusion_step_count),
            dict(vem_result["stats"]),
        ]
        if vem_history and int(vem_history[-1][0]) == int(executed_diffusion_step_count):
            vem_history[-1] = final_vem_record
        else:
            vem_history.append(final_vem_record)

    _sync_if_cuda(x.device)
    diffusion_seconds = time.perf_counter() - diffusion_start
    if observed_case_step_count > 0:
        observed_step_count_float = float(observed_case_step_count)
        bridge_posterior_stats["observed_case_data_consistency_mean_over_steps"] = float(
            observed_case_data_consistency_sum / observed_step_count_float
        )
        bridge_posterior_stats["observed_case_noise_dominated_mean_over_steps"] = float(
            observed_case_noise_dominated_sum / observed_step_count_float
        )
        bridge_posterior_stats["observed_case_equal_mean_over_steps"] = float(
            observed_case_equal_sum / observed_step_count_float
        )
        bridge_posterior_stats["observed_case_data_consistency_rate_mean_over_steps"] = float(
            observed_case_data_consistency_sum / max(observed_case_observed_sum, 1e-12)
        )
        bridge_posterior_stats["observed_case_noise_dominated_rate_mean_over_steps"] = float(
            observed_case_noise_dominated_sum / max(observed_case_observed_sum, 1e-12)
        )
        bridge_posterior_stats["observed_case_equal_rate_mean_over_steps"] = float(
            observed_case_equal_sum / max(observed_case_observed_sum, 1e-12)
        )
    if step_budget_stop:
        sampler_final_hwc = _hwc_from_chw_batch(
            torch.clamp(
                (x0_t.detach() + 1.0) / 2.0,
                0.0,
                1.0,
            )
        ).detach()
        final_source = "x0_declared_endpoint"
    else:
        final_tensor = (
            (xt_next.detach() + 1.0) / 2.0
        ).clamp(0.0, 1.0)
        sampler_final_hwc = _hwc_from_chw_batch(final_tensor).detach()
        final_source = "xt_next"
    final_hwc = sampler_final_hwc.detach()
    metrics = {
        "diffusion_step_count": int(len(seq_list)),
        "executed_diffusion_step_count": int(executed_diffusion_step_count),
        "max_diffusion_steps": int(args.max_diffusion_steps),
        "step_budget_stop": bool(step_budget_stop),
        "final_source": final_source,
        "executed_steps": int(executed_diffusion_step_count),
        "requested_steps": int(args.timesteps),
        "vs2m_late_shift_late_start": float(args.vs2m_late_shift_late_start),
        "vs2m_late_shift_late_inner": int(args.vs2m_late_shift_late_inner),
        "vs2m_update_call_count": int(vs2m_update_call_count),
        "vs2m_diffusion_prefit_call_count": int(
            vs2m_diffusion_prefit_call_count
        ),
        "vem_posterior_update_count": int(vem_posterior_update_count),
        "vem_posterior_first_update_iteration": int(
            vem_posterior_first_update_iteration
        ),
        "vs2m_late_shift_extra_update_count": int(vs2m_late_shift_extra_update_count),
        "timestep_grid": args.timestep_grid,
        "vem_history": vem_history,
        "time_observation_setup_seconds": float(observation_setup_seconds),
        "time_diffusion_seconds": float(diffusion_seconds),
        "sampling_bridge_mode": (
            "reliability_three_case_with_nullspace"
            if has_missing_observations
            else "reliability_three_case"
        ),
        "known_missing_coordinate_count": int(
            torch.count_nonzero(~observation_mask_hwc).detach().cpu().item()
        ),
        "known_observed_coordinate_count": int(
            torch.count_nonzero(observation_mask_hwc).detach().cpu().item()
        ),
        "vem_residual_reference": str(args.vem_residual_reference),
        "vem_prefit_residual_envelope": "removed",
    }
    metrics.update(bridge_init_stats)
    metrics.update(bridge_posterior_stats)
    metrics.update(_final_vem_stats(vem_history))
    return metrics, final_hwc.detach().cpu()
