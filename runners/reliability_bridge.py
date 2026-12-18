import torch


def quantile_for_stats(values, q_value):
    flat_values = values.detach().float().reshape(-1)
    return torch.quantile(flat_values, float(q_value))


def _bridge_stats(
    *,
    mode,
    observed_noise_std,
    observed_transition_variance,
    data_count,
    noise_count,
    equal_count,
    observed_count,
    unobserved_count,
):
    threshold_flat = observed_noise_std.reshape(-1)
    if observed_transition_variance.numel() > 0:
        transition_mean = float(
            torch.mean(observed_transition_variance).detach().cpu().item()
        )
        transition_min = float(
            torch.min(observed_transition_variance).detach().cpu().item()
        )
        transition_negative_rate = float(
            torch.mean((observed_transition_variance < 0.0).float())
            .detach()
            .cpu()
            .item()
        )
    else:
        transition_mean = 0.0
        transition_min = 0.0
        transition_negative_rate = 0.0
    observed_denominator = max(float(observed_count), 1e-12)
    total_count = int(observed_count) + int(unobserved_count)
    return {
        "observed_bridge_mode": str(mode),
        "observed_bridge_dims": float(observed_count),
        "unobserved_bridge_dims": float(unobserved_count),
        "nullspace_bridge_dims": float(unobserved_count),
        "observed_bridge_fraction": float(
            float(observed_count) / max(float(total_count), 1e-12)
        ),
        "observed_case_data_consistency_count": float(data_count),
        "observed_case_noise_dominated_count": float(noise_count),
        "observed_case_equal_count": float(equal_count),
        "observed_case_data_consistency_rate": float(
            data_count / observed_denominator
        ),
        "observed_case_noise_dominated_rate": float(
            noise_count / observed_denominator
        ),
        "observed_case_equal_rate": float(equal_count / observed_denominator),
        "observed_bridge_threshold_mean": float(
            torch.mean(threshold_flat).detach().cpu().item()
        ),
        "observed_bridge_threshold_min": float(
            torch.min(threshold_flat).detach().cpu().item()
        ),
        "observed_bridge_threshold_p50": float(
            quantile_for_stats(threshold_flat, 0.5).detach().cpu().item()
        ),
        "observed_bridge_threshold_max": float(
            torch.max(threshold_flat).detach().cpu().item()
        ),
        "observed_bridge_transition_variance_mean": transition_mean,
        "observed_bridge_transition_variance_min": transition_min,
        "observed_bridge_transition_variance_negative_rate": (
            transition_negative_rate
        ),
    }


def observed_reliability_three_case_bridge_update(
    v_t_x0,
    sigma_next,
    singulars,
    sig_inv_u_t_y,
    noise_std_over_s,
    observed_pull,
    eta_c,
    et_v=None,
    observed_mask=None,
    collect_stats=True,
):
    """Apply the DDS2M three-case bridge on physically observed modes.

    With ``observed_mask=None`` this is the all-observed denoising path.
    With a Boolean coordinate mask, unobserved coordinates retain the standard
    unconditional DDIM/DDPM transition and only observed coordinates are
    overwritten by the measurement-conditioned three-case update.
    """
    std_next_c = sigma_next * float(eta_c)
    sigma_tilde_next_c = torch.sqrt(
        (sigma_next**2 - std_next_c**2).clamp_min(0.0)
    )
    std_next_a = sigma_next * float(eta_c)
    sigma_tilde_next_a = torch.sqrt(
        (sigma_next**2 - std_next_a**2).clamp_min(0.0)
    )
    if et_v is None:
        et_v = torch.zeros_like(v_t_x0)

    bridged = v_t_x0 + sigma_tilde_next_c * et_v
    bridged = bridged + std_next_c * torch.randn_like(v_t_x0)

    if not collect_stats:
        # Streaming exact linear bridges aggregate statistics once across all
        # bands. The same three cases are evaluated without per-chunk CPU sync.
        mask = torch.ones_like(noise_std_over_s, dtype=torch.bool)
        if observed_mask is not None:
            mask = observed_mask.reshape(-1)
        cond_data = (sigma_next > noise_std_over_s) & mask
        cond_noise = (sigma_next < noise_std_over_s) & mask
        noise_case = (
            v_t_x0 + sigma_tilde_next_a * observed_pull
            + std_next_a * torch.randn_like(v_t_x0)
        )
        data_std = (sigma_next.square() - noise_std_over_s.square()).clamp_min(0).sqrt()
        data_case = sig_inv_u_t_y + data_std * torch.randn_like(sig_inv_u_t_y)
        return torch.where(cond_data, data_case, torch.where(cond_noise, noise_case, bridged)), {}

    # Preserve the all-observed execution path for denoising.
    if observed_mask is None:
        observed_count = singulars.shape[0]
        observed_noise_std = noise_std_over_s[:observed_count]
        cond_data = sigma_next > observed_noise_std
        cond_noise = sigma_next < observed_noise_std
        cond_equal = torch.logical_not(torch.logical_or(cond_data, cond_noise))
        data_count = float(torch.sum(cond_data).detach().cpu().item())
        noise_count = float(torch.sum(cond_noise).detach().cpu().item())
        equal_count = float(torch.sum(cond_equal).detach().cpu().item())
        bridged_observed = bridged[:, :observed_count]

        if int(torch.sum(cond_noise).detach().cpu().item()) > 0:
            noise_values = torch.randn_like(bridged_observed)[:, cond_noise]
            bridged_observed[:, cond_noise] = (
                v_t_x0[:, :observed_count][:, cond_noise]
                + sigma_tilde_next_a * observed_pull[:, cond_noise]
                + std_next_a * noise_values
            )

        observed_transition_variance = torch.square(sigma_next) - torch.square(
            observed_noise_std[cond_data]
        )
        if int(torch.sum(cond_data).detach().cpu().item()) > 0:
            observed_transition_std = torch.sqrt(
                observed_transition_variance.clamp_min(0.0)
            )
            observed_noise = torch.randn_like(
                sig_inv_u_t_y[:, :observed_count]
            )[:, cond_data]
            bridged_observed[:, cond_data] = sig_inv_u_t_y[:, cond_data] + (
                observed_transition_std.view(1, -1) * observed_noise
            )
        bridged[:, :observed_count] = bridged_observed

        stats = _bridge_stats(
            mode="reliability_three_case",
            observed_noise_std=observed_noise_std,
            observed_transition_variance=observed_transition_variance,
            data_count=data_count,
            noise_count=noise_count,
            equal_count=equal_count,
            observed_count=int(observed_count),
            unobserved_count=0,
        )
        return bridged, stats

    coordinate_count = int(v_t_x0.shape[-1])
    mask = torch.as_tensor(
        observed_mask,
        device=v_t_x0.device,
        dtype=torch.bool,
    ).reshape(-1)
    if int(mask.numel()) != coordinate_count:
        raise ValueError(
            "observed_mask must contain one Boolean value per bridge coordinate"
        )
    if int(singulars.numel()) != coordinate_count:
        raise ValueError(
            "singulars must contain one value per bridge coordinate when an "
            "observed mask is supplied"
        )
    if int(noise_std_over_s.numel()) != coordinate_count:
        raise ValueError(
            "noise_std_over_s must contain one value per bridge coordinate"
        )
    observed_count = int(torch.count_nonzero(mask).detach().cpu().item())
    if observed_count <= 0:
        raise ValueError("The bridge requires at least one observed coordinate")
    unobserved_count = coordinate_count - observed_count

    observed_noise_std = noise_std_over_s[mask]
    cond_data = sigma_next > observed_noise_std
    cond_noise = sigma_next < observed_noise_std
    cond_equal = torch.logical_not(torch.logical_or(cond_data, cond_noise))
    data_count = float(torch.sum(cond_data).detach().cpu().item())
    noise_count = float(torch.sum(cond_noise).detach().cpu().item())
    equal_count = float(torch.sum(cond_equal).detach().cpu().item())

    observed_x0 = v_t_x0[:, mask]
    observed_measurement = sig_inv_u_t_y[:, mask]
    observed_pull_values = observed_pull[:, mask]
    bridged_observed = bridged[:, mask].clone()

    if int(torch.sum(cond_noise).detach().cpu().item()) > 0:
        noise_values = torch.randn_like(bridged_observed)[:, cond_noise]
        bridged_observed[:, cond_noise] = (
            observed_x0[:, cond_noise]
            + sigma_tilde_next_a * observed_pull_values[:, cond_noise]
            + std_next_a * noise_values
        )

    observed_transition_variance = torch.square(sigma_next) - torch.square(
        observed_noise_std[cond_data]
    )
    if int(torch.sum(cond_data).detach().cpu().item()) > 0:
        observed_transition_std = torch.sqrt(
            observed_transition_variance.clamp_min(0.0)
        )
        observed_noise = torch.randn_like(observed_measurement)[:, cond_data]
        bridged_observed[:, cond_data] = observed_measurement[:, cond_data] + (
            observed_transition_std.view(1, -1) * observed_noise
        )
    bridged[:, mask] = bridged_observed

    stats = _bridge_stats(
        mode="reliability_three_case_with_nullspace",
        observed_noise_std=observed_noise_std,
        observed_transition_variance=observed_transition_variance,
        data_count=data_count,
        noise_count=noise_count,
        equal_count=equal_count,
        observed_count=observed_count,
        unobserved_count=unobserved_count,
    )
    return bridged, stats
