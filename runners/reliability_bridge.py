import torch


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
    streaming=False,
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

    if streaming:
        # The streaming PAN solver samples full chunks, including padded modes.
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
        return torch.where(cond_data, data_case, torch.where(cond_noise, noise_case, bridged))

    # Preserve the all-observed execution path for denoising.
    if observed_mask is None:
        observed_count = singulars.shape[0]
        observed_noise_std = noise_std_over_s[:observed_count]
        cond_data = sigma_next > observed_noise_std
        cond_noise = sigma_next < observed_noise_std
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

        return bridged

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

    observed_noise_std = noise_std_over_s[mask]
    cond_data = sigma_next > observed_noise_std
    cond_noise = sigma_next < observed_noise_std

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

    return bridged
