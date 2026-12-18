"""Endpoint-free two-state variational observation model.

The release model contains the two-state inference path used by VITTA:

    y_i = x_i + epsilon_i + s_i,
    epsilon_i | tau_b ~ N(0, tau_b^-1),
    c_i ~ Bernoulli(pi_s),
    s_i = 0                                      when c_i = 0,
    omega_i ~ Gamma(nu_s / 2, nu_s / 2)          when c_i = 1,
    s_i | omega_i, c_i = 1 ~ N(0, v_b / omega_i).

The active slab is marginally Student-t. The exported observation is always
raw-centered at the original measurement. Its Gaussian projection matches
the complete mixture variance: Lambda_i = 1 / (tau_b^-1 + r_i v_b E[omega_i^-1]).
All fields are detached before the Tucker optimization and stochastic bridge
consume them.
"""

import math

import torch
import torch.nn.functional as F


COMPONENT_NORMAL = 0
COMPONENT_SPARSE = 1
COMPONENT_COUNT = 2


def stable_logsumexp(values, dim):
    max_values = torch.max(values, dim=dim, keepdim=True).values
    centered_values = values - max_values
    exponential_sum = torch.sum(
        torch.exp(centered_values),
        dim=dim,
        keepdim=True,
    ).clamp_min(1e-30)
    return max_values + torch.log(exponential_sum)


def inverse_gamma_mean(shape, rate, eps):
    return rate / (shape - 1.0).clamp_min(float(eps))


def gamma_entropy_shape_rate(shape, rate, eps):
    """Entropy of Gamma(shape, rate), supporting tensor-valued rate."""
    rate = rate.clamp_min(float(eps))
    return (
        shape
        - torch.log(rate)
        + torch.lgamma(shape)
        + (1.0 - shape) * torch.digamma(shape)
    )


def band_median_mad_scale(residual, eps):
    """Return robust per-band residual centers and Gaussian MAD scales."""
    flat = residual.reshape(-1, residual.shape[-1])
    channel_count = int(flat.shape[-1])
    center = torch.empty(
        (channel_count,),
        device=residual.device,
        dtype=torch.float32,
    )
    scale = torch.empty_like(center)
    chunk_channels = 16
    for start in range(0, channel_count, chunk_channels):
        end = min(start + chunk_channels, channel_count)
        chunk = flat[:, start:end].float()
        chunk_center = torch.quantile(chunk, 0.5, dim=0, keepdim=True)
        deviation = torch.abs(chunk - chunk_center)
        center[start:end] = chunk_center.reshape(-1)
        scale[start:end] = 1.4826 * torch.quantile(deviation, 0.5, dim=0)
    return center, scale.clamp_min(float(eps))


def band_mad_scale(residual, eps):
    """Return the Gaussian-consistent per-band MAD scale."""
    _, scale = band_median_mad_scale(residual, eps)
    return scale


def _valid_odd_window(requested_window, maximum_size):
    window = min(max(int(requested_window), 1), max(int(maximum_size), 1))
    if window % 2 == 0:
        window -= 1
    return max(window, 1)


def spatial_median_filter_per_band(image, spatial_window):
    """Apply the initialization median independently in every band."""
    height, width, channel_count = image.shape
    window = _valid_odd_window(spatial_window, min(height, width))
    if window <= 1:
        return image
    pad = window // 2
    output = torch.empty_like(image, dtype=torch.float32)
    chunk_channels = 4
    for start in range(0, channel_count, chunk_channels):
        end = min(start + chunk_channels, channel_count)
        chunk = image[:, :, start:end].permute(2, 0, 1).unsqueeze(0).float()
        padded = F.pad(chunk, (pad, pad, pad, pad), mode="reflect")
        patches = F.unfold(padded, kernel_size=(window, window))
        patches = patches.reshape(
            end - start,
            window * window,
            height * width,
        )
        median_values = torch.quantile(patches, 0.5, dim=1)
        output[:, :, start:end] = median_values.reshape(
            end - start,
            height,
            width,
        ).permute(1, 2, 0)
    return output


def spectral_median_filter_per_row(image, spectral_window):
    """Apply the initialization median along the spectral axis."""
    channel_count = int(image.shape[-1])
    window = _valid_odd_window(spectral_window, channel_count)
    if window <= 1:
        return image
    pad = window // 2
    flat = image.reshape(-1, channel_count).float()
    output_flat = torch.empty_like(flat, dtype=torch.float32)
    chunk_pixels = 8192
    for start in range(0, flat.shape[0], chunk_pixels):
        end = min(start + chunk_pixels, flat.shape[0])
        chunk = flat[start:end].unsqueeze(1)
        padded = F.pad(chunk, (pad, pad), mode="reflect")
        patches = padded.unfold(dimension=2, size=window, step=1)
        output_flat[start:end] = torch.quantile(
            patches.squeeze(1),
            0.5,
            dim=-1,
        )
    return output_flat.reshape(image.shape[0], image.shape[1], channel_count)


def robust_initial_latents(observation, args):
    """Construct the robust empirical-Bayes two-state initialization."""
    image = observation.detach().float()
    spatial_reference = spatial_median_filter_per_band(
        image,
        int(args.vem_init_spatial_window),
    )
    spectral_reference = spectral_median_filter_per_row(
        image,
        int(args.vem_init_spectral_window),
    )
    spectral_mix = min(max(float(args.vem_init_spectral_mix), 0.0), 1.0)
    reference = (
        (1.0 - spectral_mix) * spatial_reference
        + spectral_mix * spectral_reference
    )

    residual = image - reference
    scale = band_mad_scale(residual, args.vem_eps).reshape(1, 1, -1)
    standardized_residual = torch.abs(residual) / scale
    slope = max(float(args.vem_init_sparse_slope), float(args.vem_eps))
    sparse_probability = torch.sigmoid(
        slope
        * (
            standardized_residual
            - float(args.vem_init_sparse_threshold)
        )
    )
    responsibility = torch.stack(
        (1.0 - sparse_probability, sparse_probability),
        dim=-1,
    )
    responsibility = responsibility / responsibility.sum(
        dim=-1,
        keepdim=True,
    ).clamp_min(float(args.vem_eps))
    return {
        "responsibility": responsibility,
        "reference": reference,
        "scale": scale.reshape(-1),
    }


def initial_mixture_prior(args, device, dtype=torch.float32):
    clean_prior = float(args.vem_clean_prior)
    values = torch.tensor(
        [clean_prior, 1.0 - clean_prior],
        device=device,
        dtype=dtype,
    ).clamp_min(float(args.vem_eps))
    return values / values.sum().clamp_min(float(args.vem_eps))


def _student_t_shape(args, device, dtype):
    nu = max(float(args.vem_sparse_student_nu), float(args.vem_eps))
    return torch.as_tensor(0.5 * (nu + 1.0), device=device, dtype=dtype)


def _student_t_prior_shape_rate(args, device, dtype):
    nu = max(float(args.vem_sparse_student_nu), float(args.vem_eps))
    value = torch.as_tensor(0.5 * nu, device=device, dtype=dtype)
    return value, value


def _conditional_precision(state, args):
    return state["conditional_precision"].clamp_min(float(args.vem_eps))


def sparse_inverse_local_precision(state, args):
    """Return E_q[omega_i^-1] for the active Student-t scale mixture."""
    eps = float(args.vem_eps)
    shape = _student_t_shape(
        args,
        state["sparse_local_precision"].device,
        state["sparse_local_precision"].dtype,
    )
    expected_omega = state["sparse_local_precision"].clamp(
        min=eps,
        max=1.0 / eps,
    )
    inverse_moment = shape / (
        (shape - 1.0).clamp_min(eps) * expected_omega
    )
    return inverse_moment.clamp(min=eps, max=1.0 / eps)


def _relative_reliability_power(relative_reliability, args):
    """Apply the release keep gate without exposing retired alternatives."""
    eta = float(args.vem_reliability_power_eta)
    return relative_reliability.pow(eta)


def _refresh_precision_fields(state, args):
    """Invert the full residual-mixture variance before applying the keep gate."""
    eps = float(args.vem_eps)
    max_precision = 1.0 / eps
    band_precision = state["band_precision"].reshape(1, 1, -1).clamp(
        min=eps,
        max=max_precision,
    )
    sparse_probability = state["responsibility"][
        ..., COMPONENT_SPARSE
    ].clamp(
        min=0.0,
        max=1.0,
    )
    conditional_precision = band_precision.expand_as(sparse_probability)
    background_variance = torch.reciprocal(conditional_precision)
    sparse_scale_variance = state["sparse_variance"].reshape(
        1,
        1,
        -1,
    ).clamp_min(float(args.vem_min_variance))
    inverse_local_precision = sparse_inverse_local_precision(state, args)
    # Both residual states are centered at zero. Match their total variance,
    # using E[omega^-1], not 1 / E[omega] or the posterior sparse-mean variance.
    residual_mixture_variance = (
        background_variance
        + sparse_probability * sparse_scale_variance * inverse_local_precision
    )
    base_observation_precision = torch.reciprocal(
        residual_mixture_variance.clamp(min=eps, max=1.0 / eps)
    ).clamp(min=eps, max=max_precision)
    relative_reliability = (
        base_observation_precision / conditional_precision
    ).clamp(
        min=max(
            eps * eps,
            torch.finfo(sparse_probability.dtype).tiny,
        ),
        max=1.0,
    )
    keep_gate = _relative_reliability_power(
        relative_reliability,
        args,
    )
    observation_precision = (
        base_observation_precision * keep_gate
    ).clamp(min=eps, max=max_precision)

    state["band_precision"] = band_precision.reshape(-1)
    state["conditional_precision"] = conditional_precision
    state["sparse_inverse_local_precision"] = inverse_local_precision
    state["base_observation_precision"] = base_observation_precision
    state["residual_keep_gate_mean"] = keep_gate.mean()
    state["residual_keep_gate_min"] = keep_gate.min()
    state["residual_keep_gate_max"] = keep_gate.max()
    state["observation_precision"] = observation_precision
    return state


def sparse_active_posterior(prior, observation, state, args):
    """Coordinate-optimal q(s_i | c_i=1) for fixed q(omega_i)."""
    eps = float(args.vem_eps)
    conditional_precision = _conditional_precision(state, args)
    slab_variance = state["sparse_variance"].reshape(1, 1, -1).clamp_min(
        float(args.vem_min_variance)
    )
    local_precision = state["sparse_local_precision"].clamp(
        min=eps,
        max=1.0 / eps,
    )
    active_precision = conditional_precision + local_precision / slab_variance
    active_var = torch.reciprocal(active_precision.clamp_min(eps))
    active_mean = (
        active_var * conditional_precision * (observation - prior)
    )
    return active_mean, active_var.clamp_min(eps)


def update_sparse_local_precision(active_mean, active_var, state, args):
    """Coordinate-optimal E_q[omega_i] for the Student-t scale mixture."""
    eps = float(args.vem_eps)
    slab_variance = state["sparse_variance"].reshape(1, 1, -1).clamp_min(
        float(args.vem_min_variance)
    )
    shape = _student_t_shape(args, active_mean.device, active_mean.dtype)
    nu = max(float(args.vem_sparse_student_nu), eps)
    second_moment = active_var + torch.square(active_mean)
    rate = 0.5 * (nu + second_moment / slab_variance)
    return (shape / rate.clamp_min(eps)).clamp(min=eps, max=1.0 / eps)


def dense_observation_expected_log_likelihood(
    residual_second_moment,
    state,
    args,
):
    """Expected log likelihood under the bandwise Gaussian background."""
    eps = float(args.vem_eps)
    band_precision = state["band_precision"].reshape(1, 1, -1).clamp_min(eps)
    return 0.5 * (
        torch.log(band_precision) - math.log(2.0 * math.pi)
    ) - 0.5 * (band_precision * residual_second_moment)


def sparse_component_elbo(
    prior,
    observation,
    state,
    active_mean,
    active_var,
    args,
):
    """Per-voxel variational evidence of the active Student-t hierarchy."""
    eps = float(args.vem_eps)
    slab_variance = state["sparse_variance"].reshape(1, 1, -1).clamp_min(
        float(args.vem_min_variance)
    )
    local_precision = state["sparse_local_precision"].clamp(
        min=eps,
        max=1.0 / eps,
    )

    shape_q = _student_t_shape(args, observation.device, observation.dtype)
    rate_q = shape_q / local_precision
    expected_log_omega = (
        torch.digamma(shape_q) - torch.log(rate_q.clamp_min(eps))
    )
    second_moment = active_var + torch.square(active_mean)
    residual = observation - prior

    expected_log_likelihood = dense_observation_expected_log_likelihood(
        torch.square(residual - active_mean) + active_var,
        state,
        args,
    )
    expected_log_s_prior = -0.5 * torch.log(
        2.0 * math.pi * slab_variance
    )
    expected_log_s_prior = expected_log_s_prior + 0.5 * expected_log_omega
    expected_log_s_prior = (
        expected_log_s_prior
        - 0.5 * local_precision * second_moment / slab_variance
    )

    shape_prior, rate_prior = _student_t_prior_shape_rate(
        args,
        observation.device,
        observation.dtype,
    )
    expected_log_omega_prior = (
        shape_prior * torch.log(rate_prior)
        - torch.lgamma(shape_prior)
        + (shape_prior - 1.0) * expected_log_omega
        - rate_prior * local_precision
    )
    entropy_s = 0.5 * torch.log(
        2.0 * math.pi * math.e * active_var.clamp_min(eps)
    )
    entropy_omega = gamma_entropy_shape_rate(shape_q, rate_q, eps)
    return (
        expected_log_likelihood
        + expected_log_s_prior
        + expected_log_omega_prior
        + entropy_s
        + entropy_omega
    )


def update_responsibility(
    prior,
    observation,
    state,
    active_mean,
    active_var,
    args,
):
    """Update the dense/sparse categorical responsibility."""
    eps = float(args.vem_eps)
    normal_log = dense_observation_expected_log_likelihood(
        torch.square(observation - prior),
        state,
        args,
    )
    sparse_log = sparse_component_elbo(
        prior,
        observation,
        state,
        active_mean,
        active_var,
        args,
    )
    log_likelihood = torch.stack((normal_log, sparse_log), dim=-1)
    log_prior = torch.log(
        state["mixture_prior"].clamp_min(eps).reshape(
            1,
            1,
            1,
            COMPONENT_COUNT,
        )
    )
    logits = log_likelihood + log_prior
    return torch.exp(logits - stable_logsumexp(logits, dim=-1))


def update_sparse_moment_fields(state, active_mean, active_var):
    sparse_probability = state["responsibility"][..., COMPONENT_SPARSE]
    active_second_moment = active_var + torch.square(active_mean)
    sparse_marginal_mean = sparse_probability * active_mean
    sparse_marginal_second_moment = (
        sparse_probability * active_second_moment
    )
    sparse_marginal_var = (
        sparse_marginal_second_moment - torch.square(sparse_marginal_mean)
    ).clamp_min(0.0)

    state["sparse_active_mean"] = active_mean.detach()
    state["sparse_active_var"] = active_var.detach()
    state["sparse_marginal_mean"] = sparse_marginal_mean.detach()
    state["sparse_marginal_var"] = sparse_marginal_var.detach()
    return state


def update_mixture_prior(state, args):
    """Return the posterior mean of the two-state mixture probability."""
    eps = float(args.vem_eps)
    base_prior = initial_mixture_prior(
        args,
        state["mixture_prior"].device,
        state["mixture_prior"].dtype,
    )
    strength = max(float(args.vem_mixture_prior_strength), 0.0)
    counts = torch.sum(state["responsibility"], dim=(0, 1, 2))
    posterior = strength * base_prior + counts
    return posterior / posterior.sum().clamp_min(eps)


def expected_dense_residual_energy(
    prior,
    observation,
    state,
    sparse_active_mean,
    sparse_active_var,
):
    residual = observation - prior
    normal_probability = state["responsibility"][..., COMPONENT_NORMAL]
    sparse_probability = state["responsibility"][..., COMPONENT_SPARSE]
    return (
        normal_probability * torch.square(residual)
        + sparse_probability
        * (
            torch.square(residual - sparse_active_mean)
            + sparse_active_var
        )
    )


def update_band_precision(
    prior,
    observation,
    state,
    sparse_active_mean,
    sparse_active_var,
    args,
):
    """Update the bandwise dense Gaussian precision."""
    eps = float(args.vem_eps)
    expected_squared_error = expected_dense_residual_energy(
        prior,
        observation,
        state,
        sparse_active_mean,
        sparse_active_var,
    )
    error_per_band = torch.sum(expected_squared_error, dim=(0, 1))
    spatial_count = float(prior.shape[0] * prior.shape[1])
    clean_sigma = max(
        float(args.vem_clean_component_sigma),
        math.sqrt(float(args.vem_min_variance)),
    )
    prior_strength = max(float(args.vem_clean_variance_prior_strength), 0.0)
    posterior_shape = float(args.vem_sigma_a0) + 0.5 * (
        spatial_count + prior_strength
    )
    posterior_rate = float(args.vem_sigma_b0) + 0.5 * (
        error_per_band + prior_strength * clean_sigma * clean_sigma
    )
    return torch.as_tensor(
        posterior_shape,
        device=observation.device,
        dtype=observation.dtype,
    ).clamp_min(eps) / posterior_rate.clamp_min(eps)


def update_sparse_variance(state, sparse_active_mean, sparse_active_var, args):
    """Update the inverse-Gamma Student-t slab scale v_b."""
    eps = float(args.vem_eps)
    sparse_probability = state["responsibility"][..., COMPONENT_SPARSE]
    sparse_count = torch.sum(sparse_probability, dim=(0, 1))
    sparse_energy = torch.sum(
        sparse_probability
        * state["sparse_local_precision"]
        * (sparse_active_var + torch.square(sparse_active_mean)),
        dim=(0, 1),
    )
    posterior_shape = float(args.vem_sigma_a0) + 0.5 * sparse_count
    posterior_rate = float(args.vem_sigma_b0) + 0.5 * sparse_energy
    return inverse_gamma_mean(
        posterior_shape,
        posterior_rate,
        eps,
    ).clamp_min(float(args.vem_min_variance))


def posterior_information(state, args):
    """Return detached two-state precision and relative reliability."""
    eps = float(args.vem_eps)
    precision = state["observation_precision"].clamp_min(0.0)
    conditional_precision = state["conditional_precision"].clamp_min(eps)
    relative_reliability = (
        precision / conditional_precision
    ).clamp(min=0.0, max=1.0)
    state["relative_observation_reliability"] = relative_reliability.detach()
    return precision, relative_reliability


def initialize_latent_em_state(observation, args):
    """Initialize all state needed by the release two-state update."""
    channels = observation.shape[-1]
    sparse_sigma = max(
        float(args.vem_outlier_component_sigma),
        math.sqrt(float(args.vem_min_variance)),
    )
    base_prior = initial_mixture_prior(
        args,
        observation.device,
        observation.dtype,
    )
    initial_latents = robust_initial_latents(observation, args)
    responsibility = initial_latents["responsibility"]
    initial_counts = torch.sum(responsibility, dim=(0, 1, 2))
    prior_strength = max(float(args.vem_mixture_prior_strength), 0.0)
    posterior_counts = prior_strength * base_prior + initial_counts
    mixture_prior = posterior_counts / posterior_counts.sum().clamp_min(
        float(args.vem_eps)
    )

    initial_scale = initial_latents["scale"]
    initial_band_precision = torch.reciprocal(
        torch.square(
            initial_scale.clamp_min(
                math.sqrt(float(args.vem_min_variance))
            )
        )
    )
    state = {
        "responsibility": responsibility.detach(),
        "mixture_prior": mixture_prior.detach(),
        "sparse_variance": torch.full(
            (channels,),
            sparse_sigma * sparse_sigma,
            device=observation.device,
            dtype=torch.float32,
        ),
        "sparse_local_precision": torch.ones_like(
            observation,
            dtype=torch.float32,
        ),
        "band_precision": initial_band_precision.detach(),
        "conditional_precision": initial_band_precision.reshape(
            1,
            1,
            -1,
        ).expand_as(observation).detach(),
    }
    active_mean, active_var = sparse_active_posterior(
        initial_latents["reference"],
        observation,
        state,
        args,
    )
    state["sparse_local_precision"] = update_sparse_local_precision(
        active_mean,
        active_var,
        state,
        args,
    ).detach()
    active_mean, active_var = sparse_active_posterior(
        initial_latents["reference"],
        observation,
        state,
        args,
    )
    state = update_sparse_moment_fields(state, active_mean, active_var)
    return _refresh_precision_fields(state, args)


def refresh_sparse_posterior(prior, observation, state, args):
    local_steps = max(int(args.vem_sparse_local_steps), 1)
    sparse_active_mean = None
    sparse_active_var = None
    for _ in range(local_steps):
        sparse_active_mean, sparse_active_var = sparse_active_posterior(
            prior,
            observation,
            state,
            args,
        )
        state["sparse_local_precision"] = update_sparse_local_precision(
            sparse_active_mean,
            sparse_active_var,
            state,
            args,
        ).detach()

    sparse_active_mean, sparse_active_var = sparse_active_posterior(
        prior,
        observation,
        state,
        args,
    )
    state["responsibility"] = update_responsibility(
        prior,
        observation,
        state,
        sparse_active_mean,
        sparse_active_var,
        args,
    ).detach()
    state = update_sparse_moment_fields(
        state,
        sparse_active_mean,
        sparse_active_var,
    )
    return state, sparse_active_mean, sparse_active_var


def update_latent_em_state_once(prior, observation, state, args):
    state, sparse_active_mean, sparse_active_var = refresh_sparse_posterior(
        prior,
        observation,
        state,
        args,
    )
    state["mixture_prior"] = update_mixture_prior(state, args).detach()
    state["band_precision"] = update_band_precision(
        prior,
        observation,
        state,
        sparse_active_mean,
        sparse_active_var,
        args,
    ).detach()
    state["sparse_variance"] = update_sparse_variance(
        state,
        sparse_active_mean,
        sparse_active_var,
        args,
    ).detach()
    return _refresh_precision_fields(state, args)


def final_e_only_refresh(prior, observation, state, args):
    state, _, _ = refresh_sparse_posterior(prior, observation, state, args)
    return _refresh_precision_fields(state, args)


def latent_em_free_energy_terms(state, prior, observation, args):
    """Return the local variational diagnostics for the two-state model."""
    eps = float(args.vem_eps)
    responsibility = state["responsibility"].clamp_min(eps)
    active_mean, active_var = sparse_active_posterior(
        prior,
        observation,
        state,
        args,
    )
    normal_log = dense_observation_expected_log_likelihood(
        torch.square(observation - prior),
        state,
        args,
    )
    sparse_log = sparse_component_elbo(
        prior,
        observation,
        state,
        active_mean,
        active_var,
        args,
    )
    component_score = torch.stack((normal_log, sparse_log), dim=-1)
    negative_component_score = -torch.mean(
        torch.sum(responsibility * component_score, dim=-1)
    )
    mixture_prior = state["mixture_prior"].clamp_min(eps).reshape(
        1,
        1,
        1,
        COMPONENT_COUNT,
    )
    kl_mixture = torch.mean(
        torch.sum(
            responsibility
            * (torch.log(responsibility) - torch.log(mixture_prior)),
            dim=-1,
        )
    )
    component_entropy = -torch.mean(
        torch.sum(responsibility * torch.log(responsibility), dim=-1)
    )
    free_energy = negative_component_score + kl_mixture
    return (
        free_energy,
        negative_component_score,
        component_entropy,
        kl_mixture,
        sparse_log,
    )


@torch.no_grad()
def lambda_projection_stats(state, args, max_points=262144):
    """Compare uncapped old/new Lambda on the same posterior, for diagnostics.

    Sample spatial locations deterministically while retaining every band.
    The reported ratio precedes numerical precision bounds, the keep gate,
    the prefit residual envelope, and the bridge scale/quantile cap.
    """
    probability = state["responsibility"][..., COMPONENT_SPARSE]
    channels = int(probability.shape[-1])
    pixel_count = int(probability.numel()) // channels
    pixel_limit = max(int(max_points) // channels, 1)
    stride = max(int(math.ceil(pixel_count / pixel_limit)), 1)
    sampled_probability = probability.reshape(-1, channels)[
        ::stride
    ][:pixel_limit].to(dtype=torch.float64).clamp(0.0, 1.0)
    sampled_inverse = state["sparse_inverse_local_precision"].reshape(
        -1, channels
    )[::stride][:pixel_limit].to(dtype=torch.float64)
    band_precision = state["band_precision"].to(dtype=torch.float64)
    sparse_variance = state["sparse_variance"].to(
        dtype=torch.float64
    ).clamp_min(float(args.vem_min_variance))
    variance_ratio = 1.0 + band_precision * sparse_variance * sampled_inverse
    old_over_new = (
        1.0
        + sampled_probability * (1.0 - sampled_probability)
        * torch.square(variance_ratio - 1.0) / variance_ratio
    )
    quantiles = torch.quantile(
        old_over_new.reshape(-1),
        torch.tensor([0.5, 0.9, 0.99], device=old_over_new.device, dtype=torch.float64),
    ).cpu().tolist()
    return {
        "vem_lambda_projection_variance_matching": 1.0,
        "vem_lambda_ratio_sample_count": float(old_over_new.numel()),
        "vem_lambda_ratio_spatial_stride": float(stride),
        "vem_lambda_old_over_new_sample_mean": float(old_over_new.mean().cpu().item()),
        "vem_lambda_old_over_new_sample_min": float(old_over_new.min().cpu().item()),
        "vem_lambda_old_over_new_sample_max": float(old_over_new.max().cpu().item()),
        "vem_lambda_old_over_new_sample_p50": float(quantiles[0]),
        "vem_lambda_old_over_new_sample_p90": float(quantiles[1]),
        "vem_lambda_old_over_new_sample_p99": float(quantiles[2]),
    }


def latent_em_stats(state, prior, observation, args):
    """Return diagnostics used by progress logs and saved metrics."""
    responsibility = state["responsibility"]
    precision = state["observation_precision"].clamp_min(1e-12)
    conditional_precision = state["conditional_precision"].clamp_min(1e-12)
    free_energy, expected_nll, entropy, kl_mixture, sparse_log = (
        latent_em_free_energy_terms(state, prior, observation, args)
    )
    stats = {
        "vem_free_energy": float(free_energy.detach().cpu().item()),
        "vem_expected_nll": float(expected_nll.detach().cpu().item()),
        "vem_component_entropy": float(entropy.detach().cpu().item()),
        "vem_kl_mixture": float(kl_mixture.detach().cpu().item()),
        "vem_sparse_component_elbo_mean": float(
            sparse_log.mean().detach().cpu().item()
        ),
        "vem_precision_mean": float(precision.mean().detach().cpu().item()),
        "vem_precision_min": float(precision.min().detach().cpu().item()),
        "vem_precision_max": float(precision.max().detach().cpu().item()),
        "vem_band_precision_mean": float(
            state["band_precision"].mean().detach().cpu().item()
        ),
        "vem_conditional_precision_mean": float(
            conditional_precision.mean().detach().cpu().item()
        ),
        "vem_residual_keep_gate_mean": float(
            state["residual_keep_gate_mean"].detach().cpu().item()
        ),
        "vem_residual_keep_gate_min": float(
            state["residual_keep_gate_min"].detach().cpu().item()
        ),
        "vem_residual_keep_gate_max": float(
            state["residual_keep_gate_max"].detach().cpu().item()
        ),
        "vem_sparse_probability_mean": float(
            responsibility[..., COMPONENT_SPARSE].mean().detach().cpu().item()
        ),
        "vem_normal_probability_mean": float(
            responsibility[..., COMPONENT_NORMAL].mean().detach().cpu().item()
        ),
        "vem_mixture_sparse_prior": float(
            state["mixture_prior"][COMPONENT_SPARSE].detach().cpu().item()
        ),
        "vem_mixture_normal_prior": float(
            state["mixture_prior"][COMPONENT_NORMAL].detach().cpu().item()
        ),
        "vem_sparse_l1": float(
            torch.mean(torch.abs(state["sparse_marginal_mean"]))
            .detach()
            .cpu()
            .item()
        ),
        "vem_sparse_var_mean": float(
            state["sparse_marginal_var"].mean().detach().cpu().item()
        ),
        "vem_sparse_local_precision_mean": float(
            state["sparse_local_precision"].mean().detach().cpu().item()
        ),
        "vem_base_observation_precision_mean": float(
            state["base_observation_precision"]
            .mean()
            .detach()
            .cpu()
            .item()
        ),
        "vem_two_state_reliability_mean": float(
            state["relative_observation_reliability"]
            .mean()
            .detach()
            .cpu()
            .item()
        ),
        "vem_two_state_reliability_min": float(
            state["relative_observation_reliability"]
            .min()
            .detach()
            .cpu()
            .item()
        ),
        "vem_two_state_reliability_max": float(
            state["relative_observation_reliability"]
            .max()
            .detach()
            .cpu()
            .item()
        ),
    }
    stats.update(lambda_projection_stats(state, args))
    nu_sparse = float(args.vem_sparse_student_nu)
    if nu_sparse > 2.0:
        marginal_variance = state["sparse_variance"] * (
            nu_sparse / (nu_sparse - 2.0)
        )
        stats["vem_sparse_student_marginal_variance_mean"] = float(
            marginal_variance.mean().detach().cpu().item()
        )
    return stats


def _replace_precision_stats(stats, precision):
    precision_mean = float(precision.mean().detach().cpu().item())
    precision_min = float(precision.min().detach().cpu().item())
    precision_max = float(precision.max().detach().cpu().item())
    stats["vem_precision_mean"] = precision_mean
    stats["vem_precision_min"] = precision_min
    stats["vem_precision_max"] = precision_max




def _latent_em_step_core(
    prior,
    observation,
    state,
    args,
):
    """Perform one detached outer update of the release noise posterior."""
    prior_hwc = prior.detach().to(dtype=torch.float32)
    observation_hwc = observation.detach().to(
        device=prior.device,
        dtype=torch.float32,
    )
    incompatible_state = (
        state is None
        or "responsibility" not in state
        or int(state["responsibility"].shape[-1]) != COMPONENT_COUNT
        or tuple(state["responsibility"].shape[:-1])
        != tuple(observation_hwc.shape)
    )
    current_state = (
        initialize_latent_em_state(observation_hwc, args)
        if incompatible_state
        else state
    )
    if not incompatible_state:
        for _ in range(int(args.vem_inner_steps)):
            current_state = update_latent_em_state_once(
                prior_hwc,
                observation_hwc,
                current_state,
                args,
            )
        current_state = final_e_only_refresh(
            prior_hwc,
            observation_hwc,
            current_state,
            args,
        )

    precision, reliability = posterior_information(current_state, args)
    detached_state = {}
    for name, value in current_state.items():
        if torch.is_tensor(value):
            detached_state[name] = value.detach()
        else:
            detached_state[name] = value
    stats = latent_em_stats(
        detached_state,
        prior_hwc,
        observation_hwc,
        args,
    )
    sparse_probability = detached_state["responsibility"][
        ..., COMPONENT_SPARSE
    ].detach()
    return {
        "state": detached_state,
        "precision": precision.detach(),
        "reliability": reliability.detach(),
        "sparse_probability": sparse_probability,
        "stats": stats,
    }



def _coerce_band_observation_mask(observation_mask, full_shape, device):
    """Return one Boolean observed/missing value per HWC spectral band."""
    if len(tuple(full_shape)) != 3:
        raise ValueError("Band-missing VEM expects an HWC reference shape")
    height, width, channel_count = (int(value) for value in full_shape)
    raw = torch.as_tensor(observation_mask, device=device)
    if raw.dtype != torch.bool:
        numeric = raw.to(dtype=torch.float32)
        if not bool(torch.isfinite(numeric).all().detach().cpu().item()):
            raise ValueError("Observation mask contains NaN or infinite values")
        binary = torch.logical_or(numeric == 0.0, numeric == 1.0)
        if not bool(binary.all().detach().cpu().item()):
            raise ValueError("Observation mask must contain only binary 0/1 values")
        raw = numeric.to(dtype=torch.bool)

    squeezed = raw.squeeze()
    if squeezed.ndim == 1 and int(squeezed.numel()) == channel_count:
        band_mask = squeezed.reshape(-1)
    elif raw.ndim == 2 and 1 in raw.shape and int(raw.numel()) == channel_count:
        band_mask = raw.reshape(-1)
    elif raw.ndim == 3 and tuple(raw.shape) in {
        (height, width, channel_count),
        (1, 1, channel_count),
    }:
        flattened = raw.reshape(-1, channel_count)
        first = flattened[:1]
        if not bool(torch.all(flattened == first).detach().cpu().item()):
            raise ValueError(
                "Band-missing observation masks must be spatially constant per band"
            )
        band_mask = first.reshape(-1)
    elif raw.ndim == 3 and tuple(raw.shape) in {
        (channel_count, height, width),
        (channel_count, 1, 1),
    }:
        flattened = raw.reshape(channel_count, -1)
        first = flattened[:, :1]
        if not bool(torch.all(flattened == first).detach().cpu().item()):
            raise ValueError(
                "Band-missing observation masks must be spatially constant per band"
            )
        band_mask = first.reshape(-1)
    else:
        raise ValueError(
            "Observation mask must be C, Cx1, 1xC, HWC, or CHW and match "
            f"the full HWC shape {(height, width, channel_count)}"
        )

    if int(torch.count_nonzero(band_mask).detach().cpu().item()) <= 0:
        raise ValueError("At least one spectral band must be observed")
    return band_mask.to(device=device, dtype=torch.bool)


def _expand_active_bands(active, observed_band_mask, full_shape, fill_value):
    full = torch.full(
        tuple(int(value) for value in full_shape),
        float(fill_value),
        device=active.device,
        dtype=active.dtype,
    )
    full[..., observed_band_mask] = active
    return full


def _bandmiss_state_matches(state, channel_count, observed_indices):
    if state is None:
        return False
    if int(state.get("_bandmiss_full_channel_count", -1)) != int(channel_count):
        return False
    stored_indices = tuple(state.get("_bandmiss_observed_band_indices", ()))
    return stored_indices == tuple(int(value) for value in observed_indices)


def _annotate_bandmiss_result(result, observed_band_mask, full_shape):
    observed_indices = tuple(
        int(value)
        for value in torch.nonzero(observed_band_mask, as_tuple=False)
        .reshape(-1)
        .detach()
        .cpu()
        .tolist()
    )
    state = result["state"]
    state["_bandmiss_full_channel_count"] = int(full_shape[-1])
    state["_bandmiss_observed_band_indices"] = observed_indices

    precision_observed = result["precision"].detach()
    reliability_observed = result["reliability"].detach()
    sparse_probability_observed = result["sparse_probability"].detach()
    result["precision_observed"] = precision_observed
    result["reliability_observed"] = reliability_observed
    result["sparse_probability_observed"] = sparse_probability_observed
    result["precision"] = _expand_active_bands(
        precision_observed,
        observed_band_mask,
        full_shape,
        0.0,
    ).detach()
    result["reliability"] = _expand_active_bands(
        reliability_observed,
        observed_band_mask,
        full_shape,
        0.0,
    ).detach()
    # A missing measurement is maximally non-clean for hard-threshold bridge
    # gating, while its actual precision/reliability remains exactly zero.
    result["sparse_probability"] = _expand_active_bands(
        sparse_probability_observed,
        observed_band_mask,
        full_shape,
        1.0,
    ).detach()

    observed_count = int(torch.count_nonzero(observed_band_mask).item())
    missing_count = int(full_shape[-1]) - observed_count
    stats = result["stats"]
    stats["vem_observed_band_count"] = float(observed_count)
    stats["vem_missing_band_count"] = float(missing_count)
    stats["vem_observed_band_fraction"] = float(
        observed_count / max(float(full_shape[-1]), 1.0)
    )
    stats["vem_full_precision_mean"] = float(
        result["precision"].mean().detach().cpu().item()
    )
    stats["vem_full_reliability_mean"] = float(
        result["reliability"].mean().detach().cpu().item()
    )
    return result


def latent_em_step(
    prior,
    observation,
    state,
    args,
    observation_mask=None,
):
    """Update the two-state posterior on physically observed bands only.

    Missing full bands are excluded from every VEM statistic and parameter
    update.  The returned full-cube precision and reliability are exactly zero
    on missing bands so VS2M treats them as unconstrained spectral entries.
    """
    prior_hwc = prior.detach().to(dtype=torch.float32)
    observation_hwc = observation.detach().to(
        device=prior_hwc.device,
        dtype=torch.float32,
    )
    if tuple(prior_hwc.shape) != tuple(observation_hwc.shape):
        raise ValueError("The VEM prior and observation must share HWC shape")
    if observation_mask is None:
        return _latent_em_step_core(
            prior_hwc,
            observation_hwc,
            state,
            args,
        )

    observed_band_mask = _coerce_band_observation_mask(
        observation_mask,
        prior_hwc.shape,
        prior_hwc.device,
    )
    if bool(torch.all(observed_band_mask).detach().cpu().item()):
        return _latent_em_step_core(
            prior_hwc,
            observation_hwc,
            state,
            args,
        )

    observed_indices = tuple(
        int(value)
        for value in torch.nonzero(observed_band_mask, as_tuple=False)
        .reshape(-1)
        .detach()
        .cpu()
        .tolist()
    )
    active_state = (
        state
        if _bandmiss_state_matches(
            state,
            int(prior_hwc.shape[-1]),
            observed_indices,
        )
        else None
    )
    active_result = _latent_em_step_core(
        prior_hwc[..., observed_band_mask],
        observation_hwc[..., observed_band_mask],
        active_state,
        args,
    )
    return _annotate_bandmiss_result(
        active_result,
        observed_band_mask,
        prior_hwc.shape,
    )
