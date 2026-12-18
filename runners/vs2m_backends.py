import torch


class TemporalTuckerBackend:
    """Paper TTPM: a DCT core path centered at the terminal reverse stage."""

    name = "temporal_tucker"
    mode = "tucker"

    def __init__(self, requested_time_rank):
        self.time_rank = int(requested_time_rank)
        if self.time_rank < 1:
            raise ValueError("Temporal Tucker rank must be positive.")

    def initialize_time_factors(self, owner):
        length = int(owner.trajectory_length)
        if length < 3 or self.time_rank > length:
            raise ValueError("Paper TTPM requires K >= 3 and 1 <= time rank <= K.")
        # Generate the fixed dictionary and its curvature in float64. Direct
        # second differences of a float32 path lose accuracy at long schedules.
        positions = torch.arange(length, device=owner.device, dtype=torch.float64)
        frequencies = torch.arange(self.time_rank, device=owner.device, dtype=torch.float64)
        angles = (positions[:, None] + 0.5) * frequencies[None, :] * torch.pi / length
        basis = 2.0**0.5 * torch.cos(angles)
        basis[:, 0] = 1.0
        dtype = owner.tucker_terminal_core.dtype
        owner.time_factor = basis.to(dtype=dtype)
        owner.centered_time_factor = (basis[:, 1:] - basis[-1:, 1:]).to(dtype=dtype)
        # D2 T[:, l] = -4 sin(l*pi/(2*K))^2 T[1:-1, l]. Keep the
        # full interior Gram, including cross-mode terms and paper normalization.
        eigenvalues = -4.0 * torch.sin(frequencies[1:] * torch.pi / (2 * length)).square()
        curvature = (length - 1)**2 * basis[1:-1, 1:] * eigenvalues
        owner.temporal_curvature_gram = (
            curvature.T @ curvature / (length - 2)
        ).to(dtype=dtype)

    def effective_core(self, owner):
        index = int(owner.trajectory_iteration) - 1
        if not 0 <= index < int(owner.time_factor.shape[0]):
            raise ValueError("Reverse-stage index lies outside the initialized trajectory.")
        owner.active_time_index = index
        return owner.tucker_terminal_core + torch.einsum(
            "l,lrs->rs", owner.centered_time_factor[index], owner.tucker_temporal_modes
        )

    def trajectory_curvature_error(self, owner):
        if self.time_rank == 1:
            return owner.tucker_terminal_core.sum() * 0.0
        coefficients = owner.tucker_temporal_modes.flatten(start_dim=1)
        return torch.sum(
            coefficients * (owner.temporal_curvature_gram @ coefficients)
        ) / owner.tucker_terminal_core.numel()


class NativeVS2MBackend:
    """Original DDS2M skip-network by spectral-FCN matrix factorization."""

    name = "native_vs2m"
    mode = "matrix"
    time_rank = 1

    def reconstruct(self, owner):
        mask_inputs = owner.mask_net_inputs.unsqueeze(0).expand(
            owner.rank,
            *owner.mask_net_inputs.shape,
        )
        mask_outputs = owner._run_rank_ensemble(
            owner.mask_net,
            owner.mask_params,
            owner.mask_buffers,
            mask_inputs,
        )
        owner.mask_out = mask_outputs.squeeze(1)
        zero = torch.sum(owner.mask_out) * 0.0
        owner.loss_spectral = zero
        owner.loss_trajectory_curvature = zero
        return owner.image_out.mm(owner.mask_out)


def build_vs2m_backend(name, requested_time_rank):
    """Create the reconstruction backend. Default release path is temporal Tucker."""
    if name == "temporal_tucker":
        return TemporalTuckerBackend(requested_time_rank)
    if name == "native_vs2m":
        return NativeVS2MBackend()
    raise ValueError(f"Unknown VS2M backend: {name}")
