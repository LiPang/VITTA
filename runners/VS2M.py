import copy
import math

import torch
from torch import nn
import torch.nn.functional as F
from torch.func import (
    functional_call,
    replace_all_batch_norm_modules_,
    stack_module_state,
    vmap,
)

from models.noise import spatial_noise_input
from models.skip import skip
from runners.pansharpening import (
    gradient_components,
    normalized_precision_weights,
    robust_pan_loss_scales,
    vem_clean_observation,
)


class VS2M:
    """Spatial skip networks with a temporal Tucker spectral model."""

    def __init__(
        self,
        image_noisy,
        lr=0.001,
        device=None,
        vs2m_trajectory_length=0,
        vs2m_time_rank=3,
        vs2m_spatial_rank=16,
        vs2m_spectral_rank=6,
        vs2m_spectral_smooth=0.05,
        vs2m_bias_spectral_smooth_scale=1.0,
        vs2m_two_state_spectral=2.0,
        vs2m_two_state_spectral_power=2.0,
        vs2m_trajectory_curvature=0.01,
        vs2m_bias_init="constant",
        vs2m_bias_value=0.5,
        vs2m_ema_weight=0.98,
        vs2m_spectral_freeze_until=0.06,
        vs2m_spectral_slow_until=0.30,
        vs2m_spectral_slow_lr_mult=0.25,
        pansharpening=False,
        pan_response_init=None,
        pan_gain_init=1.0,
        pan_bias_init=0.0,
        pansharpen_lr_weight=1.0,
        pansharpen_pan_intensity_weight=0.25,
        pansharpen_pan_gradient_weight=1.0,
        pansharpen_pan_response_smooth=1e-3,
        pansharpen_pan_schedule_power=2.0,
        pansharpen_pan_response_lr_mult=0.25,
        pansharpen_pan_response_freeze_until=0.05,
        pansharpen_lr_precision_quantile=0.95,
        physical_loss_weight=1.0,
    ):
        if device is None:
            if torch.cuda.is_available():
                device = torch.device("cuda")
            else:
                device = torch.device("cpu")
        self.device = device
        self.rank = int(vs2m_spatial_rank)
        self.time_rank = int(vs2m_time_rank)
        if self.time_rank < 1:
            raise ValueError("Temporal Tucker rank must be positive.")
        self.spectral_rank = int(vs2m_spectral_rank)
        self.spectral_smooth_weight = float(vs2m_spectral_smooth)
        self.bias_spectral_smooth_scale = float(
            vs2m_bias_spectral_smooth_scale
        )
        self.two_state_spectral_weight = float(vs2m_two_state_spectral)
        self.two_state_spectral_weight_current = (
            self.two_state_spectral_weight
        )
        self.two_state_spectral_power = float(
            vs2m_two_state_spectral_power
        )
        self.trajectory_curvature_weight = float(
            vs2m_trajectory_curvature
        )
        self.bias_init = str(vs2m_bias_init)
        self.bias_value = float(vs2m_bias_value)
        self.exp_weight = float(vs2m_ema_weight)
        self.spectral_freeze_until = float(
            vs2m_spectral_freeze_until
        )
        self.spectral_slow_until = float(vs2m_spectral_slow_until)
        self.spectral_slow_lr_mult = float(
            vs2m_spectral_slow_lr_mult
        )
        self.spectral_grad_mult_current = 1.0
        self.pansharpening_enabled = bool(pansharpening)
        self.pansharpen_lr_weight = float(pansharpen_lr_weight)
        self.pansharpen_pan_intensity_weight = float(
            pansharpen_pan_intensity_weight
        )
        self.pansharpen_pan_gradient_weight = float(
            pansharpen_pan_gradient_weight
        )
        self.pansharpen_pan_response_smooth = float(
            pansharpen_pan_response_smooth
        )
        self.pansharpen_pan_schedule_power = float(
            pansharpen_pan_schedule_power
        )
        self.pansharpen_pan_response_lr_mult = float(
            pansharpen_pan_response_lr_mult
        )
        self.pansharpen_pan_response_freeze_until = float(
            pansharpen_pan_response_freeze_until
        )
        self.pansharpen_lr_precision_quantile = float(
            pansharpen_lr_precision_quantile
        )
        # Only pansharpening includes the LRMS/PAN likelihood.
        self.physical_loss_weight = (
            float(physical_loss_weight) if self.pansharpening_enabled else 0.0
        )
        self.pan_loss_scale_current = 0.0
        self.pan_response_grad_mult_current = 0.0
        self.pan_response_lr_current = 0.0
        self.pan_optimizer_group_index = None
        self.pan_response_init = pan_response_init
        self.pan_gain_init = float(pan_gain_init)
        self.pan_bias_init = float(pan_bias_init)
        self.pan_response_logits = None
        self.pan_gain_raw = None
        self.pan_bias = None
        self.pansharpen_downsampler = None
        self.pansharpen_lr_observation = None
        self.pansharpen_pan_observation = None
        self.pansharpen_lr_target = None
        self.pansharpen_lr_weight_map = None
        self.pansharpen_pan_intensity_scale = None
        self.pansharpen_pan_gradient_scale = None
        self.channel = int(image_noisy.shape[2])
        self.height = int(image_noisy.shape[0])
        self.width = int(image_noisy.shape[1])
        self.trajectory_length = int(vs2m_trajectory_length)
        initial_image = self._as_hwc_tensor(image_noisy)
        self.spectral_bias = nn.Parameter(self._initial_spectral_bias(initial_image))
        self.learning_rate = float(lr)
        self.input_depth = 1
        self.output_depth = 1
        self.trajectory_iteration = 1
        self.vem_precision_vector = None
        self.image_net = None
        self.image_params = None
        self.image_buffers = None
        self.tucker_terminal_core = None
        self.tucker_temporal_modes = None
        self.time_factor = None
        self.spectral_factor = None
        self.image_out = None
        self.image_net_inputs = None
        self._init_all()

    def _as_hwc_tensor(self, image):
        if torch.is_tensor(image):
            return image.detach().to(
                device=self.device,
                dtype=torch.float32,
            )
        return torch.as_tensor(
            image,
            device=self.device,
            dtype=torch.float32,
        )

    @staticmethod
    def _vectorize_hwc(image):
        return image.permute(1, 0, 2).reshape(-1, image.shape[2])

    def _image_from_vector(self, image_vector):
        return image_vector.reshape(
            self.width,
            self.height,
            self.channel,
        ).permute(1, 0, 2)

    def _initial_spectral_bias(self, image):
        if self.bias_init == "robust_band_median":
            flattened = image.detach().to("cpu").reshape(
                -1,
                image.shape[2],
            )
            return torch.median(flattened, dim=0).values.to(image.device)
        return torch.full(
            (self.channel,),
            self.bias_value,
            device=self.device,
        )

    def set_trajectory_context(self, iteration_index, total_iterations):
        self.configure_trajectory_length(total_iterations)
        self.trajectory_iteration = int(iteration_index)
        if not 1 <= self.trajectory_iteration <= self.trajectory_length:
            raise ValueError("Reverse-stage index lies outside the initialized trajectory.")
        self.active_time_index = self.trajectory_iteration - 1
        progress = self.active_time_index / float(self.trajectory_length - 1)
        self.two_state_spectral_weight_current = (
            self.two_state_spectral_weight
            * progress**self.two_state_spectral_power
        )
        if progress <= self.spectral_freeze_until:
            self.spectral_grad_mult_current = 0.0
        elif progress <= self.spectral_slow_until:
            self.spectral_grad_mult_current = (
                self.spectral_slow_lr_mult
            )
        else:
            self.spectral_grad_mult_current = 1.0
        if not self.pansharpening_enabled:
            self.pan_loss_scale_current = 0.0
            self.pan_response_grad_mult_current = 0.0
            self.pan_response_lr_current = 0.0
            return
        pan_progress = progress
        self.pan_loss_scale_current = (
            pan_progress**self.pansharpen_pan_schedule_power
        )
        response_frozen = bool(
            pan_progress <= self.pansharpen_pan_response_freeze_until
        )
        if response_frozen:
            self.pan_response_grad_mult_current = 0.0
            self.pan_response_lr_current = 0.0
        else:
            self.pan_response_grad_mult_current = 1.0
            self.pan_response_lr_current = (
                self.learning_rate
                * self.pansharpen_pan_response_lr_mult
            )
        if self.pan_optimizer_group_index is not None:
            self.optimizer.param_groups[
                self.pan_optimizer_group_index
            ]["lr"] = self.pan_response_lr_current

    def _set_vem_precision(self, precision):
        if precision is None:
            self.vem_precision_vector = None
            return
        self.vem_precision_vector = self._vectorize_hwc(
            self._as_hwc_tensor(precision).clamp_min(0.0)
        )

    def configure_pansharpening(
        self,
        downsampler,
        lr_observation_hwc,
        pan_observation_hw,
    ):
        """Attach observed LRMS/PAN data to the joint single trajectory."""
        if not self.pansharpening_enabled:
            raise RuntimeError(
                "VS2M was not initialized with pansharpening support enabled"
            )
        lr_observation = self._as_hwc_tensor(lr_observation_hwc)
        pan_observation = torch.as_tensor(
            pan_observation_hw,
            device=self.device,
            dtype=torch.float32,
        )
        if lr_observation.ndim != 3:
            raise ValueError("Pansharpening LRMS observation must use HWC layout")
        if int(lr_observation.shape[-1]) != int(self.channel):
            raise ValueError(
                "Pansharpening LRMS channels do not match the VS2M cube"
            )
        if tuple(int(v) for v in lr_observation.shape[:2]) != tuple(
            int(v) for v in downsampler.lr_shape
        ):
            raise ValueError(
                "Pansharpening LRMS shape does not match the known downsampler"
            )
        if pan_observation.ndim != 2:
            raise ValueError("Pansharpening PAN observation must use HW layout")
        if tuple(int(v) for v in pan_observation.shape) != tuple(
            int(v) for v in downsampler.hr_shape
        ):
            raise ValueError(
                "Pansharpening PAN shape does not match the HR restoration grid"
            )
        self.pansharpen_downsampler = downsampler
        self.pansharpen_lr_observation = lr_observation.detach()
        self.pansharpen_pan_observation = pan_observation.detach()
        self.pansharpen_lr_target = lr_observation.detach()
        self.pansharpen_lr_weight_map = torch.ones_like(lr_observation)
        (
            self.pansharpen_pan_intensity_scale,
            self.pansharpen_pan_gradient_scale,
        ) = robust_pan_loss_scales(self.pansharpen_pan_observation)

    def set_pansharpening_vem(self, vem_result):
        """Freeze the current LR two-state posterior for the VS2M update."""
        if not self.pansharpening_enabled:
            return
        if self.pansharpen_lr_observation is None:
            raise RuntimeError("configure_pansharpening must be called first")
        self.pansharpen_lr_target = vem_clean_observation(
            self.pansharpen_lr_observation,
            vem_result,
        )
        if vem_result is None:
            self.pansharpen_lr_weight_map = torch.ones_like(
                self.pansharpen_lr_observation
            )
            return
        self.pansharpen_lr_weight_map = normalized_precision_weights(
            vem_result.get("precision"),
            vem_result.get("reliability"),
            quantile=self.pansharpen_lr_precision_quantile,
        )
        if self.pansharpen_lr_weight_map is None:
            self.pansharpen_lr_weight_map = torch.ones_like(
                self.pansharpen_lr_observation
            )

    def _estimated_pan_parameters(self):
        if not self.pansharpening_enabled:
            return None, None, None
        response = torch.softmax(self.pan_response_logits, dim=0)
        gain = F.softplus(self.pan_gain_raw).clamp_min(1e-6)
        return response, gain, self.pan_bias

    def _pansharpening_losses(self, reconstruction_hwc):
        if (
            self.pansharpen_downsampler is None
            or self.pansharpen_lr_target is None
            or self.pansharpen_pan_observation is None
        ):
            raise RuntimeError(
                "Pansharpening observations must be configured before optimization"
            )

        predicted_lr = self.pansharpen_downsampler.forward_hwc(
            reconstruction_hwc
        )
        lr_residual = predicted_lr - self.pansharpen_lr_target
        lr_weights = self.pansharpen_lr_weight_map
        if lr_weights is None:
            lr_weights = torch.ones_like(lr_residual)
        lr_weights = lr_weights.to(
            device=lr_residual.device,
            dtype=lr_residual.dtype,
        ).clamp_min(0.0)
        loss_lr = torch.sum(lr_weights * torch.square(lr_residual)) / (
            lr_weights.sum().clamp_min(1.0)
        )

        response, gain, bias = self._estimated_pan_parameters()
        predicted_pan = gain * torch.sum(
            reconstruction_hwc * response.reshape(1, 1, -1),
            dim=-1,
        ) + bias
        pan_residual = predicted_pan - self.pansharpen_pan_observation
        charbonnier_eps = 1e-3
        normalized_pan_residual = (
            pan_residual / self.pansharpen_pan_intensity_scale
        )
        loss_pan_intensity = torch.mean(
            torch.sqrt(
                torch.square(normalized_pan_residual)
                + charbonnier_eps**2
            )
        )
        predicted_dx, predicted_dy = gradient_components(predicted_pan)
        observed_dx, observed_dy = gradient_components(
            self.pansharpen_pan_observation
        )
        loss_pan_gradient = 0.5 * (
            torch.mean(
                torch.sqrt(
                    torch.square(
                        (predicted_dx - observed_dx)
                        / self.pansharpen_pan_gradient_scale
                    )
                    + charbonnier_eps**2
                )
            )
            + torch.mean(
                torch.sqrt(
                    torch.square(
                        (predicted_dy - observed_dy)
                        / self.pansharpen_pan_gradient_scale
                    )
                    + charbonnier_eps**2
                )
            )
        )
        if int(response.numel()) >= 3:
            response_curvature = (
                response[2:] - 2.0 * response[1:-1] + response[:-2]
            )
            response_smoothness = torch.mean(torch.square(response_curvature))
        else:
            response_smoothness = torch.sum(response) * 0.0
        gain_reference = max(abs(self.pan_gain_init), 1e-6)
        calibration_regularizer = 1e-4 * (
            torch.square((gain - self.pan_gain_init) / gain_reference)
            + torch.square(
                (bias - self.pan_bias_init)
                / self.pansharpen_pan_intensity_scale
            )
        )
        loss_pan_response = response_smoothness + calibration_regularizer
        return (
            loss_lr,
            loss_pan_intensity,
            loss_pan_gradient,
            loss_pan_response,
        )

    @torch.no_grad()
    def get_pansharpening_artifacts(self):
        if not self.pansharpening_enabled:
            return {}
        response, gain, bias = self._estimated_pan_parameters()
        artifacts = {
            "estimated_pan_response": response.detach().cpu(),
            "estimated_pan_gain": float(gain.detach().cpu().item()),
            "estimated_pan_bias": float(bias.detach().cpu().item()),
        }
        return artifacts

    @staticmethod
    def _run_rank_ensemble(model, params, buffers, inputs):
        def run_one(single_params, single_buffers, single_input):
            output = functional_call(
                model,
                (single_params, single_buffers),
                (single_input.unsqueeze(0),),
            )
            return output.squeeze(0)

        return vmap(run_one, in_dims=(0, 0, 0))(
            params,
            buffers,
            inputs,
        )

    @staticmethod
    def _inverse_softplus(value):
        value = max(float(value), 1e-6)
        if value > 20.0:
            return value
        return math.log(math.expm1(value))

    def _init_pansharpening_parameters(self, parameters):
        if not self.pansharpening_enabled:
            return
        if self.pan_response_init is None:
            initial_response = torch.full(
                (self.channel,),
                1.0 / float(self.channel),
                device=self.device,
                dtype=torch.float32,
            )
        else:
            initial_response = torch.as_tensor(
                self.pan_response_init,
                device=self.device,
                dtype=torch.float32,
            ).reshape(-1)
            if int(initial_response.numel()) != int(self.channel):
                raise ValueError(
                    "The blind PAN response initialization must contain one "
                    f"value per spectral band ({self.channel})"
                )
            if not bool(torch.isfinite(initial_response).all().item()):
                raise ValueError("The blind PAN response contains non-finite values")
            initial_response = initial_response.clamp_min(0.0)
            if float(initial_response.sum().item()) <= 0.0:
                raise ValueError("The blind PAN response must have positive mass")
            initial_response = initial_response / initial_response.sum()
        self.pan_response_logits = nn.Parameter(
            torch.log(initial_response.clamp_min(1e-8))
        )
        self.pan_gain_raw = nn.Parameter(
            torch.tensor(
                self._inverse_softplus(self.pan_gain_init),
                device=self.device,
                dtype=torch.float32,
            )
        )
        self.pan_bias = nn.Parameter(
            torch.tensor(
                self.pan_bias_init,
                device=self.device,
                dtype=torch.float32,
            )
        )
        parameters.extend(
            [
                self.pan_response_logits,
                self.pan_gain_raw,
                self.pan_bias,
            ]
        )

    def _init_nets(self):
        parameters = []
        if min(self.height, self.width) <= 64:
            channels_down = [16, 32, 64, 128, 128]
            channels_up = [16, 32, 64, 128, 128]
            channels_skip = [0, 0, 4, 4, 4]
            filters_down = [7, 7, 5, 5, 3]
            filters_up = [7, 7, 5, 5, 3]
        else:
            channels_down = [16, 32, 64, 128, 128, 128]
            channels_up = [16, 32, 64, 128, 128, 128]
            channels_skip = [0, 0, 4, 4, 4, 4]
            filters_down = [7, 7, 5, 5, 3, 3]
            filters_up = [7, 7, 5, 5, 3, 3]
        image_models = []
        for _ in range(self.rank):
            model = skip(
                self.input_depth,
                self.output_depth,
                num_channels_down=channels_down,
                num_channels_up=channels_up,
                num_channels_skip=channels_skip,
                filter_size_down=filters_down,
                filter_size_up=filters_up,
            ).to(self.device)
            replace_all_batch_norm_modules_(model)
            image_models.append(model)
        self.image_net = copy.deepcopy(image_models[0]).to("meta")
        self.image_params, self.image_buffers = stack_module_state(
            image_models
        )
        parameters.extend(self.image_params.values())
        self.tucker_terminal_core = nn.Parameter(
            torch.empty(
                self.rank,
                self.spectral_rank,
                device=self.device,
            )
        )
        self.tucker_temporal_modes = nn.Parameter(
            torch.empty(
                self.time_rank - 1,
                self.rank,
                self.spectral_rank,
                device=self.device,
            )
        )
        self.spectral_factor = nn.Parameter(
            torch.empty(
                self.channel,
                self.spectral_rank,
                device=self.device,
            )
        )
        with torch.no_grad():
            nn.init.normal_(
                self.tucker_terminal_core,
                mean=0.0,
                std=0.02,
            )
            nn.init.zeros_(self.tucker_temporal_modes)
            self._initialize_time_factors()
            nn.init.normal_(
                self.spectral_factor,
                mean=0.0,
                std=0.02,
            )
        parameters.extend(
            [
                self.tucker_terminal_core,
                self.tucker_temporal_modes,
            ]
        )
        parameters.extend([self.spectral_factor, self.spectral_bias])
        self._init_pansharpening_parameters(parameters)
        self.parameters = list(parameters)

    def _init_inputs(self):
        self.image_net_inputs = spatial_noise_input(
            1,
            self.input_depth,
            self.height,
            self.width,
        ).to(self.device).squeeze(0).detach()

    def _init_all(self):
        self._init_nets()
        self._init_inputs()
        optimizer_groups = self._optimizer_parameter_groups()
        self.optimizer = torch.optim.Adam(
            optimizer_groups,
            lr=self.learning_rate,
        )

    def _optimizer_parameter_groups(self):
        pan_parameters = []
        if self.pansharpening_enabled:
            pan_parameters = [
                self.pan_response_logits,
                self.pan_gain_raw,
                self.pan_bias,
            ]
        excluded_parameter_ids = {id(value) for value in pan_parameters}
        reconstruction_parameters = [
            value
            for value in self.parameters
            if id(value) not in excluded_parameter_ids
        ]
        optimizer_groups = [
            {
                "params": reconstruction_parameters,
                "lr": self.learning_rate,
            }
        ]
        if pan_parameters:
            self.pan_optimizer_group_index = len(optimizer_groups)
            optimizer_groups.append(
                {
                    "params": pan_parameters,
                    "lr": 0.0,
                }
            )
        return optimizer_groups

    def configure_trajectory_length(self, trajectory_length):
        requested = max(int(trajectory_length), 1)
        initialized = int(self.time_factor.shape[0])
        if initialized != requested:
            raise ValueError(
                f"Temporal Tucker was initialized for {initialized} steps, "
                f"but the sampler produced {requested} steps."
            )

    def _run_full_image_features(self):
        inputs = self.image_net_inputs.unsqueeze(0).expand(
            self.rank,
            -1,
            -1,
            -1,
        )
        outputs = self._run_rank_ensemble(
            self.image_net,
            self.image_params,
            self.image_buffers,
            inputs,
        )
        outputs = outputs[:, :, : self.height, : self.width]
        spatial_maps = outputs.squeeze(1)
        image_out = spatial_maps.reshape(
            self.rank,
            -1,
        ).transpose(0, 1).contiguous()
        return image_out

    @staticmethod
    def _spectral_second_difference_loss(spectral_term):
        if spectral_term.shape[0] < 3:
            return torch.sum(spectral_term) * 0.0
        second_difference = (
            spectral_term[2:]
            - 2.0 * spectral_term[1:-1]
            + spectral_term[:-2]
        )
        return torch.mean(torch.square(second_difference))

    def _tucker_spectral_smoothness_loss(self, spectral_factor):
        factor_loss = self._spectral_second_difference_loss(
            spectral_factor
        )
        bias_loss = self._spectral_second_difference_loss(
            self.spectral_bias.reshape(-1, 1)
        )
        return (
            factor_loss
            + self.bias_spectral_smooth_scale * bias_loss
        )

    def _initialize_time_factors(self):
        length = int(self.trajectory_length)
        if length < 3 or self.time_rank > length:
            raise ValueError("Paper TTPM requires K >= 3 and 1 <= time rank <= K.")
        # Generate the fixed dictionary and its curvature in float64. Direct
        # second differences of a float32 path lose accuracy at long schedules.
        positions = torch.arange(length, device=self.device, dtype=torch.float64)
        frequencies = torch.arange(self.time_rank, device=self.device, dtype=torch.float64)
        angles = (positions[:, None] + 0.5) * frequencies[None, :] * torch.pi / length
        basis = 2.0**0.5 * torch.cos(angles)
        basis[:, 0] = 1.0
        dtype = self.tucker_terminal_core.dtype
        self.time_factor = basis.to(dtype=dtype)
        self.centered_time_factor = (basis[:, 1:] - basis[-1:, 1:]).to(dtype=dtype)
        # D2 T[:, l] = -4 sin(l*pi/(2*K))^2 T[1:-1, l]. Keep the
        # full interior Gram, including cross-mode terms and paper normalization.
        eigenvalues = -4.0 * torch.sin(frequencies[1:] * torch.pi / (2 * length)).square()
        curvature = (length - 1)**2 * basis[1:-1, 1:] * eigenvalues
        self.temporal_curvature_gram = (
            curvature.T @ curvature / (length - 2)
        ).to(dtype=dtype)

    def _effective_tucker_core(self):
        index = int(self.trajectory_iteration) - 1
        if not 0 <= index < int(self.time_factor.shape[0]):
            raise ValueError("Reverse-stage index lies outside the initialized trajectory.")
        return self.tucker_terminal_core + torch.einsum(
            "l,lrs->rs", self.centered_time_factor[index], self.tucker_temporal_modes
        )

    def _trajectory_curvature_error(self):
        if self.time_rank == 1:
            return self.tucker_terminal_core.sum() * 0.0
        coefficients = self.tucker_temporal_modes.flatten(start_dim=1)
        return torch.sum(
            coefficients * (self.temporal_curvature_gram @ coefficients)
        ) / self.tucker_terminal_core.numel()

    def _tucker_spectral_forward(self, update_regularizers=True):
        active_core = self._effective_tucker_core()
        coefficients = self.image_out.mm(active_core)
        residual = coefficients.mm(self.spectral_factor.transpose(0, 1))
        if update_regularizers:
            self.loss_spectral = (
                self._tucker_spectral_smoothness_loss(
                    self.spectral_factor
                )
            )
            self.loss_trajectory_curvature = (
                self._trajectory_curvature_error()
            )
        reconstruction = self.spectral_bias.reshape(1, -1) + residual
        return reconstruction

    def _two_state_spectral_continuity_loss(
        self,
        reconstruction_hwc,
    ):
        if (
            self.two_state_spectral_weight <= 0.0
            or self.vem_precision_vector is None
            or reconstruction_hwc.shape[-1] < 3
        ):
            return torch.sum(reconstruction_hwc) * 0.0
        reliability = self._image_from_vector(
            self.vem_precision_vector.clamp(0.0, 1.0)
        )
        second_difference = (
            reconstruction_hwc[..., 2:]
            - 2.0 * reconstruction_hwc[..., 1:-1]
            + reconstruction_hwc[..., :-2]
        )
        local_unreliability = 1.0 - (
            reliability[..., 2:]
            + reliability[..., 1:-1]
            + reliability[..., :-2]
        ) / 3.0
        weighted_energy = torch.sum(
            local_unreliability
            * torch.square(second_difference)
        )
        return weighted_energy / local_unreliability.sum().clamp_min(1.0)

    def _fit_step(self, image_noisy, at, vem_precision):
        self.image_torch = self._vectorize_hwc(self._as_hwc_tensor(image_noisy))
        self._set_vem_precision(vem_precision)
        self.optimizer.zero_grad(set_to_none=True)
        self._optimization_closure(at)
        self.optimizer.step()
        return self._current_reconstruction()

    def optimize(self, image_noisy, at, vem_precision, average):
        current = self._fit_step(image_noisy, at, vem_precision)
        updated = average.detach().to(device=self.device, dtype=torch.float32).clone()
        updated.mul_(self.exp_weight).add_(current, alpha=1.0 - self.exp_weight)
        # Keep the original spatial ordering. The bridge samples noise with
        # randn_like, so the endpoint strides determine the seeded noise layout.
        return self._image_from_vector(self._vectorize_hwc(updated.clamp(0.0, 1.0)))

    def diffusion_prefit_reference(self, image_noisy, at):
        """Fit the VEM reference without spectral reliability from the previous stage."""
        return self._fit_step(image_noisy, at, None).clamp(0.0, 1.0)

    @torch.no_grad()
    def _current_reconstruction(self):
        self.image_out = self._run_full_image_features()
        image_vector = self._tucker_spectral_forward(update_regularizers=False)
        return self._image_from_vector(image_vector).detach()

    def _optimization_closure(self, at):
        alpha_bar = at[0, 0, 0, 0]
        self.image_out = self._run_full_image_features()
        self.image_com = self._tucker_spectral_forward()
        reconstruction_hwc = self._image_from_vector(self.image_com)
        self.loss_two_state_spectral = (
            self._two_state_spectral_continuity_loss(
                reconstruction_hwc
            )
        )
        if self.pansharpening_enabled:
            (
                self.loss_pansharpen_lr,
                self.loss_pansharpen_pan_intensity,
                self.loss_pansharpen_pan_gradient,
                self.loss_pansharpen_pan_response,
            ) = self._pansharpening_losses(reconstruction_hwc)
        diffusion_image = self.image_com * 2.0 - 1.0
        residual = diffusion_image * alpha_bar.sqrt() - self.image_torch
        diffusion_variance = (1.0 - alpha_bar).clamp_min(1e-6)
        diffusion_loss = torch.mean(torch.square(residual)) / diffusion_variance
        self.total_loss = (
            diffusion_loss
            + self.spectral_smooth_weight * self.loss_spectral
            + self.two_state_spectral_weight_current
            * self.loss_two_state_spectral
            + self.trajectory_curvature_weight
            * self.loss_trajectory_curvature
        )
        if self.pansharpening_enabled:
            self.total_loss = (
                self.total_loss
                + self.physical_loss_weight
                * (
                    self.pansharpen_lr_weight
                    * self.loss_pansharpen_lr
                    + self.pan_loss_scale_current
                    * (
                        self.pansharpen_pan_intensity_weight
                        * self.loss_pansharpen_pan_intensity
                        + self.pansharpen_pan_gradient_weight
                        * self.loss_pansharpen_pan_gradient
                        + self.pansharpen_pan_response_smooth
                        * self.loss_pansharpen_pan_response
                    )
                )
            )
        self.total_loss.backward()
        if (
            self.spectral_factor is not None
            and self.spectral_factor.grad is not None
        ):
            self.spectral_factor.grad.mul_(
                self.spectral_grad_mult_current
            )
        if self.pansharpening_enabled:
            for pan_parameter in (
                self.pan_response_logits,
                self.pan_gain_raw,
                self.pan_bias,
            ):
                if pan_parameter.grad is not None:
                    pan_parameter.grad.mul_(
                        self.pan_response_grad_mult_current
                    )
