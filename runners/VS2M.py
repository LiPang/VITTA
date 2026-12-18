#!/usr/bin/env python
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

from models.fcn import fcn
from models.noise import spatial_noise_input, spectral_noise_input
from models.skip import skip
from runners.pansharpening import (
    gradient_components,
    normalized_precision_weights,
    robust_pan_loss_scales,
    vem_clean_observation,
)
from runners.vs2m_backends import build_vs2m_backend


class KLLoss(nn.Module):
    def forward(self, value):
        reference_mean = 0.0
        observed_mean = torch.mean(value)
        reference_variance = 1.0
        observed_variance = torch.var(value).clamp_min(1e-12)
        return (
            0.5 * torch.log(observed_variance / reference_variance)
            + (
                reference_variance
                + torch.square(reference_mean - observed_mean)
            )
            / (2.0 * observed_variance)
            - 0.5
        )


class TVLoss3d(nn.Module):
    def __init__(self, weight=1.0):
        super().__init__()
        self.weight = float(weight)

    def forward(self, value):
        batch_size = value.shape[0]
        spectral_count = self._tensor_size(value[:, 1:, :, :])
        height_count = self._tensor_size(value[:, :, 1:, :])
        width_count = self._tensor_size(value[:, :, :, 1:])
        spectral_tv = torch.square(
            value[:, 1:, :, :] - value[:, :-1, :, :]
        ).sum()
        height_tv = torch.square(
            value[:, :, 1:, :] - value[:, :, :-1, :]
        ).sum()
        width_tv = torch.square(
            value[:, :, :, 1:] - value[:, :, :, :-1]
        ).sum()
        return (
            self.weight
            * 2.0
            * (
                height_tv / height_count
                + width_tv / width_count
                + 0.5 * spectral_tv / spectral_count
            )
            / batch_size
        )

    @staticmethod
    def _tensor_size(value):
        return value.shape[1] * value.shape[2] * value.shape[3]


class VS2M:
    """Temporal Tucker VS2M head used by the public release."""

    pansharpening_enabled = False
    spectral_freeze_until = 0.06
    spectral_slow_until = 0.30
    spectral_slow_lr_mult = 0.25

    def __init__(
        self,
        rank,
        image_noisy,
        beta,
        lr=0.001,
        device=None,
        vs2m_trajectory_length=0,
        vs2m_model="temporal_tucker",
        vs2m_time_rank=3,
        vs2m_spatial_rank=0,
        vs2m_spectral_rank=6,
        vs2m_data_loss_weight=1.0,
        vs2m_kl_weight=0.0,
        vs2m_spectral_smooth=0.05,
        vs2m_bias_spectral_smooth_scale=1.0,
        vs2m_two_state_spectral=2.0,
        vs2m_two_state_spectral_power=2.0,
        vs2m_trajectory_curvature=0.01,
        vs2m_trajectory_spectral_proximal=0.0,
        vs2m_trajectory_spectral_smooth_proximal=0.0,
        vs2m_trajectory_spectral_proximal_start=0.0,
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
        self.beta = float(beta)
        self.backend = build_vs2m_backend(vs2m_model, vs2m_time_rank)
        self.vs2m_model = self.backend.name
        self.vs2m_mode = self.backend.mode
        self.time_rank = self.backend.time_rank
        if self.vs2m_mode == "matrix":
            self.rank = int(rank)
        elif int(vs2m_spatial_rank) > 0:
            self.rank = int(vs2m_spatial_rank)
        else:
            self.rank = int(rank)
        self.spectral_rank = int(vs2m_spectral_rank)
        self.data_loss_weight = float(vs2m_data_loss_weight)
        self.kl_weight = float(vs2m_kl_weight)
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
        self.trajectory_spectral_proximal = float(
            vs2m_trajectory_spectral_proximal
        )
        self.trajectory_spectral_smooth_proximal = float(
            vs2m_trajectory_spectral_smooth_proximal
        )
        self.trajectory_spectral_proximal_start = float(
            vs2m_trajectory_spectral_proximal_start
        )
        self.trajectory_spectral_proximal_effective = 0.0
        self.trajectory_spectral_proximal_missing_band_count = 0
        self.trajectory_spectral_smooth_proximal_effective = 0.0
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
        # Lphys exists only for the LRMS/PAN inverse problem. Direct-task
        # observation bridges are sampler transitions and must not make this
        # pansharpening coefficient appear active in model diagnostics.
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
        self.pansharpen_lr_information_precision = None
        self.pansharpen_latest_pan_prediction = None
        self.pansharpen_pan_intensity_scale = None
        self.pansharpen_pan_gradient_scale = None
        self.include_pansharpening_in_closure = False
        self.channel = int(image_noisy.shape[2])
        self.height = int(image_noisy.shape[0])
        self.width = int(image_noisy.shape[1])
        self.trajectory_length = int(vs2m_trajectory_length)
        if self.vs2m_model == "temporal_tucker":
            if self.trajectory_length < 3:
                raise ValueError(
                    "Paper TTPM requires at least three reverse stages."
                )
            if self.time_rank > self.trajectory_length:
                raise ValueError(
                    f"Temporal Tucker rank {self.time_rank} exceeds trajectory "
                    f"length {self.trajectory_length}."
                )

        initial_image = self._as_hwc_tensor(image_noisy)
        self.image = self._vectorize_hwc(initial_image)
        self.spectral_bias = nn.Parameter(self._initial_spectral_bias(initial_image))
        self.learning_rate = float(lr)
        self.input_depth = 1
        self.output_depth = 1
        self.trajectory_iteration = 1
        self.trajectory_progress = 0.0
        self.active_time_index = 0
        self.vem_precision_vector = None
        self.data_weight_vector = None
        self.include_diffusion_terms = True
        self.latest_diagnostics = {}
        self.image_net = None
        self.image_params = None
        self.image_buffers = None
        self.mask_net = None
        self.mask_params = None
        self.mask_buffers = None
        self.mask_net_inputs = None
        self.tucker_terminal_core = None
        self.tucker_temporal_modes = None
        self.time_factor = None
        self.spectral_factor = None
        self.image_out = None
        self.mask_out = None
        self.image_net_inputs = None
        self._init_all()
        self.out_avg = torch.zeros_like(initial_image)
        self.previous = torch.zeros_like(initial_image)
        self.res = torch.zeros((), device=self.device)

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
        if self.bias_init == "observation_mean":
            return torch.mean(image.reshape(-1, image.shape[2]), dim=0)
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
        self.trajectory_progress = progress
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

    def _set_data_weight(self, data_weight):
        if data_weight is None:
            self.data_weight_vector = None
            return
        weight_tensor = self._as_hwc_tensor(data_weight)
        if tuple(weight_tensor.shape) != (
            self.height,
            self.width,
            self.channel,
        ):
            raise ValueError(
                "The data-fidelity weight must match the HWC reconstruction"
            )
        self.data_weight_vector = self._vectorize_hwc(
            weight_tensor
        ).clamp_min(0.0)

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
        self.pansharpen_lr_information_precision = None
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
            self.pansharpen_lr_information_precision = None
            return
        self.pansharpen_lr_information_precision = vem_result[
            "precision"
        ].detach().to(
            device=self.device,
            dtype=torch.float32,
        )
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
        zero = torch.sum(reconstruction_hwc) * 0.0
        if not self.pansharpening_enabled:
            return zero, zero, zero, zero, None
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
            predicted_pan,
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
            "pan_intensity_loss_scale": float(
                self.pansharpen_pan_intensity_scale.detach().cpu().item()
            ),
            "pan_gradient_loss_scale": float(
                self.pansharpen_pan_gradient_scale.detach().cpu().item()
            ),
        }
        if self.pansharpen_latest_pan_prediction is not None:
            artifacts["estimated_pan"] = (
                self.pansharpen_latest_pan_prediction.detach().cpu()
            )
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
        if self.vs2m_mode == "matrix":
            mask_models = []
            for _ in range(self.rank):
                mask_models.append(
                    fcn(
                        self.channel,
                        self.channel,
                        num_hidden=[128, 256, 256, 128],
                    ).to(self.device)
                )
            self.mask_net = copy.deepcopy(mask_models[0]).to("meta")
            self.mask_params, self.mask_buffers = stack_module_state(
                mask_models
            )
            parameters.extend(self.mask_params.values())
            self._init_pansharpening_parameters(parameters)
            self.parameters = list(parameters)
            return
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
            self.backend.initialize_time_factors(self)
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
        if self.vs2m_mode == "matrix":
            self.mask_net_inputs = spectral_noise_input(
                1,
                self.channel,
            ).to(self.device).squeeze(0).detach()

    def _init_all(self):
        self._init_nets()
        self._init_inputs()
        self.kl_loss = KLLoss().to(self.device)
        self.tv_loss = TVLoss3d().to(self.device)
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
        if self.vs2m_model != "temporal_tucker":
            return
        requested = max(int(trajectory_length), 1)
        initialized = int(self.time_factor.shape[0])
        if initialized != requested:
            raise ValueError(
                f"Temporal Tucker was initialized for {initialized} steps, "
                f"but the sampler produced {requested} steps."
            )

    def _run_full_image_features(self, detach_outputs=False):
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
        if detach_outputs:
            outputs = outputs.detach()
        spatial_maps = outputs.squeeze(1)
        image_out = spatial_maps.reshape(
            self.rank,
            -1,
        ).transpose(0, 1).contiguous()
        return spatial_maps, image_out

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

    def _effective_tucker_core(self):
        return self.backend.effective_core(self)

    def _trajectory_spectral_proximal_map(self, reconstruction):
        self.trajectory_spectral_proximal_effective = 0.0
        self.trajectory_spectral_proximal_missing_band_count = 0
        self.trajectory_spectral_smooth_proximal_effective = 0.0
        if (
            (
                self.trajectory_spectral_proximal <= 0.0
                and self.trajectory_spectral_smooth_proximal <= 0.0
            )
            or self.vem_precision_vector is None
            or reconstruction.shape[-1] < 2
        ):
            return reconstruction

        if self.trajectory_spectral_proximal_start >= 1.0:
            schedule = float(self.trajectory_progress >= 1.0)
        elif self.trajectory_progress <= (
            self.trajectory_spectral_proximal_start
        ):
            schedule = 0.0
        else:
            schedule = (
                self.trajectory_progress
                - self.trajectory_spectral_proximal_start
            ) / (1.0 - self.trajectory_spectral_proximal_start)
        if schedule <= 0.0:
            return reconstruction

        smooth_weight = (
            self.trajectory_spectral_smooth_proximal
            * schedule
        )
        projected = reconstruction
        if smooth_weight > 0.0 and reconstruction.shape[-1] >= 3:
            channel_count = int(reconstruction.shape[-1])
            second_difference = torch.zeros(
                (channel_count - 2, channel_count),
                device=reconstruction.device,
                dtype=reconstruction.dtype,
            )
            row = torch.arange(
                channel_count - 2,
                device=reconstruction.device,
            )
            second_difference[row, row] = 1.0
            second_difference[row, row + 1] = -2.0
            second_difference[row, row + 2] = 1.0
            gram = second_difference.transpose(0, 1).mm(
                second_difference
            )
            system = (
                torch.eye(
                    channel_count,
                    device=reconstruction.device,
                    dtype=reconstruction.dtype,
                )
                + smooth_weight * gram
            )
            projected = torch.linalg.solve(
                system,
                reconstruction.detach().transpose(0, 1),
            ).transpose(0, 1)
            self.trajectory_spectral_smooth_proximal_effective = float(
                smooth_weight
            )

        reliability = self.vem_precision_vector.clamp(0.0, 1.0)
        detached_projected = projected.detach()
        fully_missing = torch.all(reliability == 0.0, dim=0)
        missing_indices = torch.nonzero(
            fully_missing,
            as_tuple=False,
        ).reshape(-1)
        observed_indices = torch.nonzero(
            ~fully_missing,
            as_tuple=False,
        ).reshape(-1)
        self.trajectory_spectral_proximal_missing_band_count = int(
            missing_indices.numel()
        )
        effective_weight = min(
            self.trajectory_spectral_proximal,
            1.0,
        ) * schedule
        if (
            effective_weight <= 0.0
            or missing_indices.numel() == 0
            or observed_indices.numel() == 0
        ):
            return projected
        self.trajectory_spectral_proximal_effective = float(
            effective_weight
        )

        projected = projected.clone()
        for missing_index_tensor in missing_indices:
            missing_index = int(missing_index_tensor.detach().cpu().item())
            left = observed_indices[observed_indices < missing_index]
            right = observed_indices[observed_indices > missing_index]
            if left.numel() == 0:
                right_index = int(right[0].detach().cpu().item())
                harmonic_target = detached_projected[..., right_index]
            elif right.numel() == 0:
                left_index = int(left[-1].detach().cpu().item())
                harmonic_target = detached_projected[..., left_index]
            else:
                left_index = int(left[-1].detach().cpu().item())
                right_index = int(right[0].detach().cpu().item())
                right_weight = float(
                    (missing_index - left_index)
                    / (right_index - left_index)
                )
                harmonic_target = (
                    (1.0 - right_weight)
                    * detached_projected[..., left_index]
                    + right_weight
                    * detached_projected[..., right_index]
                )
            projected[..., missing_index] = (
                (1.0 - effective_weight)
                * projected[..., missing_index]
                + effective_weight * harmonic_target
            )
        return projected

    @torch.no_grad()
    def _apply_emitted_trajectory_spectral_proximal(
        self,
        reconstruction_hwc,
    ):
        reconstruction_vector = self._vectorize_hwc(reconstruction_hwc)
        projected_vector = self._trajectory_spectral_proximal_map(
            reconstruction_vector
        )
        projected_hwc = self._image_from_vector(projected_vector).detach()
        self.latest_diagnostics[
            "vs2m_trajectory_spectral_proximal_effective"
        ] = float(self.trajectory_spectral_proximal_effective)
        self.latest_diagnostics[
            "vs2m_trajectory_spectral_proximal_missing_band_count"
        ] = float(self.trajectory_spectral_proximal_missing_band_count)
        self.latest_diagnostics[
            "vs2m_trajectory_spectral_smooth_proximal_effective"
        ] = float(self.trajectory_spectral_smooth_proximal_effective)
        return projected_hwc

    def _matrix_spectral_forward(self):
        return self.backend.reconstruct(self)

    def _tucker_spectral_forward(self, update_regularizers=True):
        active_core = self._effective_tucker_core()
        coefficients = self.image_out.mm(active_core)
        residual = coefficients.mm(self.spectral_factor.transpose(0, 1))
        if update_regularizers:
            self.mask_out = active_core.mm(
                self.spectral_factor.transpose(0, 1)
            )
            self.loss_spectral = (
                self._tucker_spectral_smoothness_loss(
                    self.spectral_factor
                )
            )
            self.loss_trajectory_curvature = (
                self.backend.trajectory_curvature_error(self)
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

    def get_diagnostics(self):
        return {
            name: float(value)
            for name, value in self.latest_diagnostics.items()
        }

    def optimize(
        self,
        image_noisy,
        at,
        vem_precision,
        average,
        data_weight=None,
        include_diffusion_terms=True,
    ):
        # image_noisy is the current reverse-diffusion state x_t. It is not
        # the task observation; observations enter through the sampler bridge
        # (direct tasks) or the LRMS/PAN likelihood (pansharpening).
        noisy_tensor = self._as_hwc_tensor(image_noisy)
        self.image = self._vectorize_hwc(noisy_tensor)
        if torch.is_tensor(average):
            self.out_avg = average.detach().to(
                device=self.device,
                dtype=torch.float32,
            ).clone()
        else:
            self.out_avg = torch.zeros_like(noisy_tensor)
        if self.previous.shape != noisy_tensor.shape:
            self.previous = torch.zeros_like(noisy_tensor)
        self.image_torch = self.image
        self._set_vem_precision(vem_precision)
        self._set_data_weight(data_weight)
        self.include_diffusion_terms = bool(include_diffusion_terms)
        self.optimizer.zero_grad(set_to_none=True)
        self.include_pansharpening_in_closure = self.pansharpening_enabled
        self._optimization_closure(at)
        self.optimizer.step()
        current = self._current_reconstruction()
        self._update_ema(current)
        reconstruction = self.out_avg.clamp(0.0, 1.0).detach()
        reconstruction = (
            self._apply_emitted_trajectory_spectral_proximal(
                reconstruction
            )
        )
        clipped_current = current.clamp(0.0, 1.0)
        self.latest_diagnostics["vs2m_raw_to_emitted_rms"] = float(
            torch.sqrt(
                torch.mean(torch.square(current - reconstruction))
            )
            .cpu()
            .item()
        )
        self.latest_diagnostics[
            "vs2m_clipped_to_emitted_rms"
        ] = float(
            torch.sqrt(
                torch.mean(torch.square(clipped_current - reconstruction))
            )
            .cpu()
            .item()
        )
        self.latest_diagnostics["vs2m_raw_to_clipped_rms"] = float(
            torch.sqrt(
                torch.mean(torch.square(current - clipped_current))
            )
            .cpu()
            .item()
        )
        raw_outside = torch.logical_or(current < 0.0, current > 1.0)
        self.latest_diagnostics[
            "vs2m_raw_outside_unit_fraction"
        ] = float(
            raw_outside.to(dtype=torch.float32).mean().cpu().item()
        )
        self.out_avg.copy_(reconstruction)
        self.previous = reconstruction.detach().clone()
        return reconstruction

    def diffusion_prefit_reference(
        self,
        image_noisy,
        at,
        average,
    ):
        """Take one task-objective prefit update and return its reconstruction.

        Direct restoration uses Ldiff plus its active Eq. (32) regularizers.
        Pansharpening additionally keeps Lphys active because the LRMS and PAN
        likelihoods are part of that task's basic objective, including during
        the auxiliary update used to form the VEM residual reference.
        """
        # The prefit input is likewise x_t, so Eq. (26) remains the diffusion
        # consistency term and cannot be confused with Lphys.
        noisy_tensor = self._as_hwc_tensor(image_noisy)
        self.image = self._vectorize_hwc(noisy_tensor)
        if torch.is_tensor(average):
            self.out_avg = average.detach().to(
                device=self.device,
                dtype=torch.float32,
            ).clone()
        else:
            self.out_avg = torch.zeros_like(noisy_tensor)
        if self.previous.shape != noisy_tensor.shape:
            self.previous = torch.zeros_like(noisy_tensor)
        self.image_torch = self.image
        self._set_vem_precision(None)
        self._set_data_weight(None)
        self.include_diffusion_terms = True
        self.optimizer.zero_grad(set_to_none=True)
        self.include_pansharpening_in_closure = self.pansharpening_enabled
        self._optimization_closure(at)
        self.optimizer.step()
        return self._current_reconstruction().detach().clamp(0.0, 1.0)

    @torch.no_grad()
    def _current_reconstruction(self):
        _, self.image_out = self._run_full_image_features(
            detach_outputs=True
        )
        if self.vs2m_mode == "tucker":
            image_vector = self._tucker_spectral_forward(
                update_regularizers=False
            )
        else:
            image_vector = self._matrix_spectral_forward()
        return self._image_from_vector(image_vector).detach()

    @torch.no_grad()
    def _update_ema(self, current_reconstruction):
        self.image_com_np = current_reconstruction.detach()
        self.out_avg.mul_(self.exp_weight).add_(
            self.image_com_np,
            alpha=1.0 - self.exp_weight,
        )
        numerator = torch.sum(
            torch.square(self.out_avg - self.previous)
        )
        denominator = torch.sum(
            torch.square(self.previous)
        ).clamp_min(1e-12)
        self.res = torch.sqrt(numerator / denominator)
        self.previous = self.out_avg.detach().clone()
        if "vs2m_ema_residual" in self.latest_diagnostics:
            self.latest_diagnostics["vs2m_ema_residual"] = float(
                self.res.detach().cpu().item()
            )

    def _optimization_closure(self, at):
        alpha_bar = at[0, 0, 0, 0]
        _, self.image_out = self._run_full_image_features()
        if self.vs2m_mode == "tucker":
            self.image_com = self._tucker_spectral_forward()
        else:
            self.image_com = self._matrix_spectral_forward()
        self.image_com_np = self._image_from_vector(self.image_com)
        self.loss_two_state_spectral = (
            self._two_state_spectral_continuity_loss(
                self.image_com_np
            )
        )
        if self.include_pansharpening_in_closure:
            (
                self.loss_pansharpen_lr,
                self.loss_pansharpen_pan_intensity,
                self.loss_pansharpen_pan_gradient,
                self.loss_pansharpen_pan_response,
                predicted_pan,
            ) = self._pansharpening_losses(self.image_com_np)
        else:
            zero = torch.sum(self.image_com_np) * 0.0
            self.loss_pansharpen_lr = zero
            self.loss_pansharpen_pan_intensity = zero
            self.loss_pansharpen_pan_gradient = zero
            self.loss_pansharpen_pan_response = zero
            predicted_pan = None
        self.pansharpen_latest_pan_prediction = (
            None if predicted_pan is None else predicted_pan.detach()
        )
        if self.include_diffusion_terms:
            diffusion_image = self.image_com * 2.0 - 1.0
            residual = (
                diffusion_image * alpha_bar.sqrt()
                - self.image_torch
            )
            diffusion_variance = (1.0 - alpha_bar).clamp_min(1e-6)
            residual_square = torch.square(residual)
            if self.data_weight_vector is None:
                self.loss1 = torch.mean(residual_square) / diffusion_variance
            else:
                weighted_square = self.data_weight_vector * residual_square
                self.loss1 = (
                    torch.sum(weighted_square)
                    / self.data_weight_vector.sum().clamp_min(1.0)
                    / diffusion_variance
                )
            self.et = -residual / (1.0 - alpha_bar).sqrt()
            self.mean = torch.mean(self.et)
            self.var = torch.var(self.et)
            self.loss2 = self.kl_loss(self.et)
        else:
            direct_residual = self.image_com - self.image_torch
            residual_square = torch.square(direct_residual)
            if self.data_weight_vector is None:
                self.loss1 = torch.mean(residual_square)
            else:
                weighted_square = self.data_weight_vector * residual_square
                self.loss1 = (
                    torch.sum(weighted_square)
                    / self.data_weight_vector.sum().clamp_min(1.0)
                )
            zero = torch.sum(self.image_com) * 0.0
            diffusion_variance = torch.ones_like(alpha_bar)
            self.et = torch.zeros_like(self.image_com)
            self.mean = zero
            self.var = zero
            self.loss2 = zero
        self.loss3 = self.tv_loss(
            self.image_com_np.permute(2, 0, 1).unsqueeze(0)
        )
        self.total_loss = (
            self.data_loss_weight * self.loss1
            + self.beta * self.loss3
            + self.kl_weight * self.loss2
            + self.spectral_smooth_weight * self.loss_spectral
            + self.two_state_spectral_weight_current
            * self.loss_two_state_spectral
            + self.trajectory_curvature_weight
            * self.loss_trajectory_curvature
        )
        if self.include_pansharpening_in_closure:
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
        self.latest_diagnostics = {
            "vs2m_loss_dc": self.loss1.detach().cpu().item(),
            "vs2m_data_loss_weight": float(self.data_loss_weight),
            "vs2m_diffusion_terms_enabled": float(
                self.include_diffusion_terms
            ),
            "vs2m_data_weight_mean": (
                1.0
                if self.data_weight_vector is None
                else self.data_weight_vector.detach().mean().cpu().item()
            ),
            "vs2m_loss_diffusion_mean": (
                torch.mean(residual_square).detach().cpu().item()
            ),
            "vs2m_diffusion_variance": (
                diffusion_variance.detach().cpu().item()
            ),
            "vs2m_loss_kl": self.loss2.detach().cpu().item(),
            "vs2m_loss_tv": self.loss3.detach().cpu().item(),
            "vs2m_loss_spectral": (
                self.loss_spectral.detach().cpu().item()
            ),
            "vs2m_loss_two_state_spectral": (
                self.loss_two_state_spectral.detach().cpu().item()
            ),
            "vs2m_two_state_spectral_weight_current": float(
                self.two_state_spectral_weight_current
            ),
            "vs2m_spectral_grad_mult_current": float(
                self.spectral_grad_mult_current
            ),
            "vs2m_loss_trajectory_curvature": (
                self.loss_trajectory_curvature.detach().cpu().item()
            ),
            "vs2m_trajectory_spectral_proximal": float(
                self.trajectory_spectral_proximal
            ),
            "vs2m_trajectory_spectral_smooth_proximal": float(
                self.trajectory_spectral_smooth_proximal
            ),
            "vs2m_trajectory_spectral_proximal_start": float(
                self.trajectory_spectral_proximal_start
            ),
            "vs2m_trajectory_spectral_proximal_effective": float(
                self.trajectory_spectral_proximal_effective
            ),
            "vs2m_trajectory_spectral_proximal_missing_band_count": float(
                self.trajectory_spectral_proximal_missing_band_count
            ),
            "vs2m_trajectory_spectral_smooth_proximal_effective": float(
                self.trajectory_spectral_smooth_proximal_effective
            ),
            "vs2m_terminal_core_norm": (
                0.0
                if self.tucker_terminal_core is None
                else self.tucker_terminal_core.detach().norm().cpu().item()
            ),
            "vs2m_temporal_modes_norm": (
                0.0
                if self.tucker_temporal_modes is None
                else self.tucker_temporal_modes.detach()
                .norm()
                .cpu()
                .item()
            ),
            "vs2m_loss_pansharpen_lr": (
                self.loss_pansharpen_lr.detach().cpu().item()
            ),
            "vs2m_loss_pansharpen_pan_intensity": (
                self.loss_pansharpen_pan_intensity.detach().cpu().item()
            ),
            "vs2m_loss_pansharpen_pan_gradient": (
                self.loss_pansharpen_pan_gradient.detach().cpu().item()
            ),
            "vs2m_loss_pansharpen_pan_response": (
                self.loss_pansharpen_pan_response.detach().cpu().item()
            ),
            "vs2m_pansharpen_pan_loss_scale_current": float(
                self.pan_loss_scale_current
            ),
            "vs2m_pansharpen_pan_response_grad_mult_current": float(
                self.pan_response_grad_mult_current
            ),
            "vs2m_pansharpen_pan_response_lr_current": float(
                self.pan_response_lr_current
            ),
            "vs2m_physical_loss_weight": float(
                self.physical_loss_weight
            ),
            "vs2m_total_loss": self.total_loss.detach().cpu().item(),
            "vs2m_residual_mean": self.mean.detach().cpu().item(),
            "vs2m_residual_var": self.var.detach().cpu().item(),
            "vs2m_ema_residual": self.res.detach().cpu().item(),
            "vs2m_model_is_temporal_tucker": float(
                self.vs2m_model == "temporal_tucker"
            ),
            "vs2m_model_is_native_vs2m": float(
                self.vs2m_model == "native_vs2m"
            ),
            "vs2m_temporal_parameterization_is_paper_dct": float(
                self.vs2m_model == "temporal_tucker"
            ),
            "vs2m_curvature_uses_full_dct_gram": float(
                self.vs2m_model == "temporal_tucker"
            ),
            "vs2m_tensor_rank_lambda": float(
                self.spectral_rank if self.vs2m_mode == "tucker" else 0
            ),
            "vs2m_tensor_rank_time": float(
                self.time_rank if self.vs2m_mode == "tucker" else 0
            ),
            "vs2m_spatial_basis_rank": float(self.rank),
            "vs2m_active_time_index": float(self.active_time_index),
            "vs2m_trajectory_length": float(
                self.time_factor.shape[0]
                if self.time_factor is not None
                else 0
            ),
        }
        if self.vs2m_mode == "tucker":
            core_bank_norm = torch.sqrt(
                torch.square(
                    torch.linalg.vector_norm(
                        self.tucker_terminal_core.detach()
                    )
                )
                + torch.square(
                    torch.linalg.vector_norm(
                        self.tucker_temporal_modes.detach()
                    )
                )
            ).cpu().item()
            self.latest_diagnostics.update(
                {
                    "vs2m_core_norm": torch.linalg.vector_norm(
                        self._effective_tucker_core().detach()
                    ).cpu().item(),
                    "vs2m_core_bank_norm": core_bank_norm,
                    "vs2m_spectral_norm": torch.linalg.vector_norm(
                        self.spectral_factor.detach()
                    ).cpu().item(),
                    "vs2m_spectral_bias_mean": (
                        self.spectral_bias.detach().mean().cpu().item()
                    ),
                    "vs2m_spectral_bias_norm": (
                        torch.linalg.vector_norm(
                            self.spectral_bias.detach()
                        ).cpu().item()
                    ),
                }
            )
        else:
            self.latest_diagnostics.update(
                {
                    "vs2m_spectral_bias_mean": (
                        self.spectral_bias.detach().mean().cpu().item()
                    ),
                    "vs2m_spectral_bias_norm": (
                        torch.linalg.vector_norm(
                            self.spectral_bias.detach()
                        ).cpu().item()
                    ),
                }
            )
        if self.pansharpening_enabled:
            response, gain, bias = self._estimated_pan_parameters()
            response_safe = response.detach().clamp_min(1e-12)
            response_entropy = -torch.sum(
                response_safe * torch.log(response_safe)
            )
            self.latest_diagnostics.update(
                {
                    "vs2m_pansharpening_enabled": 1.0,
                    "vs2m_pan_response_max": response_safe.max().cpu().item(),
                    "vs2m_pan_response_min": response_safe.min().cpu().item(),
                    "vs2m_pan_response_entropy": response_entropy.cpu().item(),
                    "vs2m_pan_gain": gain.detach().cpu().item(),
                    "vs2m_pan_bias": bias.detach().cpu().item(),
                }
            )
        else:
            self.latest_diagnostics["vs2m_pansharpening_enabled"] = 0.0
