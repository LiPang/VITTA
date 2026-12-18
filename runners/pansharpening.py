"""Known-downsampling and blind-PAN utilities for noisy pansharpening.

The restoration path deliberately does not read or require a PAN spectral
response function.  A non-negative simplex response is estimated from the
observed PAN and noisy LRMS data, then refined jointly inside the single
reverse-diffusion trajectory.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class PansharpeningObservation:
    """Validated noisy-LRMS/PAN observation and its HR initialization."""

    lrms_chw: np.ndarray
    pan_hw: np.ndarray
    initial_hr_chw: np.ndarray
    ratio: int
    channels: int
    lr_height: int
    lr_width: int
    hr_height: int
    hr_width: int


def _bicubic_interpolation_matrix(
    input_size: int,
    output_size: int,
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Recover PyTorch's 1-D bicubic weights using forward evaluations only.

    CUDA bicubic *backward* may be nondeterministic.  The pansharpening loss
    therefore uses PyTorch's exact bicubic forward but supplies a deterministic
    separable linear backward.  Building the weight matrix from resized basis
    vectors avoids duplicating version-sensitive boundary conventions.
    """
    input_size = int(input_size)
    output_size = int(output_size)
    if input_size <= 0 or output_size <= 0:
        raise ValueError("Bicubic interpolation sizes must be positive")
    identity = torch.eye(
        input_size,
        device=torch.device(device),
        dtype=dtype,
    ).reshape(
        input_size,
        1,
        1,
        input_size,
    )
    resized = F.interpolate(
        identity,
        size=(1, output_size),
        mode="bicubic",
        align_corners=True,
    )
    return resized[:, 0, 0, :].transpose(0, 1).contiguous()


class _DeterministicBicubicResize(torch.autograd.Function):
    """Exact bicubic forward with a deterministic separable adjoint."""

    @staticmethod
    def forward(
        ctx,
        value: torch.Tensor,
        output_height: int,
        output_width: int,
        height_matrix: torch.Tensor,
        width_matrix: torch.Tensor,
    ) -> torch.Tensor:
        ctx.save_for_backward(height_matrix, width_matrix)
        return F.interpolate(
            value,
            size=(int(output_height), int(output_width)),
            mode="bicubic",
            align_corners=True,
        )

    @staticmethod
    def backward(ctx, gradient_output: torch.Tensor):
        height_matrix, width_matrix = ctx.saved_tensors
        height_weights = height_matrix.to(
            device=gradient_output.device,
            dtype=gradient_output.dtype,
        )
        width_weights = width_matrix.to(
            device=gradient_output.device,
            dtype=gradient_output.dtype,
        )
        height_adjoint = torch.einsum(
            "oh,bcop->bchp",
            height_weights,
            gradient_output,
        )
        gradient_input = torch.einsum(
            "pw,bchp->bchw",
            width_weights,
            height_adjoint,
        )
        return gradient_input, None, None, None, None


def _deterministic_bicubic_resize(
    value: torch.Tensor,
    output_shape: tuple[int, int],
    height_matrix: torch.Tensor,
    width_matrix: torch.Tensor,
) -> torch.Tensor:
    return _DeterministicBicubicResize.apply(
        value,
        int(output_shape[0]),
        int(output_shape[1]),
        height_matrix,
        width_matrix,
    )


def _fold_replicate_padding_adjoint(
    padded_gradient: torch.Tensor,
    input_height: int,
    input_width: int,
    padding: int,
) -> torch.Tensor:
    """Apply the exact adjoint of symmetric 2-D replicate padding."""
    padding = int(padding)
    input_height = int(input_height)
    input_width = int(input_width)
    if padding == 0:
        return padded_gradient

    width_center = padded_gradient[
        ...,
        padding : padding + input_width,
    ]
    left_sum = padded_gradient[..., :padding].sum(dim=-1, keepdim=True)
    right_sum = padded_gradient[
        ...,
        padding + input_width :,
    ].sum(dim=-1, keepdim=True)
    if input_width == 1:
        width_folded = width_center + left_sum + right_sum
    else:
        width_folded = torch.cat(
            (
                width_center[..., :1] + left_sum,
                width_center[..., 1:-1],
                width_center[..., -1:] + right_sum,
            ),
            dim=-1,
        )

    height_center = width_folded[
        ...,
        padding : padding + input_height,
        :,
    ]
    top_sum = width_folded[..., :padding, :].sum(dim=-2, keepdim=True)
    bottom_sum = width_folded[
        ...,
        padding + input_height :,
        :,
    ].sum(dim=-2, keepdim=True)
    if input_height == 1:
        return height_center + top_sum + bottom_sum
    return torch.cat(
        (
            height_center[..., :1, :] + top_sum,
            height_center[..., 1:-1, :],
            height_center[..., -1:, :] + bottom_sum,
        ),
        dim=-2,
    )


class _DeterministicReplicateDepthwiseFilter(torch.autograd.Function):
    """Exact replicate-pad/depthwise-convolution forward and adjoint."""

    @staticmethod
    def forward(
        ctx,
        value: torch.Tensor,
        kernel: torch.Tensor,
        padding: int,
    ) -> torch.Tensor:
        padding = int(padding)
        ctx.padding = padding
        ctx.input_height = int(value.shape[-2])
        ctx.input_width = int(value.shape[-1])
        ctx.groups = int(value.shape[1])
        ctx.save_for_backward(kernel)
        padded = F.pad(
            value,
            (padding, padding, padding, padding),
            mode="replicate",
        )
        return F.conv2d(padded, kernel, groups=ctx.groups)

    @staticmethod
    def backward(ctx, gradient_output: torch.Tensor):
        (kernel,) = ctx.saved_tensors
        kernel = kernel.to(
            device=gradient_output.device,
            dtype=gradient_output.dtype,
        )
        padded_gradient = F.conv_transpose2d(
            gradient_output,
            kernel,
            groups=ctx.groups,
        )
        gradient_input = _fold_replicate_padding_adjoint(
            padded_gradient,
            ctx.input_height,
            ctx.input_width,
            ctx.padding,
        )
        return gradient_input, None, None


def _deterministic_replicate_depthwise_filter(
    value: torch.Tensor,
    kernel: torch.Tensor,
    padding: int,
) -> torch.Tensor:
    return _DeterministicReplicateDepthwiseFilter.apply(
        value,
        kernel,
        int(padding),
    )


def normalize_pan_array(pan: np.ndarray) -> np.ndarray:
    """Return a finite two-dimensional PAN image without changing radiometry."""
    values = np.asarray(pan, dtype=np.float32)
    if values.ndim != 2:
        raise ValueError(
            "PAN data must use HW layout without implicit dimension changes; "
            f"got shape {np.asarray(pan).shape}"
        )
    if not np.all(np.isfinite(values)):
        raise ValueError("PAN data contain NaN or infinite values")
    return np.ascontiguousarray(values, dtype=np.float32)


def scalar_ratio_from_array(values: Any, *, label: str = "ratio") -> int:
    """Parse one positive integer scale ratio from a MAT scalar/array."""
    raw = np.asarray(values)
    if raw.size != 1:
        raise ValueError(f"{label} must be a scalar, got shape {raw.shape}")
    value = float(raw.reshape(-1)[0])
    if not np.isfinite(value):
        raise ValueError(f"{label} must be finite")
    rounded = int(round(value))
    if rounded <= 1 or not math.isclose(value, rounded, rel_tol=0.0, abs_tol=1e-6):
        raise ValueError(f"{label} must be an integer greater than one")
    return rounded


def prepare_pansharpening_observation(
    lrms_chw: np.ndarray,
    pan: np.ndarray,
    ratio: int,
    *,
    initialization: str = "bicubic",
) -> PansharpeningObservation:
    """Validate shapes and construct the HR cube used only for initialization."""
    lrms = np.asarray(lrms_chw, dtype=np.float32)
    if lrms.ndim != 3:
        raise ValueError(f"Noisy LRMS must use CHW layout, got {lrms.shape}")
    if not np.all(np.isfinite(lrms)):
        raise ValueError("Noisy LRMS data contain NaN or infinite values")
    channels, lr_height, lr_width = (int(value) for value in lrms.shape)
    if channels <= 0 or lr_height <= 0 or lr_width <= 0:
        raise ValueError("Noisy LRMS dimensions must all be positive")
    pan_hw = normalize_pan_array(pan)
    hr_height, hr_width = (int(value) for value in pan_hw.shape)
    ratio = int(ratio)
    if ratio <= 1:
        raise ValueError("The pansharpening ratio must exceed one")
    expected_hr = (lr_height * ratio, lr_width * ratio)
    if (hr_height, hr_width) != expected_hr:
        raise ValueError(
            "PAN and LRMS shapes disagree with the scale ratio: "
            f"PAN is {(hr_height, hr_width)}, LRMS is {(lr_height, lr_width)}, "
            f"ratio is {ratio}, expected PAN {expected_hr}"
        )
    if hr_height != hr_width:
        raise ValueError(
            "The inherited VS2M spatial backbone currently expects square HR "
            f"crops, got {hr_height}x{hr_width}"
        )
    if hr_height < 64:
        raise ValueError(
            "The inherited VS2M spatial backbone requires an HR grid of at "
            f"least 64x64, got {hr_height}x{hr_width}"
        )
    if initialization not in {"bicubic", "nearest"}:
        raise ValueError(
            "Pansharpening initialization must be 'bicubic' or 'nearest'"
        )
    tensor = torch.from_numpy(np.ascontiguousarray(lrms)).unsqueeze(0)
    mode = str(initialization)
    if mode == "bicubic":
        initial = F.interpolate(
            tensor,
            size=(hr_height, hr_width),
            mode="bicubic",
            align_corners=True,
        )
    else:
        initial = F.interpolate(tensor, size=(hr_height, hr_width), mode="nearest")
    # The clean-scene convention of DDS2M is [0, 1].  Clipping is applied only
    # to the initialization, never to the physical noisy LRMS observation.
    initial = initial.clamp(0.0, 1.0)
    return PansharpeningObservation(
        lrms_chw=np.ascontiguousarray(lrms, dtype=np.float32),
        pan_hw=pan_hw,
        initial_hr_chw=initial.squeeze(0).numpy().astype(np.float32, copy=False),
        ratio=ratio,
        channels=channels,
        lr_height=lr_height,
        lr_width=lr_width,
        hr_height=hr_height,
        hr_width=hr_width,
    )


def _fsamp2(hd: np.ndarray) -> np.ndarray:
    hd = np.rot90(np.fft.fftshift(np.rot90(hd, 2)), 2)
    kernel = np.fft.fftshift(np.fft.ifft2(hd))
    kernel = np.rot90(kernel, 2)
    return np.real(kernel)


def _fir_filter_wind(
    frequency_response: np.ndarray,
    window_1d: np.ndarray,
) -> np.ndarray:
    size = int(window_1d.shape[0])
    coordinates = (
        np.arange(start=-(size - 1) / 2, stop=(size - 1) / 2 + 1)
        * 2
        / (size - 1)
    )
    x_grid, y_grid = np.meshgrid(coordinates, coordinates)
    radial = np.sqrt(x_grid**2 + y_grid**2)
    out_of_range = np.logical_or(
        radial < coordinates[0],
        radial > coordinates[-1],
    )
    radial[out_of_range] = 0
    window = np.interp(radial.reshape(-1), coordinates, window_1d).reshape(
        radial.shape
    )
    window[out_of_range] = 0
    return _fsamp2(frequency_response) * window


def _fspecial_gauss(size: tuple[int, int], sigma: float) -> np.ndarray:
    half_height, half_width = [(value - 1.0) / 2.0 for value in size]
    y_grid, x_grid = np.ogrid[
        -half_height : half_height + 1,
        -half_width : half_width + 1,
    ]
    kernel = np.exp(-(x_grid * x_grid + y_grid * y_grid) / (2.0 * sigma * sigma))
    kernel[kernel < np.finfo(kernel.dtype).eps * kernel.max()] = 0
    total = kernel.sum()
    if total != 0:
        kernel /= total
    return kernel


def _nyquist_filter(nyquist_frequency: float, ratio: int, kernel_size: int) -> np.ndarray:
    if not 0.0 < float(nyquist_frequency) < 1.0:
        raise ValueError("MTF Nyquist frequency must lie strictly in (0, 1)")
    cutoff = 1.0 / float(ratio)
    alpha = np.sqrt(
        ((kernel_size - 1) * (cutoff / 2.0)) ** 2
        / (-2.0 * np.log(float(nyquist_frequency)))
    )
    gaussian = _fspecial_gauss((kernel_size, kernel_size), alpha)
    desired = gaussian / np.max(gaussian)
    window = np.kaiser(kernel_size, 0.5)
    # Do not renormalize here.  The supplied dataset generator stores the raw
    # ``fir_filter_wind`` result, whose finite-precision sum is slightly below
    # one.  Retaining that detail makes the inference forward operator exactly
    # match the known data-generation operation.
    return np.real(_fir_filter_wind(desired, window)).astype(
        np.float32,
        copy=False,
    )


class KnownDownsamplingOperator:
    """Differentiable known spatial downsampler and matched backprojector.

    ``mtf_bicubic`` exactly mirrors the forward operation in the supplied data
    generator: replicate padding, a 41x41 MTF low-pass filter, and bicubic
    decimation with ``align_corners=True``.  The backprojector is the exact
    deterministic adjoint of that declared forward operator.
    """

    def __init__(
        self,
        *,
        ratio: int,
        hr_shape: tuple[int, int],
        mode: str = "mtf_bicubic",
        mtf_gnyq: float = 0.3,
        mtf_kernel_size: int = 41,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.ratio = int(ratio)
        self.hr_shape = tuple(int(value) for value in hr_shape)
        if self.ratio <= 1:
            raise ValueError("Downsampling ratio must exceed one")
        if any(value <= 0 for value in self.hr_shape):
            raise ValueError("HR spatial dimensions must be positive")
        if any(value % self.ratio != 0 for value in self.hr_shape):
            raise ValueError(
                f"HR shape {self.hr_shape} must be divisible by ratio {self.ratio}"
            )
        self.lr_shape = tuple(value // self.ratio for value in self.hr_shape)
        if mode not in {"mtf_bicubic", "bicubic"}:
            raise ValueError(
                "Known downsampling mode must be 'mtf_bicubic' or 'bicubic'"
            )
        self.mode = str(mode)
        self.mtf_gnyq = float(mtf_gnyq)
        self.mtf_kernel_size = int(mtf_kernel_size)
        if self.mtf_kernel_size <= 0 or self.mtf_kernel_size % 2 != 1:
            raise ValueError("MTF kernel size must be a positive odd integer")
        self.device = torch.device(device)
        self.dtype = dtype
        self.downsample_height_matrix = _bicubic_interpolation_matrix(
            self.hr_shape[0],
            self.lr_shape[0],
            device=self.device,
            dtype=self.dtype,
        )
        self.downsample_width_matrix = _bicubic_interpolation_matrix(
            self.hr_shape[1],
            self.lr_shape[1],
            device=self.device,
            dtype=self.dtype,
        )
        if self.mode == "mtf_bicubic":
            base_kernel = _nyquist_filter(
                self.mtf_gnyq,
                self.ratio,
                self.mtf_kernel_size,
            )
            self.base_kernel = torch.from_numpy(base_kernel).to(
                device=self.device,
                dtype=self.dtype,
            )[None, None, ...]
        else:
            self.base_kernel = None

    def _kernel(self, channels: int, value: torch.Tensor) -> torch.Tensor:
        if self.base_kernel is None:
            raise RuntimeError("The bicubic-only operator has no MTF kernel")
        return self.base_kernel.to(device=value.device, dtype=value.dtype).expand(
            int(channels),
            1,
            -1,
            -1,
        )

    def _mtf_filter(self, value: torch.Tensor) -> torch.Tensor:
        if self.mode != "mtf_bicubic":
            return value
        if value.ndim != 4:
            raise ValueError("MTF filtering expects a BCHW tensor")
        channels = int(value.shape[1])
        kernel = self._kernel(channels, value)
        padding = int(kernel.shape[-1] // 2)
        return _deterministic_replicate_depthwise_filter(
            value,
            kernel,
            padding,
        )

    def forward_chw(self, value: torch.Tensor) -> torch.Tensor:
        """Apply the exact known forward operator to BCHW or CHW data."""
        squeeze_batch = value.ndim == 3
        tensor = value.unsqueeze(0) if squeeze_batch else value
        if tensor.ndim != 4:
            raise ValueError("Downsampling expects CHW or BCHW data")
        if tuple(int(v) for v in tensor.shape[-2:]) != self.hr_shape:
            raise ValueError(
                f"Expected HR shape {self.hr_shape}, got {tuple(tensor.shape[-2:])}"
            )
        filtered = self._mtf_filter(tensor)
        downsampled = _deterministic_bicubic_resize(
            filtered,
            self.lr_shape,
            self.downsample_height_matrix,
            self.downsample_width_matrix,
        )
        return downsampled.squeeze(0) if squeeze_batch else downsampled

    def forward_hwc(self, value: torch.Tensor) -> torch.Tensor:
        if value.ndim != 3:
            raise ValueError("HWC downsampling expects a three-dimensional tensor")
        chw = value.permute(2, 0, 1).unsqueeze(0)
        return self.forward_chw(chw).squeeze(0).permute(1, 2, 0)

    def upsample_chw(
        self,
        value: torch.Tensor,
        *,
        mode: str = "bicubic",
    ) -> torch.Tensor:
        squeeze_batch = value.ndim == 3
        tensor = value.unsqueeze(0) if squeeze_batch else value
        if tensor.ndim != 4:
            raise ValueError("Upsampling expects CHW or BCHW data")
        if tuple(int(v) for v in tensor.shape[-2:]) != self.lr_shape:
            raise ValueError(
                f"Expected LR shape {self.lr_shape}, got {tuple(tensor.shape[-2:])}"
            )
        if mode == "nearest":
            upsampled = F.interpolate(tensor, size=self.hr_shape, mode="nearest")
        elif mode == "bicubic":
            upsampled = F.interpolate(
                tensor,
                size=self.hr_shape,
                mode="bicubic",
                align_corners=True,
            )
        else:
            raise ValueError("Upsampling mode must be 'nearest' or 'bicubic'")
        return upsampled.squeeze(0) if squeeze_batch else upsampled

    def upsample_hwc(self, value: torch.Tensor, *, mode: str = "bicubic") -> torch.Tensor:
        if value.ndim != 3:
            raise ValueError("HWC upsampling expects a three-dimensional tensor")
        chw = value.permute(2, 0, 1).unsqueeze(0)
        return self.upsample_chw(chw, mode=mode).squeeze(0).permute(1, 2, 0)

    def _bicubic_adjoint(self, residual: torch.Tensor) -> torch.Tensor:
        height_weights = self.downsample_height_matrix.to(
            device=residual.device,
            dtype=residual.dtype,
        )
        width_weights = self.downsample_width_matrix.to(
            device=residual.device,
            dtype=residual.dtype,
        )
        height_adjoint = torch.einsum(
            "oh,bcop->bchp",
            height_weights,
            residual,
        )
        return torch.einsum(
            "pw,bchp->bchw",
            width_weights,
            height_adjoint,
        )

    def _mtf_adjoint(self, filtered_gradient: torch.Tensor) -> torch.Tensor:
        if self.mode != "mtf_bicubic":
            return filtered_gradient
        channels = int(filtered_gradient.shape[1])
        kernel = self._kernel(channels, filtered_gradient)
        padding = int(kernel.shape[-1] // 2)
        padded_gradient = F.conv_transpose2d(
            filtered_gradient,
            kernel,
            groups=channels,
        )
        return _fold_replicate_padding_adjoint(
            padded_gradient,
            self.hr_shape[0],
            self.hr_shape[1],
            padding,
        )

    def backproject_chw(self, residual: torch.Tensor) -> torch.Tensor:
        """Apply the exact deterministic adjoint of the known downsampler."""
        squeeze_batch = residual.ndim == 3
        tensor = residual.unsqueeze(0) if squeeze_batch else residual
        if tensor.ndim != 4:
            raise ValueError("Backprojection expects CHW or BCHW data")
        if tuple(int(v) for v in tensor.shape[-2:]) != self.lr_shape:
            raise ValueError(
                f"Expected LR shape {self.lr_shape}, got {tuple(tensor.shape[-2:])}"
            )
        bicubic_adjoint = self._bicubic_adjoint(tensor)
        projected = self._mtf_adjoint(bicubic_adjoint)
        return projected.squeeze(0) if squeeze_batch else projected

    def backproject_hwc(self, residual: torch.Tensor) -> torch.Tensor:
        if residual.ndim != 3:
            raise ValueError("HWC backprojection expects a three-dimensional tensor")
        chw = residual.permute(2, 0, 1).unsqueeze(0)
        return self.backproject_chw(chw).squeeze(0).permute(1, 2, 0)

    def downsample_pan(self, pan_hw: torch.Tensor) -> torch.Tensor:
        if pan_hw.ndim != 2:
            raise ValueError("PAN downsampling expects an HW tensor")
        return self.forward_chw(pan_hw.unsqueeze(0).unsqueeze(0))[0, 0]


def _deterministic_subsample_rows(
    matrix: torch.Tensor,
    target: torch.Tensor,
    max_points: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    point_count = int(matrix.shape[0])
    max_points = max(int(max_points), 1)
    if point_count <= max_points:
        return matrix, target
    indices = (
        torch.linspace(
            0,
            point_count - 1,
            max_points,
            device=matrix.device,
        )
        .round()
        .long()
        .unique(sorted=True)
    )
    return matrix.index_select(0, indices), target.index_select(0, indices)


def _inverse_softplus(value: float) -> float:
    positive = max(float(value), 1e-6)
    if positive > 20.0:
        return positive
    return math.log(math.expm1(positive))


def estimate_blind_pan_response(
    lrms_hwc: torch.Tensor,
    low_resolution_pan: torch.Tensor,
    *,
    steps: int = 120,
    learning_rate: float = 0.05,
    smoothness_weight: float = 1e-3,
    max_points: int = 65536,
) -> dict[str, Any]:
    """Robustly initialize an unknown PAN response from observed low-res data.

    The estimator uses no SRF table, clean LRMS, or ground truth.  It fits a
    non-negative simplex response together with a scalar gain and offset using a
    Cauchy-like iteratively reweighted residual objective.
    """
    if lrms_hwc.ndim != 3:
        raise ValueError("Blind PAN response initialization expects LRMS in HWC")
    if low_resolution_pan.ndim != 2:
        raise ValueError("Blind PAN response initialization expects PAN in HW")
    if tuple(lrms_hwc.shape[:2]) != tuple(low_resolution_pan.shape):
        raise ValueError("Low-resolution PAN and LRMS must share spatial shape")
    channels = int(lrms_hwc.shape[-1])
    matrix = lrms_hwc.reshape(-1, channels).detach().float()
    target = low_resolution_pan.reshape(-1).detach().float()
    finite = torch.isfinite(target) & torch.all(torch.isfinite(matrix), dim=1)
    matrix = matrix[finite]
    target = target[finite]
    if int(matrix.shape[0]) < 8:
        raise ValueError("Too few finite samples to initialize the PAN response")
    matrix, target = _deterministic_subsample_rows(matrix, target, max_points)

    logits = torch.zeros(channels, device=matrix.device, requires_grad=True)
    with torch.no_grad():
        uniform_prediction = torch.mean(matrix, dim=1)
        centered_prediction = uniform_prediction - torch.median(
            uniform_prediction
        )
        centered_target = target - torch.median(target)
        covariance_gain = torch.sum(
            centered_prediction * centered_target
        ) / torch.sum(torch.square(centered_prediction)).clamp_min(1e-8)
        prediction_mad = torch.median(torch.abs(centered_prediction))
        target_mad = torch.median(torch.abs(centered_target))
        mad_gain = target_mad / prediction_mad.clamp_min(1e-8)
        initial_gain = torch.where(
            torch.logical_and(
                torch.isfinite(covariance_gain),
                covariance_gain > 1e-6,
            ),
            covariance_gain,
            mad_gain,
        ).clamp(min=1e-3, max=1e6)
        initial_bias = torch.median(
            target - initial_gain * uniform_prediction
        )
    gain_raw = torch.tensor(
        _inverse_softplus(float(initial_gain.cpu().item())),
        device=matrix.device,
        requires_grad=True,
    )
    bias = initial_bias.detach().clone().requires_grad_(True)
    optimizer = torch.optim.Adam(
        [logits, gain_raw, bias],
        lr=float(learning_rate),
    )
    final_loss = 0.0
    for _ in range(max(int(steps), 0)):
        optimizer.zero_grad(set_to_none=True)
        response = torch.softmax(logits, dim=0)
        gain = F.softplus(gain_raw).clamp_min(1e-6)
        prediction = gain * matrix.mv(response) + bias
        residual = prediction - target
        with torch.no_grad():
            residual_center = torch.median(residual)
            mad = torch.median(torch.abs(residual - residual_center))
            robust_scale = (1.4826 * mad).clamp_min(1e-4)
            standardized = (residual - residual_center) / (3.0 * robust_scale)
            site_weight = torch.reciprocal(1.0 + torch.square(standardized))
        data_loss = torch.sum(
            site_weight * torch.square(residual)
        ) / site_weight.sum().clamp_min(1.0)
        if channels >= 3:
            response_curvature = (
                response[2:]
                - 2.0 * response[1:-1]
                + response[:-2]
            )
            smoothness_loss = torch.mean(torch.square(response_curvature))
        else:
            smoothness_loss = torch.sum(response) * 0.0
        loss = data_loss + float(smoothness_weight) * smoothness_loss
        loss.backward()
        optimizer.step()
        final_loss = float(loss.detach().cpu().item())

    with torch.no_grad():
        response = torch.softmax(logits, dim=0).detach()
        gain = F.softplus(gain_raw).clamp_min(1e-6).detach()
        offset = bias.detach()
        prediction = gain * matrix.mv(response) + offset
        residual = prediction - target
        residual_center = torch.median(residual)
        mad = torch.median(torch.abs(residual - residual_center))
        robust_scale = (1.4826 * mad).clamp_min(1e-4)
        standardized = (residual - residual_center) / (3.0 * robust_scale)
        site_weight = torch.reciprocal(1.0 + torch.square(standardized))
        final_data_loss = torch.sum(
            site_weight * torch.square(residual)
        ) / site_weight.sum().clamp_min(1.0)
        if channels >= 3:
            response_curvature = (
                response[2:] - 2.0 * response[1:-1] + response[:-2]
            )
            final_smoothness_loss = torch.mean(
                torch.square(response_curvature)
            )
        else:
            final_smoothness_loss = torch.sum(response) * 0.0
        final_loss = final_data_loss + float(smoothness_weight) * (
            final_smoothness_loss
        )
        rmse = torch.sqrt(torch.mean(torch.square(residual)))
        mae = torch.mean(torch.abs(residual))
    return {
        "response": response,
        "gain": gain,
        "bias": offset,
        "loss": float(final_loss.cpu().item()),
        "rmse": float(rmse.cpu().item()),
        "mae": float(mae.cpu().item()),
        "sample_count": int(matrix.shape[0]),
        "underdetermined": bool(int(matrix.shape[0]) < channels),
    }


def vem_clean_observation(
    observation_hwc: torch.Tensor,
    vem_result: dict[str, Any] | None,
) -> torch.Tensor:
    """Return the posterior mean after subtracting sparse corruption."""
    if vem_result is None:
        return observation_hwc.detach()
    sparse_mean = vem_result.get("state", {}).get(
        "sparse_marginal_mean"
    )
    if sparse_mean is None:
        return observation_hwc.detach()
    return (observation_hwc - sparse_mean.to(observation_hwc.device)).detach()


def normalized_precision_weights(
    precision: torch.Tensor | None,
    reliability: torch.Tensor | None,
    *,
    quantile: float = 0.95,
    maximum: float = 8.0,
) -> torch.Tensor | None:
    """Convert posterior information into a stable LR likelihood weight map.

    ``observation_precision`` from the two-state posterior already contains
    its sparse-site reliability gate.  Applying the exported relative
    reliability a second time would double-count the same latent evidence.
    Reliability is therefore used only when a precision field is unavailable.
    """
    if precision is None and reliability is None:
        return None
    if precision is None:
        return reliability.detach().clamp(0.0, 1.0)
    weights = precision.detach().clamp_min(0.0)
    positive = weights[weights > 0]
    if positive.numel() > 16:
        cap = torch.quantile(positive.reshape(-1), float(quantile))
        weights = torch.minimum(weights, cap)
        positive = weights[weights > 0]
    if positive.numel() > 0:
        scale = torch.median(positive).clamp_min(1e-12)
        weights = weights / scale
    weights = weights.clamp(0.0, float(maximum))
    return weights.detach()


@torch.no_grad()
def iterative_backprojection_update(
    reconstruction_hwc: torch.Tensor,
    target_lr_hwc: torch.Tensor,
    weight_lr_hwc: torch.Tensor | None,
    downsampler: KnownDownsamplingOperator,
    *,
    step_size: float,
    eps: float = 1e-4,
    maximum_backtracks: int = 6,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Apply one safeguarded reliability-weighted consistency update.

    The correction uses the exact deterministic adjoint of the declared
    forward operator.  Because diagonal normalization and clipping make the
    resulting update nonlinear, a detached backtracking check accepts only a
    step that does not increase the same weighted LRMS objective used to
    construct the correction.  This requires no clean data or ground truth.
    """
    prediction_lr = downsampler.forward_hwc(reconstruction_hwc)
    residual_lr = target_lr_hwc - prediction_lr
    if weight_lr_hwc is None:
        weight = torch.ones_like(residual_lr)
    else:
        weight = weight_lr_hwc.detach().to(
            device=residual_lr.device,
            dtype=residual_lr.dtype,
        ).clamp_min(0.0)
    weighted_residual = weight * residual_lr
    numerator = downsampler.backproject_hwc(weighted_residual)
    denominator = downsampler.backproject_hwc(weight).abs().clamp_min(float(eps))
    correction = numerator / denominator
    weight_sum = weight.sum().clamp_min(1.0)
    loss_before = torch.sum(weight * torch.square(residual_lr)) / weight_sum
    accepted_step = max(float(step_size), 0.0)
    updated = reconstruction_hwc
    loss_after = loss_before
    backtrack_count = 0
    for attempt in range(max(int(maximum_backtracks), 0) + 1):
        candidate = (
            reconstruction_hwc + accepted_step * correction
        ).clamp(0.0, 1.0)
        candidate_residual = (
            target_lr_hwc - downsampler.forward_hwc(candidate)
        )
        candidate_loss = torch.sum(
            weight * torch.square(candidate_residual)
        ) / weight_sum
        if bool((candidate_loss <= loss_before + 1e-12).item()):
            updated = candidate
            loss_after = candidate_loss
            break
        backtrack_count = int(attempt) + 1
        accepted_step *= 0.5
    else:
        accepted_step = 0.0
        updated = reconstruction_hwc
        loss_after = loss_before
    stats = {
        "pansharpen_lr_residual_rmse_before": float(
            torch.sqrt(torch.mean(torch.square(residual_lr))).cpu().item()
        ),
        "pansharpen_lr_residual_mae_before": float(
            torch.mean(torch.abs(residual_lr)).cpu().item()
        ),
        "pansharpen_backprojection_correction_rms": float(
            torch.sqrt(torch.mean(torch.square(correction))).cpu().item()
        ),
        "pansharpen_backprojection_requested_step_size": float(step_size),
        "pansharpen_backprojection_step_size": float(accepted_step),
        "pansharpen_backprojection_backtrack_count": float(
            backtrack_count
        ),
        "pansharpen_lr_weighted_loss_before": float(
            loss_before.cpu().item()
        ),
        "pansharpen_lr_weighted_loss_after": float(
            loss_after.cpu().item()
        ),
    }
    return updated.detach(), stats


def gradient_components(image_hw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return first-order horizontal and vertical finite differences."""
    if image_hw.ndim != 2:
        raise ValueError("Image gradients expect an HW tensor")
    horizontal = image_hw[:, 1:] - image_hw[:, :-1]
    vertical = image_hw[1:, :] - image_hw[:-1, :]
    return horizontal, vertical


@torch.no_grad()
def robust_pan_loss_scales(
    pan_hw: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return robust radiometric scales for PAN intensity and gradients.

    The observation is kept in its native radiometry.  Dividing residuals by
    these detached scales makes fixed PAN loss weights comparable for
    normalized imagery and integer-valued sensor products.
    """
    if pan_hw.ndim != 2:
        raise ValueError("PAN loss-scale estimation expects an HW tensor")
    values = pan_hw.detach().reshape(-1)
    center = torch.median(values)
    absolute_centered = torch.abs(values - center)
    intensity_mad = 1.4826 * torch.median(absolute_centered)
    intensity_range = torch.quantile(values, 0.95) - torch.quantile(
        values,
        0.05,
    )
    magnitude = torch.maximum(
        torch.quantile(torch.abs(values), 0.95),
        torch.ones((), device=values.device, dtype=values.dtype),
    )
    intensity_floor = (
        100.0 * torch.finfo(values.dtype).eps * magnitude
    )
    intensity_scale = torch.maximum(
        intensity_mad,
        0.25 * intensity_range,
    ).clamp_min(intensity_floor)

    horizontal, vertical = gradient_components(pan_hw.detach())
    gradients = torch.cat(
        (horizontal.reshape(-1), vertical.reshape(-1)),
        dim=0,
    )
    gradient_center = torch.median(gradients)
    gradient_mad = 1.4826 * torch.median(
        torch.abs(gradients - gradient_center)
    )
    gradient_tail = torch.quantile(torch.abs(gradients), 0.90)
    gradient_floor = (
        100.0
        * torch.finfo(values.dtype).eps
        * torch.maximum(
            intensity_scale,
            torch.ones((), device=values.device, dtype=values.dtype),
        )
    )
    gradient_scale = torch.maximum(
        gradient_mad,
        0.25 * gradient_tail,
    ).clamp_min(gradient_floor)
    return intensity_scale.detach(), gradient_scale.detach()
