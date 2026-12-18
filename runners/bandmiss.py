"""Utilities for known-band-missing hyperspectral observations.

The public sampler keeps the original CHW data convention.  A band mask uses
one Boolean value per *full-resolution* spectral band: ``True`` means that the
band is physically observed and ``False`` means that the complete band is
missing.  Full-cube and compact observed-only inputs are both supported.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class BandMissingObservation:
    """Normalized representation of a noisy known-band-missing observation."""

    observation_chw: np.ndarray
    initial_reconstruction_chw: np.ndarray
    observed_band_mask: np.ndarray
    input_was_compact: bool


def _binary_mask_values(mask: np.ndarray) -> np.ndarray:
    values = np.asarray(mask)
    if not np.all(np.isfinite(values)):
        raise ValueError("Band mask contains NaN or infinite values")
    if values.dtype == np.bool_:
        return values.copy()
    rounded = np.rint(values)
    if not np.allclose(values, rounded, atol=1e-6, rtol=0.0):
        raise ValueError("Band mask must contain only binary 0/1 values")
    if not np.all(np.logical_or(rounded == 0, rounded == 1)):
        raise ValueError("Band mask must contain only binary 0/1 values")
    return rounded.astype(bool, copy=False)


def _collapse_constant_band_axis(
    mask: np.ndarray,
    *,
    band_axis: int,
) -> np.ndarray:
    moved = np.moveaxis(mask, band_axis, 0)
    flattened = moved.reshape(moved.shape[0], -1)
    first = flattened[:, :1]
    if not np.all(flattened == first):
        raise ValueError(
            "The supplied mask is not a band-missing mask: every spatial "
            "location in a band must share the same observed/missing value"
        )
    return first[:, 0]


def _constant_band_axis_values(
    mask: np.ndarray,
    *,
    band_axis: int,
) -> Optional[np.ndarray]:
    moved = np.moveaxis(mask, band_axis, 0)
    flattened = moved.reshape(moved.shape[0], -1)
    first = flattened[:, :1]
    if np.all(flattened == first):
        return first[:, 0]
    return None


def infer_mask_channel_count(
    mask: np.ndarray,
    *,
    spatial_shape: Optional[Tuple[int, int]] = None,
) -> int:
    """Infer the full spectral size from a vector or bandwise-constant mask."""

    values = np.asarray(mask)
    squeezed = np.squeeze(values)
    if squeezed.ndim == 1:
        return int(squeezed.shape[0])
    if values.ndim == 2 and 1 in values.shape:
        return int(values.size)
    if values.ndim != 3:
        raise ValueError(
            "Band mask must be a C-vector, row/column vector, CHW cube, or "
            "HWC cube"
        )
    if spatial_shape is not None:
        height, width = (int(spatial_shape[0]), int(spatial_shape[1]))
        if tuple(values.shape[1:]) == (height, width):
            return int(values.shape[0])
        if tuple(values.shape[:2]) == (height, width):
            return int(values.shape[2])
    non_singleton = [size for size in values.shape if size != 1]
    if len(non_singleton) == 1:
        return int(non_singleton[0])
    raise ValueError(
        "Cannot infer the spectral axis of the band mask. Supply a 1-D mask "
        "with one entry per band of the full spectral cube."
    )


def normalize_observed_band_mask(
    mask: np.ndarray,
    *,
    channel_count: int,
    spatial_shape: Tuple[int, int],
    convention: str = "observed_one",
) -> np.ndarray:
    """Convert a supported mask representation to a Boolean observed vector."""

    values = np.asarray(mask)
    binary = _binary_mask_values(values)
    height, width = (int(spatial_shape[0]), int(spatial_shape[1]))
    channels = int(channel_count)

    squeezed = np.squeeze(binary)
    if squeezed.ndim == 1 and int(squeezed.shape[0]) == channels:
        band_values = squeezed.reshape(-1)
    elif binary.ndim == 2 and 1 in binary.shape and int(binary.size) == channels:
        band_values = binary.reshape(-1)
    elif binary.ndim == 3:
        chw_match = tuple(binary.shape) == (channels, height, width)
        hwc_match = tuple(binary.shape) == (height, width, channels)
        compact_chw_match = tuple(binary.shape) == (channels, 1, 1)
        compact_hwc_match = tuple(binary.shape) == (1, 1, channels)
        if chw_match and hwc_match:
            candidates = [
                candidate
                for candidate in (
                    _constant_band_axis_values(binary, band_axis=0),
                    _constant_band_axis_values(binary, band_axis=2),
                )
                if candidate is not None
            ]
            if len(candidates) == 1:
                band_values = candidates[0]
            elif len(candidates) == 2 and np.array_equal(
                candidates[0],
                candidates[1],
            ):
                band_values = candidates[0]
            else:
                raise ValueError(
                    "Ambiguous C=H=W mask layout. Supply a 1-D band mask "
                    "or a Cx1/1xC vector."
                )
        elif chw_match or compact_chw_match:
            band_values = _collapse_constant_band_axis(binary, band_axis=0)
        elif hwc_match or compact_hwc_match:
            band_values = _collapse_constant_band_axis(binary, band_axis=2)
        else:
            raise ValueError(
                "Band mask shape does not match the full cube. Expected one "
                f"of {(channels,)}, {(channels, height, width)}, or "
                f"{(height, width, channels)}; got {tuple(binary.shape)}"
            )
    else:
        raise ValueError(
            "Band mask must be a C-vector, row/column vector, CHW cube, or "
            "HWC cube"
        )

    if convention == "observed_one":
        observed = band_values.astype(bool, copy=True)
    elif convention == "missing_one":
        observed = np.logical_not(band_values)
    else:
        raise ValueError(
            "mask convention must be 'observed_one' or 'missing_one'"
        )

    observed_count = int(np.count_nonzero(observed))
    if observed_count <= 0:
        raise ValueError("Band-missing restoration requires at least one observed band")
    if observed_count >= channels:
        raise ValueError(
            "Band-missing restoration requires at least one missing band; use "
            "--operator denoising for a fully observed cube"
        )
    return observed


def observed_mask_from_missing_indices(
    channel_count: int,
    missing_indices: Sequence[int],
) -> np.ndarray:
    observed = np.ones((int(channel_count),), dtype=bool)
    missing = np.asarray(missing_indices, dtype=np.int64).reshape(-1)
    if missing.size:
        if int(missing.min()) < 0 or int(missing.max()) >= int(channel_count):
            raise ValueError("Missing-band index lies outside the full spectral range")
        observed[missing] = False
    if bool(np.all(observed)):
        raise ValueError("At least one missing band must be specified")
    if not bool(np.any(observed)):
        raise ValueError("At least one observed band is required")
    return observed


def expand_observation_to_full_cube(
    inputs_chw: np.ndarray,
    observed_band_mask: np.ndarray,
) -> Tuple[np.ndarray, bool]:
    """Expand compact C_obs x H x W data into the full C x H x W cube."""

    inputs = np.asarray(inputs_chw, dtype=np.float32)
    if inputs.ndim != 3:
        raise ValueError(f"Expected inputs with CHW shape, got {inputs.shape}")
    observed = np.asarray(observed_band_mask, dtype=bool).reshape(-1)
    full_channels = int(observed.shape[0])
    observed_count = int(np.count_nonzero(observed))
    input_channels, height, width = (int(v) for v in inputs.shape)

    if input_channels == full_channels:
        full = inputs.copy()
        compact = False
    elif input_channels == observed_count:
        full = np.zeros((full_channels, height, width), dtype=np.float32)
        full[observed] = inputs
        compact = True
    else:
        raise ValueError(
            "For bandmiss, inputs must contain either all full bands or only "
            f"the {observed_count} observed bands. Got {input_channels} input "
            f"bands for a {full_channels}-band mask."
        )

    observed_values = full[observed]
    if not np.all(np.isfinite(observed_values)):
        raise ValueError("Observed bands contain NaN or infinite values")
    # Missing placeholders are not measurements and may legitimately be NaN.
    full[np.logical_not(observed)] = 0.0
    return full, compact


def fill_missing_bands(
    observation_chw: np.ndarray,
    observed_band_mask: np.ndarray,
) -> np.ndarray:
    """Construct a deterministic full-cube initialization for VS2M."""

    observation = np.asarray(observation_chw, dtype=np.float32)
    observed = np.asarray(observed_band_mask, dtype=bool).reshape(-1)
    if observation.ndim != 3 or observation.shape[0] != observed.shape[0]:
        raise ValueError("Observation and observed-band mask have incompatible shapes")

    filled = observation.copy()
    missing_indices = np.flatnonzero(~observed)

    observed_indices = np.flatnonzero(observed)
    for index in missing_indices:
        insertion = int(np.searchsorted(observed_indices, index))
        left = observed_indices[insertion - 1] if insertion > 0 else None
        right = (
            observed_indices[insertion]
            if insertion < int(observed_indices.size)
            else None
        )
        if left is None:
            filled[index] = observation[int(right)]
        elif right is None:
            filled[index] = observation[int(left)]
        else:
            weight = float(index - left) / float(right - left)
            filled[index] = (
                (1.0 - weight) * observation[int(left)]
                + weight * observation[int(right)]
            )
    return filled


def build_band_missing_observation(
    inputs_chw: np.ndarray,
    observed_band_mask: np.ndarray,
) -> BandMissingObservation:
    full_observation, compact = expand_observation_to_full_cube(
        inputs_chw,
        observed_band_mask,
    )
    initial = fill_missing_bands(
        full_observation,
        observed_band_mask,
    )
    return BandMissingObservation(
        observation_chw=np.ascontiguousarray(full_observation, dtype=np.float32),
        initial_reconstruction_chw=np.ascontiguousarray(initial, dtype=np.float32),
        observed_band_mask=np.asarray(observed_band_mask, dtype=bool).copy(),
        input_was_compact=bool(compact),
    )
