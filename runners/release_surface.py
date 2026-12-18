"""Authoritative constants for the VITTA multi-operator release."""

import hashlib


VITTA_VERSION = (
    "vitta-two-state-trajectory-tucker-spectral-proximal-bandmiss-"
    "blind-noisy-pansharpening-v15.6-paper-dct-terminal-exact-bridge"
)
MAX_LOGGER_NAME_LENGTH = 180

# Every dataset uses this computational surface. Dataset configuration may tune
# numeric hyperparameters, ranks, and sampling budgets without selecting a
# different observation model or execution branch.
STRICT_RELIABILITY_POWER_ETA = 0.0
STRICT_CLEAN_PRIOR = 0.94
STRICT_MIXTURE_PRIOR_STRENGTH = 64.0
STRICT_CLEAN_COMPONENT_SIGMA = 0.03
STRICT_SPARSE_COMPONENT_SIGMA = 0.45
STRICT_SPARSE_STUDENT_NU = 4.0
STRICT_CLEAN_VARIANCE_PRIOR_STRENGTH = 0.0
STRICT_RESIDUAL_REFERENCE = "diffusion_prefit"


def bounded_logger_name(logger_name, max_length=MAX_LOGGER_NAME_LENGTH):
    if len(logger_name) <= max_length:
        return logger_name
    digest = hashlib.sha256(logger_name.encode("utf-8")).hexdigest()[:16]
    suffix = f"_hash_{digest}"
    prefix_length = int(max_length) - len(suffix)
    if prefix_length < 1:
        raise ValueError("max_length is too small for the logger-name hash suffix")
    return f"{logger_name[:prefix_length]}{suffix}"
