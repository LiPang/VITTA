import numpy as np
import torch


def spatial_noise_input(batch, channels, height, width):
    """Return the seeded uniform skip-network input used by VITTA."""
    shape = (
        int(batch),
        int(channels),
        int(height),
        int(width),
    )
    values = np.random.uniform(-0.5, 0.5, size=shape).astype(
        np.float32
    )
    return torch.from_numpy(values)
