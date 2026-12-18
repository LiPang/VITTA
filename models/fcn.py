import torch.nn as nn


def fcn(
    num_input_channels=200,
    num_output_channels=1,
    num_hidden=(300, 500, 800, 1000, 800, 500, 300),
):
    """Build the spectral multilayer perceptron used by native VS2M."""
    layers = [nn.Linear(num_input_channels, num_hidden[0], bias=True), nn.ReLU6()]
    for input_width, output_width in zip(num_hidden[:-1], num_hidden[1:]):
        layers.extend([nn.Linear(input_width, output_width, bias=True), nn.ReLU()])
    layers.append(nn.Linear(num_hidden[-1], num_output_channels))
    return nn.Sequential(*layers)
