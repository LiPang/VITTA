import torch
import torch.nn as nn


def append_module(sequence, module):
    sequence.add_module(str(len(sequence) + 1), module)


class Concat(nn.Module):
    """Concatenate skip and deeper branches after a centered crop."""

    def __init__(self, dim, *branches):
        super().__init__()
        self.dim = dim
        for index, branch in enumerate(branches):
            self.add_module(str(index), branch)

    def forward(self, value):
        outputs = [branch(value) for branch in self._modules.values()]
        target_height = min(output.shape[2] for output in outputs)
        target_width = min(output.shape[3] for output in outputs)
        cropped_outputs = []
        for output in outputs:
            height_offset = (output.shape[2] - target_height) // 2
            width_offset = (output.shape[3] - target_width) // 2
            cropped_outputs.append(
                output[
                    :,
                    :,
                    height_offset : height_offset + target_height,
                    width_offset : width_offset + target_width,
                ]
            )
        return torch.cat(cropped_outputs, dim=self.dim)


class DeterministicReflectionPad2d(nn.Module):
    """Reflection padding implemented with deterministic tensor indexing."""

    def __init__(self, padding):
        super().__init__()
        self.padding = int(padding)

    def forward(self, value):
        if self.padding == 0:
            return value
        pad = self.padding
        height = value.shape[2]
        width = value.shape[3]
        if height <= pad or width <= pad:
            raise ValueError(
                f"Reflection padding {pad} requires input larger than "
                f"padding, got {height}x{width}"
            )
        top = value[:, :, 1 : pad + 1, :].flip(2)
        bottom = value[
            :,
            :,
            height - pad - 1 : height - 1,
            :,
        ].flip(2)
        padded_height = torch.cat((top, value, bottom), dim=2)
        left = padded_height[:, :, :, 1 : pad + 1].flip(3)
        right = padded_height[
            :,
            :,
            :,
            width - pad - 1 : width - 1,
        ].flip(3)
        return torch.cat((left, padded_height, right), dim=3)


def reflection_conv(
    input_channels,
    output_channels,
    kernel_size,
    *,
    average_downsample=False,
):
    padding = int((kernel_size - 1) / 2)
    layers = [
        DeterministicReflectionPad2d(padding),
        nn.Conv2d(
            input_channels,
            output_channels,
            kernel_size,
            stride=1,
            padding=0,
            bias=True,
        ),
    ]
    if average_downsample:
        layers.append(nn.AvgPool2d(2, 2))
    return nn.Sequential(*layers)


class ChannelAttention(nn.Module):
    def __init__(self, channel, reduction=16):
        super().__init__()
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.projection = nn.Sequential(
            nn.Conv2d(channel, channel // reduction, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(channel // reduction, channel, 1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, value):
        max_result = torch.amax(value, dim=(2, 3), keepdim=True)
        avg_result = self.avgpool(value)
        return self.sigmoid(
            self.projection(max_result) + self.projection(avg_result)
        )


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(
            2,
            1,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, value):
        max_result = torch.max(value, dim=1, keepdim=True).values
        avg_result = torch.mean(value, dim=1, keepdim=True)
        return self.sigmoid(
            self.conv(torch.cat([max_result, avg_result], dim=1))
        )


class CBAMBlock(nn.Module):
    def __init__(self, channel, reduction=16, kernel_size=49):
        super().__init__()
        self.channel_attention = ChannelAttention(
            channel=channel,
            reduction=reduction,
        )
        self.spatial_attention = SpatialAttention(
            kernel_size=kernel_size
        )

    def forward(self, value):
        output = value * self.channel_attention(value)
        output = output * self.spatial_attention(output)
        return output + value
