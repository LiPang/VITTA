import torch.nn as nn

from .common import (
    CBAMBlock,
    Concat,
    append_module,
    reflection_conv,
)


def skip(
    num_input_channels,
    num_output_channels,
    num_channels_down,
    num_channels_up,
    num_channels_skip,
    filter_size_down,
    filter_size_up,
    filter_skip_size=1,
):
    """Build the fixed deterministic VS2M spatial-factor U-Net."""
    scale_count = len(num_channels_down)
    if (
        scale_count != len(num_channels_up)
        or scale_count != len(num_channels_skip)
        or scale_count != len(filter_size_down)
        or scale_count != len(filter_size_up)
    ):
        raise ValueError(
            "Skip-net channel and filter lists must have the same length."
        )

    model = nn.Sequential()
    model_tail = model
    input_depth = int(num_input_channels)
    last_scale = scale_count - 1
    for scale_index in range(scale_count):
        deeper = nn.Sequential()
        skip_branch = nn.Sequential()
        if num_channels_skip[scale_index] != 0:
            append_module(model_tail, Concat(1, skip_branch, deeper))
        else:
            append_module(model_tail, deeper)

        merged_channels = num_channels_skip[scale_index]
        if scale_index < last_scale:
            merged_channels += num_channels_up[scale_index + 1]
        else:
            merged_channels += num_channels_down[scale_index]
        append_module(model_tail, nn.BatchNorm2d(merged_channels))
        if scale_count - 5 < scale_index < scale_count - 2:
            append_module(
                model_tail,
                CBAMBlock(channel=merged_channels),
            )

        if num_channels_skip[scale_index] != 0:
            append_module(
                skip_branch,
                reflection_conv(
                    input_depth,
                    num_channels_skip[scale_index],
                    filter_skip_size,
                ),
            )
            append_module(
                skip_branch,
                nn.BatchNorm2d(num_channels_skip[scale_index]),
            )
            append_module(
                skip_branch,
                nn.LeakyReLU(0.2, inplace=True),
            )

        append_module(
            deeper,
            reflection_conv(
                input_depth,
                num_channels_down[scale_index],
                filter_size_down[scale_index],
                average_downsample=True,
            ),
        )
        append_module(
            deeper,
            nn.BatchNorm2d(num_channels_down[scale_index]),
        )
        append_module(deeper, nn.LeakyReLU(0.2, inplace=True))
        append_module(
            deeper,
            reflection_conv(
                num_channels_down[scale_index],
                num_channels_down[scale_index],
                filter_size_down[scale_index],
            ),
        )
        append_module(
            deeper,
            nn.BatchNorm2d(num_channels_down[scale_index]),
        )
        append_module(deeper, nn.LeakyReLU(0.2, inplace=True))

        deeper_tail = nn.Sequential()
        if scale_index == last_scale:
            deeper_output_channels = num_channels_down[scale_index]
        else:
            append_module(deeper, deeper_tail)
            deeper_output_channels = num_channels_up[scale_index + 1]
        append_module(
            deeper,
            nn.Upsample(scale_factor=2, mode="bilinear"),
        )

        append_module(
            model_tail,
            reflection_conv(
                num_channels_skip[scale_index]
                + deeper_output_channels,
                num_channels_up[scale_index],
                filter_size_up[scale_index],
            ),
        )
        append_module(
            model_tail,
            nn.BatchNorm2d(num_channels_up[scale_index]),
        )
        append_module(
            model_tail,
            nn.LeakyReLU(0.2, inplace=True),
        )
        append_module(
            model_tail,
            reflection_conv(
                num_channels_up[scale_index],
                num_channels_up[scale_index],
                1,
            ),
        )
        append_module(
            model_tail,
            nn.BatchNorm2d(num_channels_up[scale_index]),
        )
        append_module(
            model_tail,
            nn.LeakyReLU(0.2, inplace=True),
        )

        input_depth = num_channels_down[scale_index]
        model_tail = deeper_tail

    append_module(
        model,
        reflection_conv(
            num_channels_up[0],
            num_output_channels,
            1,
        ),
    )
    return model
