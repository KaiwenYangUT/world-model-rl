"""PPO feature extractor for the optional DoorKey encoder ablation."""

from stable_baselines3.common.torch_layers import NatureCNN
from torch import nn


class _ResidualConv(nn.Module):
    def __init__(self, conv: nn.Conv2d):
        super().__init__()
        self.conv = conv

    def forward(self, features):
        # NatureCNN's last convolution is unpadded 3×3, so crop the skip to its output.
        return self.conv(features) + features[..., 1:-1, 1:-1]


class ResidualNatureCNN(NatureCNN):
    """Add a parameter-free skip around NatureCNN's last convolution."""

    def __init__(self, observation_space, features_dim=512, normalized_image=False):
        super().__init__(observation_space, features_dim, normalized_image)
        conv = self.cnn[-3]
        if (not isinstance(conv, nn.Conv2d) or conv.kernel_size != (3, 3)
                or conv.stride != (1, 1) or conv.padding != (0, 0)
                or conv.in_channels != conv.out_channels):
            raise RuntimeError("ResidualNatureCNN expects SB3 NatureCNN's unpadded final convolution")
        self.cnn[-3] = _ResidualConv(conv)
