from torch import nn


def branch(channels, kernels, strides):
    layers = []
    for ci, co, kernel, stride in zip(channels[:-1], channels[1:], kernels, strides):
        layers.extend((nn.Conv2d(ci, co, kernel, stride), nn.ReLU()))
    return nn.Sequential(*layers)


class Dave2(nn.Module):
    def __init__(self, wide_head=False, conv_head=False, aig_conv_head=False):
        super().__init__()
        self.features = branch([3, 24, 36, 48, 64, 64], [5, 5, 5, 3, 3], [2, 2, 2, 1, 1])
        if aig_conv_head:
            # 18 -> 16 -> 14 -> 8 -> 2 -> 1; every kernel fits the 7x7 NPU limit.
            self.head = nn.Sequential(
                nn.Conv2d(64, 32, (1, 3)), nn.ReLU(),
                nn.Conv2d(32, 16, (1, 3)), nn.ReLU(),
                nn.Conv2d(16, 8, (1, 7)), nn.ReLU(),
                nn.Conv2d(8, 4, (1, 7)), nn.ReLU(),
                nn.Conv2d(4, 1, (1, 2)), nn.Flatten(1),
            )
        elif conv_head:
            # 64 x 1 x 18 -> 32 x 1 x 16 -> 16 x 1 x 14 -> 1 x 1 x 1.
            # The last full-width kernel retains lateral position information.
            self.head = nn.Sequential(
                nn.Conv2d(64, 32, (1, 3)), nn.ReLU(),
                nn.Conv2d(32, 16, (1, 3)), nn.ReLU(),
                nn.Conv2d(16, 1, (1, 14)), nn.Flatten(1),
            )
        else:
            channels = [1152, 1164, 100, 50, 10, 1] if wide_head else [1152, 100, 50, 10, 1]
            layers = [nn.Flatten()]
            for ci, co in zip(channels[:-1], channels[1:]):
                layers.append(nn.Linear(ci, co))
                if co != 1:
                    layers.append(nn.ReLU())
            self.head = nn.Sequential(*layers)

    def forward(self, x):
        return self.head(self.features(x))


def make_model(mode):
    if mode not in {"roi", "speed", "speed_fconv", "speed_fconv_aig"}:
        raise ValueError(f"Unknown model: {mode}")
    return Dave2(wide_head=mode == "roi", conv_head=mode == "speed_fconv",
                 aig_conv_head=mode == "speed_fconv_aig")
