from torch import nn


def branch(channels, kernels, strides):
    layers = []
    for ci, co, kernel, stride in zip(channels[:-1], channels[1:], kernels, strides):
        layers.extend((nn.Conv2d(ci, co, kernel, stride), nn.ReLU()))
    return nn.Sequential(*layers)


class Dave2(nn.Module):
    def __init__(self, wide_head=False):
        super().__init__()
        self.features = branch([3, 24, 36, 48, 64, 64], [5, 5, 5, 3, 3], [2, 2, 2, 1, 1])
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
    if mode not in {"roi", "speed"}:
        raise ValueError(f"Unknown model: {mode}")
    return Dave2(wide_head=mode == "roi")
