"""128x128 RGB DCGAN: noise -> Generator -> images -> Discriminator -> logits."""

import torch
from torch import nn


class Generator(nn.Module):
    def __init__(self, latent_dim=100, features=64):
        super().__init__()
        f = features
        self.net = nn.Sequential(
            # B x latent_dim x 1 x 1 -> B x 16f x 4 x 4
            nn.ConvTranspose2d(latent_dim, 16 * f, 4, 1, 0, bias=False),
            nn.BatchNorm2d(16 * f),
            nn.ReLU(inplace=True),
            # 4 -> 8
            nn.ConvTranspose2d(16 * f, 8 * f, 4, 2, 1, bias=False),
            nn.BatchNorm2d(8 * f),
            nn.ReLU(inplace=True),
            # 8 -> 16
            nn.ConvTranspose2d(8 * f, 4 * f, 4, 2, 1, bias=False),
            nn.BatchNorm2d(4 * f),
            nn.ReLU(inplace=True),
            # 16 -> 32
            nn.ConvTranspose2d(4 * f, 2 * f, 4, 2, 1, bias=False),
            nn.BatchNorm2d(2 * f),
            nn.ReLU(inplace=True),
            # 32 -> 64
            nn.ConvTranspose2d(2 * f, f, 4, 2, 1, bias=False),
            nn.BatchNorm2d(f),
            nn.ReLU(inplace=True),
            # 64 -> 128
            nn.ConvTranspose2d(f, 3, 4, 2, 1, bias=False),
            nn.Tanh(),
        )

    def forward(self, z):
        return self.net(z)


class Discriminator(nn.Module):
    def __init__(self, features=64):
        super().__init__()
        f = features
        self.net = nn.Sequential(
            # 128 -> 64
            nn.Conv2d(3, f, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            # 64 -> 32
            nn.Conv2d(f, 2 * f, 4, 2, 1, bias=False),
            nn.BatchNorm2d(2 * f),
            nn.LeakyReLU(0.2, inplace=True),
            # 32 -> 16
            nn.Conv2d(2 * f, 4 * f, 4, 2, 1, bias=False),
            nn.BatchNorm2d(4 * f),
            nn.LeakyReLU(0.2, inplace=True),
            # 16 -> 8
            nn.Conv2d(4 * f, 8 * f, 4, 2, 1, bias=False),
            nn.BatchNorm2d(8 * f),
            nn.LeakyReLU(0.2, inplace=True),
            # 8 -> 4
            nn.Conv2d(8 * f, 16 * f, 4, 2, 1, bias=False),
            nn.BatchNorm2d(16 * f),
            nn.LeakyReLU(0.2, inplace=True),
            # 4 -> 1; raw logits (no sigmoid)
            nn.Conv2d(16 * f, 1, 4, 1, 0, bias=False),
        )

    def forward(self, x):
        return self.net(x).flatten(1).squeeze(1)


def initialize_weights(m):
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(m.weight, mean=0.0, std=0.02)
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.normal_(m.weight, mean=1.0, std=0.02)
        nn.init.zeros_(m.bias)


def build_models(config):
    if int(config["image_size"]) != 128:
        raise ValueError("This architecture outputs 128x128; image_size must be 128.")
    g = Generator(config["latent_dim"], config["generator_features"])
    d = Discriminator(config["discriminator_features"])
    g.apply(initialize_weights)
    d.apply(initialize_weights)
    return g, d


def sanity_check():
    cfg = {"image_size": 128, "latent_dim": 100,
           "generator_features": 64, "discriminator_features": 64}
    g, d = build_models(cfg)
    with torch.no_grad():
        fake = g(torch.randn(2, 100, 1, 1))
        score = d(fake)
    assert fake.shape == (2, 3, 128, 128), fake.shape
    assert score.shape == (2,), score.shape
    print("128x128 model sanity check passed.")
    print("Generator parameters:", sum(p.numel() for p in g.parameters()))
    print("Discriminator parameters:", sum(p.numel() for p in d.parameters()))


if __name__ == "__main__":
    sanity_check()
