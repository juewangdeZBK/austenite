import torch
import torch.nn as nn


class DownBlock(nn.Module):
    def __init__(self, in_ch, out_ch, use_bn=True):
        super().__init__()
        layers = [nn.Conv2d(in_ch, out_ch, 4, 2, 1, bias=False)]
        if use_bn:
            layers.append(nn.BatchNorm2d(out_ch))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class UpBlock(nn.Module):
    def __init__(self, in_ch, out_ch, use_dropout=False):
        super().__init__()
        layers = [
            nn.ConvTranspose2d(in_ch, out_ch, 4, 2, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        ]
        if use_dropout:
            layers.append(nn.Dropout(0.5))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class UNetGenerator(nn.Module):
    def __init__(self, in_channels=3, out_channels=1, features=64, image_size=256):
        super().__init__()

        self.d1 = nn.Sequential(
            nn.Conv2d(in_channels, features, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.d2 = DownBlock(features, features * 2)
        self.d3 = DownBlock(features * 2, features * 4)
        self.d4 = DownBlock(features * 4, features * 8)
        self.d5 = DownBlock(features * 8, features * 8)
        self.d6 = DownBlock(features * 8, features * 8)
        self.d7 = DownBlock(features * 8, features * 8)
        self.d8 = nn.Sequential(
            nn.Conv2d(features * 8, features * 8, 4, 2, 1),
            nn.ReLU(inplace=True)
        )


        self.u1 = UpBlock(features * 8, features * 8, use_dropout=True)
        self.u2 = UpBlock(features * 16, features * 8, use_dropout=True)
        self.u3 = UpBlock(features * 16, features * 8, use_dropout=True)
        self.u4 = UpBlock(features * 16, features * 8)
        self.u5 = UpBlock(features * 16, features * 4)
        self.u6 = UpBlock(features * 8, features * 2)
        self.u7 = UpBlock(features * 4, features)


        self.final = nn.Sequential(
            nn.ConvTranspose2d(features * 2, out_channels, 4, 2, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        d1 = self.d1(x)
        d2 = self.d2(d1)
        d3 = self.d3(d2)
        d4 = self.d4(d3)
        d5 = self.d5(d4)
        d6 = self.d6(d5)
        d7 = self.d7(d6)
        d8 = self.d8(d7)

        u1 = self.u1(d8)
        u2 = self.u2(torch.cat([u1, d7], 1))
        u3 = self.u3(torch.cat([u2, d6], 1))
        u4 = self.u4(torch.cat([u3, d5], 1))
        u5 = self.u5(torch.cat([u4, d4], 1))
        u6 = self.u6(torch.cat([u5, d3], 1))
        u7 = self.u7(torch.cat([u6, d2], 1))
        return self.final(torch.cat([u7, d1], 1))


class Discriminator(nn.Module):
    def __init__(self, in_channels_x=3, in_channels_y=1, features=64):
        super().__init__()
        in_channels = in_channels_x + in_channels_y

        self.model = nn.Sequential(
            nn.Conv2d(in_channels, features, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(features, features * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(features * 2),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(features * 2, features * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(features * 4),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(features * 4, features * 8, 4, 1, 1, bias=False),
            nn.BatchNorm2d(features * 8),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(features * 8, 1, 4, 1, 1)
        )

    def forward(self, x, y):
        xy = torch.cat([x, y], dim=1)
        return self.model(xy)


if __name__ == "__main__":
    x = torch.randn(2, 3, 256, 256)
    y = torch.randn(2, 1, 256, 256)

    gen = UNetGenerator(in_channels=3, out_channels=1)
    disc = Discriminator(in_channels_x=3, in_channels_y=1)

    y_fake = gen(x)
    print(f"Generator output: {y_fake.shape}, range: [{y_fake.min():.3f}, {y_fake.max():.3f}]")

    d_out = disc(x, y_fake)
    print(f"Discriminator output: {d_out.shape}")
