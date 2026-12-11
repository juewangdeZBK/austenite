"""
models.py - U-Net 生成器 + PatchGAN 判别器
✏️ 修改：Generator 最后一层 tanh → sigmoid，输出1通道
"""
import torch
import torch.nn as nn


# ============ U-Net 下采样块 ============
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


# ============ U-Net 上采样块 ============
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


# ============ ✏️ U-Net 生成器（修改）============
class UNetGenerator(nn.Module):
    def __init__(self, in_channels=3, out_channels=1, features=64, image_size=256):
        """
        ✏️ 修改点:
          1. out_channels 默认 1
          2. 最后一层 tanh 改为 sigmoid
        """
        super().__init__()
        # 256 → 128
        self.d1 = nn.Sequential(
            nn.Conv2d(in_channels, features, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.d2 = DownBlock(features, features * 2)  # 128→64
        self.d3 = DownBlock(features * 2, features * 4)  # 64→32
        self.d4 = DownBlock(features * 4, features * 8)  # 32→16
        self.d5 = DownBlock(features * 8, features * 8)  # 16→8
        self.d6 = DownBlock(features * 8, features * 8)  # 8→4
        self.d7 = DownBlock(features * 8, features * 8)  # 4→2
        self.d8 = nn.Sequential(  # 2→1 (bottleneck)
            nn.Conv2d(features * 8, features * 8, 4, 2, 1),
            nn.ReLU(inplace=True)
        )

        # Decoder
        self.u1 = UpBlock(features * 8, features * 8, use_dropout=True)  # 1→2
        self.u2 = UpBlock(features * 16, features * 8, use_dropout=True)  # 2→4
        self.u3 = UpBlock(features * 16, features * 8, use_dropout=True)  # 4→8
        self.u4 = UpBlock(features * 16, features * 8)  # 8→16
        self.u5 = UpBlock(features * 16, features * 4)  # 16→32
        self.u6 = UpBlock(features * 8, features * 2)  # 32→64
        self.u7 = UpBlock(features * 4, features)  # 64→128

        # ✏️ 关键修改：最后一层 tanh → sigmoid
        self.final = nn.Sequential(
            nn.ConvTranspose2d(features * 2, out_channels, 4, 2, 1),
            nn.Sigmoid()  # ✏️ 输出 [0,1]，1=晶界概率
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


# ============ ✏️ PatchGAN 判别器（修改）============
class Discriminator(nn.Module):
    def __init__(self, in_channels_x=3, in_channels_y=1, features=64):
        """
        ✏️ 修改：接受两个输入通道数参数
          in_channels_x: 条件图（IPF）通道数 = 3
          in_channels_y: 目标图（晶界）通道数 = 1
        """
        super().__init__()
        in_channels = in_channels_x + in_channels_y  # 3 + 1 = 4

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
        """x: 条件图[B,3,H,W], y: 目标/生成图[B,1,H,W]"""
        xy = torch.cat([x, y], dim=1)
        return self.model(xy)


# ============ 测试 ============
if __name__ == "__main__":
    x = torch.randn(2, 3, 256, 256)
    y = torch.randn(2, 1, 256, 256)

    gen = UNetGenerator(in_channels=3, out_channels=1)
    disc = Discriminator(in_channels_x=3, in_channels_y=1)

    y_fake = gen(x)
    print(f"Generator输出: {y_fake.shape}, 范围: [{y_fake.min():.3f}, {y_fake.max():.3f}]")

    d_out = disc(x, y_fake)
    print(f"Discriminator输出: {d_out.shape}")