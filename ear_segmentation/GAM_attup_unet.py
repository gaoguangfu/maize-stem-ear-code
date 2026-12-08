import torch
import torch.nn as nn
import torch.nn.functional as F


# =========================
# Res2Block
# =========================
class Res2Block(nn.Module):
    def __init__(self, channels, scale=4):
        super().__init__()

        assert channels % scale == 0

        self.scale = scale
        self.width = channels // scale

        self.conv1 = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )

        self.convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(
                    self.width,
                    self.width,
                    kernel_size=3,
                    padding=1,
                    bias=False
                ),
                nn.BatchNorm2d(self.width),
                nn.ReLU(inplace=True)
            )
            for _ in range(scale - 1)
        ])

        self.conv3 = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels)
        )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):

        identity = x

        out = self.conv1(x)

        xs = torch.chunk(out, self.scale, dim=1)

        ys = [xs[0]]

        for i in range(1, self.scale):

            if i == 1:
                y = self.convs[i - 1](xs[i])
            else:
                y = self.convs[i - 1](xs[i] + ys[i - 1])

            ys.append(y)

        out = torch.cat(ys, dim=1)

        out = self.conv3(out)

        out = out + identity

        return self.relu(out)


# =========================
# Res2 Double Conv
# =========================
class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()

        self.conv_in = nn.Sequential(
            nn.Conv2d(
                in_ch,
                out_ch,
                kernel_size=3,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

        self.res2 = Res2Block(
            out_ch,
            scale=4
        )

    def forward(self, x):

        x = self.conv_in(x)

        x = self.res2(x)

        return x


# =========================
# Down
# =========================
class Down(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()

        self.net = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_ch, out_ch)
        )

    def forward(self, x):
        return self.net(x)


# =========================
# Up
# =========================
class Up(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()

        self.up = nn.ConvTranspose2d(
            in_ch,
            in_ch // 2,
            kernel_size=2,
            stride=2
        )

        self.conv = DoubleConv(
            in_ch,
            out_ch
        )

    def forward(self, x1, x2):

        x1 = self.up(x1)

        diffY = x2.size(2) - x1.size(2)
        diffX = x2.size(3) - x1.size(3)

        x1 = F.pad(
            x1,
            [diffX // 2,
             diffX - diffX // 2,
             diffY // 2,
             diffY - diffY // 2]
        )

        x = torch.cat([x2, x1], dim=1)

        return self.conv(x)


# =========================
# Output
# =========================
class OutConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()

        self.conv = nn.Conv2d(
            in_ch,
            out_ch,
            kernel_size=1
        )

    def forward(self, x):
        return self.conv(x)


# =========================
# GAM
# =========================
class GAM(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()

        self.mlp = nn.Sequential(
            nn.Linear(
                channels,
                channels // reduction,
                bias=False
            ),
            nn.ReLU(inplace=True),
            nn.Linear(
                channels // reduction,
                channels,
                bias=False
            )
        )

        self.sigmoid = nn.Sigmoid()

        self.spatial = nn.Sequential(
            nn.Conv2d(
                channels,
                channels // reduction,
                3,
                padding=1,
                bias=False
            ),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                channels // reduction,
                1,
                3,
                padding=1,
                bias=False
            ),
            nn.Sigmoid()
        )

    def forward(self, x):

        b, c, h, w = x.shape

        ch = x.mean(dim=(2, 3))
        ch = self.mlp(ch).view(b, c, 1, 1)

        x = x * self.sigmoid(ch)

        sp = self.spatial(x)

        x = x * sp

        return x


# =========================
# IRUNet + Res2Net + GAM
# =========================
class IRUNet_GAM_Res2(nn.Module):

    def __init__(self,
                 n_channels=3,
                 n_classes=1):
        super().__init__()

        self.inc = DoubleConv(
            n_channels,
            64
        )
        self.g1 = GAM(64)

        self.down1 = Down(64, 128)
        self.g2 = GAM(128)

        self.down2 = Down(128, 256)
        self.g3 = GAM(256)

        self.down3 = Down(256, 512)
        self.g4 = GAM(512)

        self.down4 = Down(512, 1024)
        self.g5 = GAM(1024)

        self.up1 = Up(1024, 512)
        self.g6 = GAM(512)

        self.up2 = Up(512, 256)
        self.g7 = GAM(256)

        self.up3 = Up(256, 128)
        self.g8 = GAM(128)

        self.up4 = Up(128, 64)
        self.g9 = GAM(64)

        self.outc = OutConv(
            64,
            n_classes
        )

    def forward(self, x):

        x1 = self.g1(self.inc(x))

        x2 = self.g2(self.down1(x1))

        x3 = self.g3(self.down2(x2))

        x4 = self.g4(self.down3(x3))

        x5 = self.g5(self.down4(x4))

        x = self.g6(self.up1(x5, x4))

        x = self.g7(self.up2(x, x3))

        x = self.g8(self.up3(x, x2))

        x = self.g9(self.up4(x, x1))

        logits = self.outc(x)

        return logits


# =========================
# Test
# =========================
if __name__ == "__main__":

    model = IRUNet_GAM_Res2(
        n_channels=3,
        n_classes=1
    )

    x = torch.randn(2, 3, 512, 512)

    y = model(x)

    print(y.shape)