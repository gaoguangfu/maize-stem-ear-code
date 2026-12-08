import torch
import torch.nn as nn
import torch.nn.functional as F


# =========================
# DoubleConv（保持baseline）
# =========================
class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),

            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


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
# Up（标准UNet版本，保持稳定）
# =========================
class Up(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, 2, 2)
        self.conv = DoubleConv(in_ch, out_ch)

    def forward(self, x1, x2):
        x1 = self.up(x1)

        diffY = x2.size(2) - x1.size(2)
        diffX = x2.size(3) - x1.size(3)

        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])

        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


# =========================
# Output
# =========================
class OutConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 1)

    def forward(self, x):
        return self.conv(x)


# =========================
# GAM Attention
# =========================
class GAM(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()

        self.mlp = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False)
        )

        self.sigmoid = nn.Sigmoid()

        self.spatial = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, 1, 3, padding=1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, h, w = x.shape

        # Channel Attention
        ch = x.mean(dim=(2, 3))
        ch = self.mlp(ch).view(b, c, 1, 1)
        x = x * self.sigmoid(ch)

        # Spatial Attention
        sp = self.spatial(x)
        x = x * sp

        return x


# =========================
# StripPooling（关键改进）
# =========================
class StripPooling(nn.Module):
    def __init__(self, channels):
        super().__init__()

        self.conv_h = nn.Conv2d(channels, channels, (1, 7), padding=(0, 3), bias=False)
        self.conv_v = nn.Conv2d(channels, channels, (7, 1), padding=(3, 0), bias=False)

        self.bn = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x1 = self.conv_h(x)
        x2 = self.conv_v(x)

        x = x1 + x2
        x = self.bn(x)
        return self.relu(x)


# =========================
# IRUNet + GAM + StripPooling
# =========================
class IRUNet_GAM_SP(nn.Module):
    def __init__(self, n_channels=3, n_classes=1):
        super().__init__()

        # ===== Encoder =====
        self.inc = DoubleConv(n_channels, 64)
        self.g1 = GAM(64)
        self.sp1 = StripPooling(64)

        self.down1 = Down(64, 128)
        self.g2 = GAM(128)
        self.sp2 = StripPooling(128)

        self.down2 = Down(128, 256)
        self.g3 = GAM(256)
        self.sp3 = StripPooling(256)

        self.down3 = Down(256, 512)
        self.g4 = GAM(512)
        self.sp4 = StripPooling(512)

        self.down4 = Down(512, 1024)
        self.g5 = GAM(1024)
        self.sp5 = StripPooling(1024)

        # ===== Decoder =====
        self.up1 = Up(1024, 512)
        self.g6 = GAM(512)
        self.sp6 = StripPooling(512)

        self.up2 = Up(512, 256)
        self.g7 = GAM(256)
        self.sp7 = StripPooling(256)

        self.up3 = Up(256, 128)
        self.g8 = GAM(128)
        self.sp8 = StripPooling(128)

        self.up4 = Up(128, 64)
        self.g9 = GAM(64)
        self.sp9 = StripPooling(64)

        self.outc = OutConv(64, n_classes)

    def forward(self, x):

        # Encoder
        x1 = self.sp1(self.g1(self.inc(x)))
        x2 = self.sp2(self.g2(self.down1(x1)))
        x3 = self.sp3(self.g3(self.down2(x2)))
        x4 = self.sp4(self.g4(self.down3(x3)))
        x5 = self.sp5(self.g5(self.down4(x4)))

        # Decoder
        x = self.sp6(self.g6(self.up1(x5, x4)))
        x = self.sp7(self.g7(self.up2(x, x3)))
        x = self.sp8(self.g8(self.up3(x, x2)))
        x = self.sp9(self.g9(self.up4(x, x1)))

        return self.outc(x)