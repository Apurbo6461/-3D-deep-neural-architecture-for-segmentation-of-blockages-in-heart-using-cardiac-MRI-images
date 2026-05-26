import torch
import torch.nn as nn
import torch.nn.functional as F

# =====================================================================
# 1. STANDARD 3D U-NET
# =====================================================================

class DoubleConv3D(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.InstanceNorm3d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.InstanceNorm3d(out_ch),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.net(x)

class UNet3D(nn.Module):
    def __init__(self, in_channels=1, num_classes=4):
        super().__init__()
        # Encoder
        self.enc1 = DoubleConv3D(in_channels, 16)
        self.pool1 = nn.MaxPool3d(kernel_size=2, stride=2)
        
        self.enc2 = DoubleConv3D(16, 32)
        self.pool2 = nn.MaxPool3d(kernel_size=2, stride=2)
        
        self.enc3 = DoubleConv3D(32, 64)
        self.pool3 = nn.MaxPool3d(kernel_size=2, stride=2)
        
        # Bridge
        self.bridge = DoubleConv3D(64, 128)
        
        # Decoder
        self.up3 = nn.ConvTranspose3d(128, 64, kernel_size=2, stride=2)
        self.dec3 = DoubleConv3D(128, 64) # Concatenation doubles channels
        
        self.up2 = nn.ConvTranspose3d(64, 32, kernel_size=2, stride=2)
        self.dec2 = DoubleConv3D(64, 32)
        
        self.up1 = nn.ConvTranspose3d(32, 16, kernel_size=2, stride=2)
        self.dec1 = DoubleConv3D(32, 16)
        
        # Out
        self.out_conv = nn.Conv3d(16, num_classes, kernel_size=1)
        
    def forward(self, x):
        # Encoder
        x1 = self.enc1(x)
        p1 = self.pool1(x1)
        
        x2 = self.enc2(p1)
        p2 = self.pool2(x2)
        
        x3 = self.enc3(p2)
        p3 = self.pool3(x3)
        
        # Bridge
        b = self.bridge(p3)
        
        # Decoder
        u3 = self.up3(b)
        # Handle crop if spatial dimensions differ (should be exact here)
        u3 = torch.cat([u3, x3], dim=1)
        d3 = self.dec3(u3)
        
        u2 = self.up2(d3)
        u2 = torch.cat([u2, x2], dim=1)
        d2 = self.dec2(u2)
        
        u1 = self.up1(d2)
        u1 = torch.cat([u1, x1], dim=1)
        d1 = self.dec1(u1)
        
        return self.out_conv(d1)


# =====================================================================
# 2. RESIDUAL ATTENTION 3D U-NET (Polished ResAtten 3D U-Net)
#    Enhancements: SE blocks, Dropout, Deep Supervision
# =====================================================================

class ResBlock3D(nn.Module):
    def __init__(self, in_ch, out_ch, dropout_rate=0.0):
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1)
        self.norm1 = nn.InstanceNorm3d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1)
        self.norm2 = nn.InstanceNorm3d(out_ch)
        self.dropout = nn.Dropout3d(p=dropout_rate) if dropout_rate > 0 else nn.Identity()
        
        if in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv3d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.InstanceNorm3d(out_ch)
            )
        else:
            self.shortcut = nn.Identity()
            
    def forward(self, x):
        residual = self.shortcut(x)
        out = self.conv1(x)
        out = self.norm1(out)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.conv2(out)
        out = self.norm2(out)
        out += residual
        out = self.relu(out)
        return out

class SqueezeExcite3D(nn.Module):
    """Squeeze-and-Excitation block for channel-wise recalibration."""
    def __init__(self, channels, reduction=4):
        super().__init__()
        mid = max(channels // reduction, 4)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
            nn.Linear(channels, mid),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        w = self.fc(x).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)  # (B, C, 1, 1, 1)
        return x * w

class AttentionGate3D(nn.Module):
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv3d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.InstanceNorm3d(F_int)
        )
        self.W_x = nn.Sequential(
            nn.Conv3d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.InstanceNorm3d(F_int)
        )
        self.psi = nn.Sequential(
            nn.Conv3d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.InstanceNorm3d(1),
            nn.Sigmoid()
        )
        self.relu = nn.ReLU(inplace=True)
        
    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi

class ResAttenUNet3D(nn.Module):
    def __init__(self, in_channels=1, num_classes=4, deep_supervision=True):
        super().__init__()
        self.deep_supervision = deep_supervision
        
        # Encoder
        self.enc1 = ResBlock3D(in_channels, 16)
        self.pool1 = nn.MaxPool3d(kernel_size=2, stride=2)
        
        self.enc2 = ResBlock3D(16, 32)
        self.pool2 = nn.MaxPool3d(kernel_size=2, stride=2)
        
        self.enc3 = ResBlock3D(32, 64)
        self.pool3 = nn.MaxPool3d(kernel_size=2, stride=2)
        
        # Bridge with SE channel attention
        self.bridge = ResBlock3D(64, 128)
        self.bridge_se = SqueezeExcite3D(128, reduction=4)
        
        # Attention Gates
        self.att3 = AttentionGate3D(F_g=64, F_l=64, F_int=32)
        self.att2 = AttentionGate3D(F_g=32, F_l=32, F_int=16)
        self.att1 = AttentionGate3D(F_g=16, F_l=16, F_int=8)
        
        # Decoder with dropout for regularization
        self.up3 = nn.ConvTranspose3d(128, 64, kernel_size=2, stride=2)
        self.dec3 = ResBlock3D(128, 64, dropout_rate=0.1)
        
        self.up2 = nn.ConvTranspose3d(64, 32, kernel_size=2, stride=2)
        self.dec2 = ResBlock3D(64, 32, dropout_rate=0.1)
        
        self.up1 = nn.ConvTranspose3d(32, 16, kernel_size=2, stride=2)
        self.dec1 = ResBlock3D(32, 16, dropout_rate=0.05)
        
        # Main output head
        self.out_conv = nn.Conv3d(16, num_classes, kernel_size=1)
        
        # Deep supervision auxiliary heads (from intermediate decoder stages)
        if self.deep_supervision:
            self.ds3_conv = nn.Conv3d(64, num_classes, kernel_size=1)  # From dec3
            self.ds2_conv = nn.Conv3d(32, num_classes, kernel_size=1)  # From dec2
        
    def forward(self, x):
        # Encoder
        x1 = self.enc1(x)
        p1 = self.pool1(x1)
        
        x2 = self.enc2(p1)
        p2 = self.pool2(x2)
        
        x3 = self.enc3(p2)
        p3 = self.pool3(x3)
        
        # Bridge with SE attention
        b = self.bridge(p3)
        b = self.bridge_se(b)
        
        # Decoder
        u3 = self.up3(b)
        x3_att = self.att3(u3, x3)
        u3 = torch.cat([u3, x3_att], dim=1)
        d3 = self.dec3(u3)
        
        u2 = self.up2(d3)
        x2_att = self.att2(u2, x2)
        u2 = torch.cat([u2, x2_att], dim=1)
        d2 = self.dec2(u2)
        
        u1 = self.up1(d2)
        x1_att = self.att1(u1, x1)
        u1 = torch.cat([u1, x1_att], dim=1)
        d1 = self.dec1(u1)
        
        main_out = self.out_conv(d1)
        
        if self.deep_supervision and self.training:
            # Auxiliary outputs from intermediate decoder stages
            ds3_out = self.ds3_conv(d3)  # Low-res auxiliary (from dec3)
            ds2_out = self.ds2_conv(d2)  # Mid-res auxiliary (from dec2)
            return [main_out, ds2_out, ds3_out]
        
        return main_out


# =====================================================================
# 3. V-NET (3D)
# =====================================================================

class VNetConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, num_convs):
        super().__init__()
        layers = []
        for i in range(num_convs):
            ch = in_ch if i == 0 else out_ch
            layers.extend([
                nn.Conv3d(ch, out_ch, kernel_size=3, padding=1),
                nn.InstanceNorm3d(out_ch),
                nn.PReLU(out_ch)
            ])
        self.net = nn.Sequential(*layers)
        
        if in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv3d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.InstanceNorm3d(out_ch)
            )
        else:
            self.shortcut = nn.Identity()
            
        self.prelu_out = nn.PReLU(out_ch)
        
    def forward(self, x):
        residual = self.shortcut(x)
        out = self.net(x)
        out += residual
        return self.prelu_out(out)

class VNet3D(nn.Module):
    def __init__(self, in_channels=1, num_classes=4):
        super().__init__()
        # Encoder
        # Stage 1: input -> 16
        self.enc1 = VNetConvBlock(in_channels, 16, num_convs=1)
        self.down1 = nn.Conv3d(16, 32, kernel_size=2, stride=2) # Downsampling via stride-2 conv
        self.prelu1 = nn.PReLU(32)
        
        # Stage 2: 32 -> 32
        self.enc2 = VNetConvBlock(32, 32, num_convs=2)
        self.down2 = nn.Conv3d(32, 64, kernel_size=2, stride=2)
        self.prelu2 = nn.PReLU(64)
        
        # Stage 3: 64 -> 64
        self.enc3 = VNetConvBlock(64, 64, num_convs=3)
        self.down3 = nn.Conv3d(64, 128, kernel_size=2, stride=2)
        self.prelu3 = nn.PReLU(128)
        
        # Bridge / Stage 4: 128 -> 128
        self.bridge = VNetConvBlock(128, 128, num_convs=3)
        
        # Decoder
        # Stage 3 Up: 128 -> 64
        self.up3 = nn.ConvTranspose3d(128, 64, kernel_size=2, stride=2)
        self.prelu_up3 = nn.PReLU(64)
        self.dec3 = VNetConvBlock(128, 64, num_convs=3)
        
        # Stage 2 Up: 64 -> 32
        self.up2 = nn.ConvTranspose3d(64, 32, kernel_size=2, stride=2)
        self.prelu_up2 = nn.PReLU(32)
        self.dec2 = VNetConvBlock(64, 32, num_convs=2)
        
        # Stage 1 Up: 32 -> 16
        self.up1 = nn.ConvTranspose3d(32, 16, kernel_size=2, stride=2)
        self.prelu_up1 = nn.PReLU(16)
        self.dec1 = VNetConvBlock(32, 16, num_convs=1)
        
        # Out
        self.out_conv = nn.Conv3d(16, num_classes, kernel_size=1)
        
    def forward(self, x):
        # Encoder
        x1 = self.enc1(x)
        d1 = self.prelu1(self.down1(x1))
        
        x2 = self.enc2(d1)
        d2 = self.prelu2(self.down2(x2))
        
        x3 = self.enc3(d2)
        d3 = self.prelu3(self.down3(x3))
        
        # Bridge
        b = self.bridge(d3)
        
        # Decoder
        u3 = self.prelu_up3(self.up3(b))
        u3 = torch.cat([u3, x3], dim=1)
        dec3_out = self.dec3(u3)
        
        u2 = self.prelu_up2(self.up2(dec3_out))
        u2 = torch.cat([u2, x2], dim=1)
        dec2_out = self.dec2(u2)
        
        u1 = self.prelu_up1(self.up1(dec2_out))
        u1 = torch.cat([u1, x1], dim=1)
        dec1_out = self.dec1(u1)
        
        return self.out_conv(dec1_out)


# Verification test block
if __name__ == '__main__':
    # Test tensor of batch 2, channel 1, size 128x128x8
    x = torch.randn(2, 1, 128, 128, 8)
    print("Input shape:", x.shape)
    
    models = {
        "3D U-Net": UNet3D(),
        "ResAtten 3D U-Net": ResAttenUNet3D(),
        "V-Net 3D": VNet3D()
    }
    
    for name, model in models.items():
        model.train()  # Enable training mode for deep supervision
        out = model(x)
        if isinstance(out, list):
            print(f"{name} output shapes: main={out[0].shape}, aux={[o.shape for o in out[1:]]}")
            assert out[0].shape == (2, 4, 128, 128, 8), f"{name} main output shape mismatch!"
        else:
            print(f"{name} output shape:", out.shape)
            assert out.shape == (2, 4, 128, 128, 8), f"{name} shape mismatch!"
        
        # Also test eval mode (no deep supervision)
        model.eval()
        out_eval = model(x)
        if isinstance(out_eval, list):
            out_eval = out_eval[0]
        assert out_eval.shape == (2, 4, 128, 128, 8), f"{name} eval shape mismatch!"
    print("All models verified successfully!")
