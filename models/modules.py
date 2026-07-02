"""
Core network modules for ICMDL
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBottleneck(nn.Module):
    """
    Residual Bottleneck Block as described in Fig 2
    Structure: 1x1 (compress) -> 3x3 (process) -> 1x1 (expand) + residual
    """
    def __init__(self, channels):
        super(ResidualBottleneck, self).__init__()
        self.conv1 = nn.Conv2d(channels, channels // 4, kernel_size=1, bias=False)
        self.conv2 = nn.Conv2d(channels // 4, channels // 4, kernel_size=3, padding=1, bias=False)
        self.conv3 = nn.Conv2d(channels // 4, channels, kernel_size=1, bias=False)
        self.relu = nn.LeakyReLU(inplace=True)
        
    def forward(self, x):
        residual = x
        out = self.relu(self.conv1(x))
        out = self.relu(self.conv2(out))
        out = self.conv3(out)
        out = out + residual
        return self.relu(out)


class ChannelAttention(nn.Module):
    """Channel attention module"""
    def __init__(self, channels, reduction=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class SpatialAttention(nn.Module):
    """Spatial attention module"""
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x_cat = torch.cat([avg_out, max_out], dim=1)
        attention = self.sigmoid(self.conv(x_cat))
        return x * attention.expand_as(x)


class AttentionModule(nn.Module):
    """
    Simplified Attention Module as described in Fig 3(b)
    Combines channel attention and spatial attention
    """
    def __init__(self, channels):
        super(AttentionModule, self).__init__()
        self.channel_attention = ChannelAttention(channels)
        self.spatial_attention = SpatialAttention()
        self.residual = nn.Identity()
    
    def forward(self, x):
        residual = x
        out = self.channel_attention(x)
        out = self.spatial_attention(out)
        out = out + residual
        return out


class EncoderStage(nn.Module):
    """Encoder stage with Conv2d, ResBlocks, and optional Attention"""
    def __init__(self, in_channels, out_channels, num_resblocks=3, use_attention=False):
        super(EncoderStage, self).__init__()
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size=5, stride=2, padding=2),
            nn.LeakyReLU(inplace=True)
        ]
        
        for _ in range(num_resblocks):
            layers.append(ResidualBottleneck(out_channels))
        
        if use_attention:
            layers.append(AttentionModule(out_channels))
        
        self.stage = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.stage(x)


class DecoderStage(nn.Module):
    """Decoder stage with DeConv2d, ResBlocks, and optional Attention"""
    def __init__(self, in_channels, out_channels, num_resblocks=3, use_attention=False):
        super(DecoderStage, self).__init__()
        layers = []
        
        if use_attention:
            layers.append(AttentionModule(in_channels))
        
        layers.extend([
            nn.ConvTranspose2d(in_channels, out_channels, kernel_size=5, stride=2, 
                             padding=2, output_padding=1),
            nn.LeakyReLU(inplace=True)
        ])
        
        for _ in range(num_resblocks):
            layers.append(ResidualBottleneck(out_channels))
        
        self.stage = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.stage(x)


if __name__ == '__main__':
    # Test modules
    x = torch.randn(1, 3, 256, 256)
    
    # Test ResidualBottleneck
    rb = ResidualBottleneck(64)
    out = rb(torch.randn(1, 64, 32, 32))
    print(f"ResidualBottleneck output shape: {out.shape}")
    
    # Test AttentionModule
    am = AttentionModule(64)
    out = am(torch.randn(1, 64, 32, 32))
    print(f"AttentionModule output shape: {out.shape}")
