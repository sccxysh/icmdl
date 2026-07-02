"""
Complete ICMDL model implementation
Based on: "An End-to-End Deep Learning Image Compression Method for Satellite Images based on Entropy Model"
"""
import torch
import torch.nn as nn
from .modules import ResidualBottleneck, AttentionModule


class AnalysisTransform(nn.Module):
    """
    Analysis Transform Encoder (g_a) as described in Fig 4
    Structure:
    - Stage 1: Conv2d + 3x ResBlock
    - Stage 2: Conv2d + 3x ResBlock + Attention
    - Stage 3: Conv2d + 3x ResBlock + Conv2d + Attention
    """
    def __init__(self, latent_channels=192):
        super(AnalysisTransform, self).__init__()
        
        # Stage 1: Conv2d + 3 ResBlocks
        self.stage1 = nn.Sequential(
            nn.Conv2d(3, 128, kernel_size=5, stride=2, padding=2),
            nn.LeakyReLU(inplace=True),
            ResidualBottleneck(128),
            ResidualBottleneck(128),
            ResidualBottleneck(128)
        )
        
        # Stage 2: Conv2d + 3 ResBlocks + Attention
        self.stage2 = nn.Sequential(
            nn.Conv2d(128, 192, kernel_size=5, stride=2, padding=2),
            nn.LeakyReLU(inplace=True),
            ResidualBottleneck(192),
            ResidualBottleneck(192),
            ResidualBottleneck(192),
            AttentionModule(192)
        )
        
        # Stage 3: Conv2d + 3 ResBlocks + Conv2d + Attention
        self.stage3 = nn.Sequential(
            nn.Conv2d(192, 256, kernel_size=5, stride=2, padding=2),
            nn.LeakyReLU(inplace=True),
            ResidualBottleneck(256),
            ResidualBottleneck(256),
            ResidualBottleneck(256),
            nn.Conv2d(256, latent_channels, kernel_size=5, stride=1, padding=2),
            AttentionModule(latent_channels)
        )
    
    def forward(self, x):
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        return x


class SynthesisTransform(nn.Module):
    """
    Synthesis Transform Decoder (g_s) as described in Fig 5
    Symmetric structure to encoder with deconvolution
    """
    def __init__(self, latent_channels=192):
        super(SynthesisTransform, self).__init__()
        
        # Stage 1: Attention + DeConv2d + 3 ResBlocks
        self.stage1 = nn.Sequential(
            AttentionModule(latent_channels),
            nn.ConvTranspose2d(latent_channels, 256, kernel_size=5, stride=2, 
                             padding=2, output_padding=1),
            nn.LeakyReLU(inplace=True),
            ResidualBottleneck(256),
            ResidualBottleneck(256),
            ResidualBottleneck(256)
        )
        
        # Stage 2: Attention + DeConv2d + 3 ResBlocks
        self.stage2 = nn.Sequential(
            AttentionModule(256),
            nn.ConvTranspose2d(256, 192, kernel_size=5, stride=2, 
                             padding=2, output_padding=1),
            nn.LeakyReLU(inplace=True),
            ResidualBottleneck(192),
            ResidualBottleneck(192),
            ResidualBottleneck(192)
        )
        
        # Stage 3: Attention + DeConv2d + DeConv2d
        self.stage3 = nn.Sequential(
            AttentionModule(192),
            nn.ConvTranspose2d(192, 128, kernel_size=5, stride=2, 
                             padding=2, output_padding=1),
            nn.LeakyReLU(inplace=True),
            nn.ConvTranspose2d(128, 3, kernel_size=5, stride=1, padding=2)
        )
    
    def forward(self, x):
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        return x


class HyperAnalysisTransform(nn.Module):
    """
    Hyper-analysis transform (h_a)
    Extracts higher-order statistical dependencies from latent representation y
    """
    def __init__(self, latent_channels=192, hyper_latent_channels=128):
        super(HyperAnalysisTransform, self).__init__()
        
        self.network = nn.Sequential(
            nn.Conv2d(latent_channels, hyper_latent_channels, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(hyper_latent_channels, hyper_latent_channels, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(hyper_latent_channels, hyper_latent_channels, kernel_size=3, stride=2, padding=1)
        )
    
    def forward(self, y):
        return self.network(y)


class HyperSynthesisTransform(nn.Module):
    """
    Hyper-synthesis transform (h_s)
    Decodes hyper-latent z' to predict distribution parameters of y'
    Outputs scale and mean parameters for Gaussian mixture model
    """
    def __init__(self, latent_channels=192, hyper_latent_channels=128, num_mixtures=3):
        super(HyperSynthesisTransform, self).__init__()
        
        self.num_mixtures = num_mixtures
        
        self.network = nn.Sequential(
            nn.ConvTranspose2d(hyper_latent_channels, hyper_latent_channels, 
                             kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.LeakyReLU(inplace=True),
            nn.ConvTranspose2d(hyper_latent_channels, hyper_latent_channels, 
                             kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.LeakyReLU(inplace=True),
            # Output: C * 3 * M channels (weights, means, scales for each mixture)
            nn.Conv2d(hyper_latent_channels, latent_channels * 3 * num_mixtures, 
                     kernel_size=3, stride=1, padding=1)
        )
    
    def forward(self, z):
        params = self.network(z)
        return params


class Quantizer(nn.Module):
    """
    Hybrid Quantizer
    - Training: Add uniform noise for gradient flow
    - Testing/Inference: Round operation for discrete quantization
    """
    def __init__(self):
        super(Quantizer, self).__init__()
        self.training_mode = True
    
    def set_training_mode(self, mode=True):
        self.training_mode = mode
    
    def forward(self, y):
        if self.training_mode or self.training:
            # Noise quantization during training
            noise = torch.empty_like(y).uniform_(-0.5, 0.5)
            return y + noise
        else:
            # Uniform scalar quantization during testing
            return torch.round(y)


class ICMDL(nn.Module):
    """
    Complete ICMDL framework
    Integrates encoder, decoder, hyperprior, quantizer, and entropy model
    """
    def __init__(self, latent_channels=192, hyper_latent_channels=128, num_mixtures=3):
        super(ICMDL, self).__init__()
        
        # Main compression pathway
        self.encoder = AnalysisTransform(latent_channels)
        self.decoder = SynthesisTransform(latent_channels)
        
        # Hyperprior pathway
        self.hyper_encoder = HyperAnalysisTransform(latent_channels, hyper_latent_channels)
        self.hyper_decoder = HyperSynthesisTransform(latent_channels, hyper_latent_channels, num_mixtures)
        
        # Quantizers
        self.y_quantizer = Quantizer()
        self.z_quantizer = Quantizer()
        
        # Store parameters
        self.latent_channels = latent_channels
        self.hyper_latent_channels = hyper_latent_channels
        self.num_mixtures = num_mixtures
    
    def encode(self, x):
        """Encode image to latent representation"""
        y = self.encoder(x)
        z = self.hyper_encoder(y)
        return y, z
    
    def decode(self, y_hat):
        """Decode latent representation to image"""
        x_hat = self.decoder(y_hat)
        return x_hat
    
    def forward(self, x):
        """
        Forward pass for training
        Returns reconstructed image and latent representations
        """
        # Encode
        y = self.encoder(x)
        z = self.hyper_encoder(y)
        
        # Quantize hyper-latent
        z_hat = self.z_quantizer(z)
        
        # Get entropy parameters
        params = self.hyper_decoder(z_hat)
        
        # Quantize main latent
        y_hat = self.y_quantizer(y)
        
        # Decode
        x_hat = self.decoder(y_hat)
        
        return x_hat, y, y_hat, z, z_hat, params
    
    def get_num_parameters(self):
        """Get total number of trainable parameters"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == '__main__':
    # Test the complete model
    model = ICMDL()
    x = torch.randn(1, 3, 256, 256)
    
    x_hat, y, y_hat, z, z_hat, params = model(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {x_hat.shape}")
    print(f"Latent y shape: {y.shape}")
    print(f"Hyper-latent z shape: {z.shape}")
    print(f"Entropy params shape: {params.shape}")
    print(f"Total parameters: {model.get_num_parameters():,}")
