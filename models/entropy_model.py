"""
Entropy Model for ICMDL
Implements:
1. CDF-based Gaussian Mixture likelihood calculation
2. Checkerboard context model for parallel probability estimation
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import norm


class GaussianMixtureCDF(nn.Module):
    """
    Gaussian Mixture Model with CDF-based discrete likelihood calculation
    As described in Equation (3) of the paper
    """
    def __init__(self, num_mixtures=3):
        super(GaussianMixtureCDF, self).__init__()
        self.num_mixtures = num_mixtures
    
    def gaussian_cdf(self, x, mu, sigma):
        """
        Compute Gaussian CDF
        Φ(x; μ, σ) = 0.5 * (1 + erf((x - μ) / (σ * sqrt(2))))
        """
        return 0.5 * (1.0 + torch.erf((x - mu) / (sigma * torch.sqrt(torch.tensor(2.0)))))
    
    def compute_discrete_probability(self, k, mu, sigma):
        """
        Compute discrete probability for quantized symbol k using CDF difference
        P(k) = Φ(k + 0.5; μ, σ) - Φ(k - 0.5; μ, σ)
        
        Args:
            k: Quantized latent symbol
            mu: Mean parameter (B, C, H, W)
            sigma: Standard deviation parameter (B, C, H, W)
        
        Returns:
            Probability tensor of same shape as k
        """
        # Add small epsilon to avoid division by zero
        sigma = sigma.clamp(min=1e-6)
        
        # Compute CDF at boundaries
        cdf_upper = self.gaussian_cdf(k + 0.5, mu, sigma)
        cdf_lower = self.gaussian_cdf(k - 0.5, mu, sigma)
        
        # Probability is the difference
        prob = cdf_upper - cdf_lower
        
        # Ensure non-negative probability
        prob = prob.clamp(min=1e-9)
        
        return prob
    
    def forward(self, y_hat, params):
        """
        Compute likelihood for quantized latent symbols under Gaussian mixture model
        
        Args:
            y_hat: Quantized latent representation (B, C, H, W)
            params: Entropy parameters from hyper_decoder (B, C*3*M, H, W)
                   where M is number of mixtures
                   params contains: weights (M), means (M), scales (M)
        
        Returns:
            log_likelihood: Log likelihood of y_hat
        """
        B, C, H, W = y_hat.shape
        M = self.num_mixtures
        
        # Split parameters into weights, means, and scales
        # params shape: (B, C*3*M, H, W) -> reshape to (B, C, 3*M, H, W)
        param_view = params.view(B, C, 3 * M, H, W)
        
        # Extract weights, means, scales (each has M components)
        weights = param_view[:, :, :M, :, :]  # (B, C, M, H, W)
        means = param_view[:, :, M:2*M, :, :]  # (B, C, M, H, W)
        scales = param_view[:, :, 2*M:3*M, :, :]  # (B, C, M, H, W)
        
        # Apply softmax to weights to ensure they sum to 1
        weights = F.softmax(weights, dim=2)
        
        # Ensure scales are positive
        scales = torch.exp(scales)
        
        # Expand y_hat to match mixture dimensions
        y_expanded = y_hat.unsqueeze(2).expand(-1, -1, M, -1, -1)  # (B, C, M, H, W)
        
        # Compute probability for each mixture component
        probs = []
        for m in range(M):
            mu_m = means[:, :, m, :, :]
            sigma_m = scales[:, :, m, :, :]
            prob_m = self.compute_discrete_probability(y_expanded[:, :, m, :, :], mu_m, sigma_m)
            probs.append(prob_m)
        
        probs = torch.stack(probs, dim=2)  # (B, C, M, H, W)
        
        # Weighted sum of probabilities
        weighted_probs = (weights * probs).sum(dim=2)  # (B, C, H, W)
        
        # Clamp for numerical stability
        weighted_probs = weighted_probs.clamp(min=1e-9)
        
        # Compute log likelihood
        log_likelihood = torch.log(weighted_probs)
        
        return log_likelihood


class CheckerboardContextModel(nn.Module):
    """
    Checkerboard Context Model for parallel probability estimation
    As described in Section 3.3 and Fig 7(b)
    Uses masked convolution to implement checkerboard pattern
    """
    def __init__(self, channels, kernel_size=5, num_mixtures=3):
        super(CheckerboardContextModel, self).__init__()
        self.channels = channels
        self.kernel_size = kernel_size
        self.num_mixtures = num_mixtures
        
        # Create checkerboard mask
        self.register_buffer('mask', self._create_checkerboard_mask(kernel_size, channels))
        
        # Context prediction network - operates on y_hat
        self.context_conv = nn.Conv2d(channels, channels, kernel_size=kernel_size, 
                                     padding=kernel_size//2, bias=False)
        
        # Combine context with hyperprior features
        # hyper_params has shape: (B, C*3*M, H, W)
        # context_features has shape: (B, C, H, W)
        hyper_channels = channels * 3 * num_mixtures
        self.combine_conv = nn.Conv2d(channels + hyper_channels, hyper_channels, kernel_size=1)
    
    def _create_checkerboard_mask(self, kernel_size, channels):
        """
        Create checkerboard binary mask for convolution kernel
        Only allowed neighboring positions contribute to current estimate
        """
        mask = torch.zeros(kernel_size, kernel_size)
        center = kernel_size // 2
        
        # Create checkerboard pattern
        for i in range(kernel_size):
            for j in range(kernel_size):
                # Mask out current position and create checkerboard
                if (i + j) % 2 == 0 and not (i == center and j == center):
                    mask[i, j] = 1.0
        
        # Expand to all channels
        mask = mask.unsqueeze(0).unsqueeze(0).repeat(channels, 1, 1, 1)
        
        return mask
    
    def forward(self, y_hat, hyper_params):
        """
        Apply checkerboard context model
        
        Args:
            y_hat: Quantized latent representation (B, C, H, W)
            hyper_params: Parameters from hyperprior (B, C*3*M, H, W)
        
        Returns:
            refined_params: Refined entropy parameters with context (B, C*3*M, H, W)
        """
        # Apply masked convolution for context
        self.context_conv.weight.data *= self.mask
        context_features = self.context_conv(y_hat)
        
        # Combine context with hyperprior features
        combined = torch.cat([context_features, hyper_params], dim=1)
        refined_params = self.combine_conv(combined)
        
        return refined_params


class EntropyModel(nn.Module):
    """
    Complete Entropy Model combining:
    1. Gaussian Mixture CDF for likelihood calculation
    2. Checkerboard context model for parallel estimation
    3. Arithmetic coding interface
    """
    def __init__(self, latent_channels=192, num_mixtures=3, context_kernel_size=5):
        super(EntropyModel, self).__init__()
        
        self.gmm_cdf = GaussianMixtureCDF(num_mixtures)
        self.context_model = CheckerboardContextModel(latent_channels, context_kernel_size, num_mixtures)
        self.num_mixtures = num_mixtures
        self.latent_channels = latent_channels
    
    def estimate_entropy(self, y_hat, hyper_params, use_context=True):
        """
        Estimate entropy of quantized latent symbols
        
        Args:
            y_hat: Quantized latent representation
            hyper_params: Hyperprior parameters
            use_context: Whether to use checkerboard context
        
        Returns:
            log_likelihood: Log likelihood estimates
        """
        if use_context:
            # Refine parameters with context model
            refined_params = self.context_model(y_hat, hyper_params)
        else:
            refined_params = hyper_params
        
        # Compute log likelihood using GMM-CDF
        log_likelihood = self.gmm_cdf(y_hat, refined_params)
        
        return log_likelihood
    
    def compute_bitrate(self, log_likelihood):
        """
        Compute estimated bitrate in bits per pixel (bpp)
        
        Args:
            log_likelihood: Log likelihood tensor
        
        Returns:
            bpp: Bits per pixel
        """
        # Negative log likelihood gives code length
        code_length = -log_likelihood.sum()
        
        # Convert to bits per pixel (assuming 256x256 images with 3 channels)
        batch_size = log_likelihood.shape[0]
        pixels = batch_size * 256 * 256 * 3
        
        bpp = code_length / (pixels * torch.log(torch.tensor(2.0)))
        
        return bpp
    
    def forward(self, y_hat, hyper_params, use_context=True):
        """
        Forward pass for entropy estimation
        
        Args:
            y_hat: Quantized latent representation
            hyper_params: Hyperprior parameters
            use_context: Whether to use context model
        
        Returns:
            log_likelihood: Log likelihood
            bpp: Estimated bits per pixel
        """
        log_likelihood = self.estimate_entropy(y_hat, hyper_params, use_context)
        bpp = self.compute_bitrate(log_likelihood)
        
        return log_likelihood, bpp


if __name__ == '__main__':
    # Test entropy model
    B, C, H, W = 1, 192, 32, 32
    num_mixtures = 3
    
    # Create dummy data
    y_hat = torch.randn(B, C, H, W)
    params = torch.randn(B, C * (2 * num_mixtures + 1), H, W)
    
    # Test GMM CDF
    gmm = GaussianMixtureCDF(num_mixtures)
    log_lik = gmm(y_hat, params)
    print(f"Log likelihood shape: {log_lik.shape}")
    print(f"Mean log likelihood: {log_lik.mean().item():.4f}")
    
    # Test complete entropy model
    entropy_model = EntropyModel(latent_channels=C, num_mixtures=num_mixtures)
    log_lik, bpp = entropy_model(y_hat, params)
    print(f"BPP: {bpp.item():.4f}")
