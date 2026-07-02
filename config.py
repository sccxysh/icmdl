"""
Configuration file for ICMDL (Image Compression Method based on Deep Learning)
"""

class Config:
    """Training and model configuration"""
    
    # Model parameters
    latent_channels = 192
    hyper_latent_channels = 128
    num_gaussian_mixtures = 3
    context_kernel_size = 5
    
    # Training parameters
    epochs = 300
    batch_size = 16
    initial_lr = 1e-4
    min_lr = 1e-6
    warmup_epochs = 5
    
    # Lambda values for rate-distortion trade-off
    lambdas = [0.0018, 0.0035, 0.0067, 0.0130, 0.0250]
    
    # Data parameters
    image_size = 256
    num_channels = 3  # RGB channels (supports any 3-channel images)
    normalize_range = (0, 1)
    
    # Hardware
    device = 'cuda' if __import__('torch').cuda.is_available() else 'cpu'
    
    # Paths
    data_dir = './data'
    checkpoint_dir = './checkpoints'
    results_dir = './results'
