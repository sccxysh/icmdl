"""
Training script for ICMDL
Implements end-to-end training with rate-distortion optimization
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
import os
import sys

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.icmdl import ICMDL
from models.entropy_model import EntropyModel
from config import Config


class RateDistortionLoss(nn.Module):
    """
    Rate-Distortion Loss for image compression
    L = D + λ * R
    where D is distortion (MSE), R is bitrate, λ controls trade-off
    """
    def __init__(self, lambda_param=0.01):
        super(RateDistortionLoss, self).__init__()
        self.lambda_param = lambda_param
        self.mse_loss = nn.MSELoss()
    
    def forward(self, x, x_hat, log_likelihood):
        """
        Compute rate-distortion loss
        
        Args:
            x: Original image
            x_hat: Reconstructed image
            log_likelihood: Log likelihood from entropy model
        
        Returns:
            total_loss: Combined rate-distortion loss
            distortion_loss: MSE loss
            rate_loss: Bitrate loss
        """
        # Distortion: Mean Squared Error
        distortion_loss = self.mse_loss(x, x_hat)
        
        # Rate: Negative log likelihood (bits per pixel)
        batch_size = x.shape[0]
        pixels = batch_size * x.shape[2] * x.shape[3] * x.shape[1]
        rate_loss = -log_likelihood.sum() / (pixels * torch.log(torch.tensor(2.0)))
        
        # Combined loss
        total_loss = distortion_loss + self.lambda_param * rate_loss
        
        return total_loss, distortion_loss, rate_loss


def train_one_epoch(model, entropy_model, dataloader, optimizer, rd_loss, device, epoch):
    """Train for one epoch"""
    model.train()
    entropy_model.train()
    
    total_loss = 0
    total_distortion = 0
    total_rate = 0
    num_batches = 0
    
    progress_bar = tqdm(dataloader, desc=f'Epoch {epoch+1}')
    
    for batch_idx, data in enumerate(progress_bar):
        # Move data to device
        if isinstance(data, (list, tuple)):
            images = data[0].to(device)
        else:
            images = data.to(device)
        
        # Normalize to [0, 1]
        images = images.float() / 255.0
        
        # Forward pass
        x_hat, y, y_hat, z, z_hat, params = model(images)
        
        # Set quantizers to training mode
        model.y_quantizer.set_training_mode(True)
        model.z_quantizer.set_training_mode(True)
        
        # Compute entropy
        log_likelihood, bpp = entropy_model(y_hat, params, use_context=True)
        
        # Compute rate-distortion loss
        total_loss_batch, distortion, rate = rd_loss(images, x_hat, log_likelihood)
        
        # Backward pass
        optimizer.zero_grad()
        total_loss_batch.backward()
        
        # Gradient clipping to prevent explosion
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        # Accumulate metrics
        total_loss += total_loss_batch.item()
        total_distortion += distortion.item()
        total_rate += rate.item()
        num_batches += 1
        
        # Update progress bar
        progress_bar.set_postfix({
            'loss': f'{total_loss_batch.item():.4f}',
            'dist': f'{distortion.item():.6f}',
            'rate': f'{bpp.item():.4f}'
        })
    
    # Average metrics
    avg_loss = total_loss / num_batches
    avg_distortion = total_distortion / num_batches
    avg_rate = total_rate / num_batches
    
    return avg_loss, avg_distortion, avg_rate


def validate(model, entropy_model, dataloader, rd_loss, device):
    """Validate the model"""
    model.eval()
    entropy_model.eval()
    
    total_loss = 0
    total_distortion = 0
    total_rate = 0
    total_psnr = 0
    num_batches = 0
    
    # Set quantizers to inference mode
    model.y_quantizer.set_training_mode(False)
    model.z_quantizer.set_training_mode(False)
    
    with torch.no_grad():
        for data in dataloader:
            if isinstance(data, (list, tuple)):
                images = data[0].to(device)
            else:
                images = data.to(device)
            
            images = images.float() / 255.0
            
            # Forward pass
            x_hat, y, y_hat, z, z_hat, params = model(images)
            
            # Compute entropy
            log_likelihood, bpp = entropy_model(y_hat, params, use_context=True)
            
            # Compute loss
            total_loss_batch, distortion, rate = rd_loss(images, x_hat, log_likelihood)
            
            # Compute PSNR
            mse = torch.mean((images - x_hat) ** 2)
            if mse > 0:
                psnr = 10 * torch.log10(1.0 / mse)
            else:
                psnr = torch.tensor(100.0)
            
            total_loss += total_loss_batch.item()
            total_distortion += distortion.item()
            total_rate += rate.item()
            total_psnr += psnr.item()
            num_batches += 1
    
    avg_loss = total_loss / num_batches
    avg_distortion = total_distortion / num_batches
    avg_rate = total_rate / num_batches
    avg_psnr = total_psnr / num_batches
    
    return avg_loss, avg_distortion, avg_rate, avg_psnr


def create_dataloader(data_source=None, batch_size=16, image_size=256, train_ratio=0.8):
    """
    Create data loaders from various sources
    
    Args:
        data_source: Can be one of:
            - Path to directory containing images (jpg, png, etc.)
            - Path to .txt file with image paths
            - None (will use synthetic data for testing)
        batch_size: Batch size for training
        image_size: Image size (assumes square images)
        train_ratio: Ratio of training data vs validation data
    
    Returns:
        train_loader, val_loader
    """
    from torch.utils.data import Dataset, TensorDataset, DataLoader
    from PIL import Image
    import glob
    
    class ImageDataset(Dataset):
        """Generic image dataset that loads from files"""
        def __init__(self, image_paths, image_size=256):
            self.image_paths = image_paths
            self.image_size = image_size
        
        def __len__(self):
            return len(self.image_paths)
        
        def __getitem__(self, idx):
            try:
                img = Image.open(self.image_paths[idx])
                # Convert to RGB if necessary
                if img.mode != 'RGB':
                    img = img.convert('RGB')
                # Resize to target size
                img = img.resize((self.image_size, self.image_size), Image.LANCZOS)
                # Convert to tensor (HWC -> CHW)
                img_array = np.array(img, dtype=np.float32)
                img_tensor = torch.from_numpy(img_array).permute(2, 0, 1)
                return img_tensor
            except Exception as e:
                print(f"Error loading image {self.image_paths[idx]}: {e}")
                # Return a blank image on error
                return torch.zeros(3, self.image_size, self.image_size)
    
    # Determine data source
    if data_source is None:
        # Use synthetic random data for testing
        print("Using synthetic random data for demonstration...")
        num_train = 1000
        num_val = 200
        train_images = torch.randint(0, 256, (num_train, 3, image_size, image_size))
        val_images = torch.randint(0, 256, (num_val, 3, image_size, image_size))
        
        train_dataset = TensorDataset(train_images)
        val_dataset = TensorDataset(val_images)
        
    elif os.path.isfile(data_source) and data_source.endswith('.txt'):
        # Load from file list
        print(f"Loading image paths from {data_source}...")
        with open(data_source, 'r') as f:
            all_images = [line.strip() for line in f if line.strip() and os.path.exists(line.strip())]
        
        if len(all_images) == 0:
            raise ValueError(f"No valid images found in {data_source}")
        
        # Split into train/val
        random.shuffle(all_images)
        num_train = int(len(all_images) * train_ratio)
        train_images = all_images[:num_train]
        val_images = all_images[num_train:]
        
        train_dataset = ImageDataset(train_images, image_size)
        val_dataset = ImageDataset(val_images, image_size)
        
    elif os.path.isdir(data_source):
        # Load from directory
        print(f"Scanning directory {data_source} for images...")
        # Support common image formats
        patterns = ['*.png', '*.jpg', '*.jpeg', '*.bmp', '*.tif', '*.tiff']
        all_images = []
        for pattern in patterns:
            all_images.extend(glob.glob(os.path.join(data_source, '**', pattern), recursive=True))
        
        if len(all_images) == 0:
            raise ValueError(f"No images found in {data_source}")
        
        print(f"Found {len(all_images)} images")
        
        # Split into train/val
        import random
        random.shuffle(all_images)
        num_train = int(len(all_images) * train_ratio)
        train_images = all_images[:num_train]
        val_images = all_images[num_train:]
        
        train_dataset = ImageDataset(train_images, image_size)
        val_dataset = ImageDataset(val_images, image_size)
    
    else:
        raise ValueError(f"Invalid data_source: {data_source}")
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    print(f"Training samples: {len(train_dataset)}, Validation samples: {len(val_dataset)}")
    
    return train_loader, val_loader


def train(config_lambda=0.01, data_source=None):
    """
    Main training function
    
    Args:
        config_lambda: Lambda parameter for rate-distortion trade-off
        data_source: Path to training data (directory, file list, or None for synthetic)
    """
    print(f"Starting training with λ = {config_lambda}")
    
    # Initialize model
    device = torch.device(Config.device)
    model = ICMDL(
        latent_channels=Config.latent_channels,
        hyper_latent_channels=Config.hyper_latent_channels,
        num_mixtures=Config.num_gaussian_mixtures
    ).to(device)
    
    # Initialize entropy model
    entropy_model = EntropyModel(
        latent_channels=Config.latent_channels,
        num_mixtures=Config.num_gaussian_mixtures,
        context_kernel_size=Config.context_kernel_size
    ).to(device)
    
    # Initialize loss
    rd_loss = RateDistortionLoss(lambda_param=config_lambda)
    
    # Initialize optimizer
    optimizer = optim.Adam(
        list(model.parameters()) + list(entropy_model.parameters()),
        lr=Config.initial_lr
    )
    
    # Learning rate scheduler with warmup
    def lr_lambda(epoch):
        if epoch < Config.warmup_epochs:
            return (epoch + 1) / Config.warmup_epochs
        else:
            # Cosine annealing
            progress = (epoch - Config.warmup_epochs) / (Config.epochs - Config.warmup_epochs)
            return Config.min_lr / Config.initial_lr + (1 - Config.min_lr / Config.initial_lr) * (1 + np.cos(np.pi * progress)) / 2
    
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    
    # Create data loaders
    train_loader, val_loader = create_dataloader(
        data_source=data_source,
        batch_size=Config.batch_size,
        image_size=Config.image_size,
        train_ratio=0.8
    )
    
    # Training loop
    best_val_psnr = 0
    checkpoint_dir = os.path.join(Config.checkpoint_dir, f'lambda_{config_lambda}')
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    print(f"Training for {Config.epochs} epochs...")
    print(f"Device: {device}")
    print(f"Model parameters: {model.get_num_parameters():,}")
    
    for epoch in range(Config.epochs):
        # Train
        train_loss, train_dist, train_rate = train_one_epoch(
            model, entropy_model, train_loader, optimizer, rd_loss, device, epoch
        )
        
        # Validate
        val_loss, val_dist, val_rate, val_psnr = validate(
            model, entropy_model, val_loader, rd_loss, device
        )
        
        # Update learning rate
        scheduler.step()
        
        # Print epoch summary
        print(f"\nEpoch {epoch+1}/{Config.epochs}")
        print(f"Train - Loss: {train_loss:.4f}, Distortion: {train_dist:.6f}, Rate: {train_rate:.4f}")
        print(f"Val   - Loss: {val_loss:.4f}, Distortion: {val_dist:.6f}, Rate: {val_rate:.4f}, PSNR: {val_psnr:.2f} dB")
        print(f"Learning rate: {optimizer.param_groups[0]['lr']:.6f}\n")
        
        # Save best model
        if val_psnr > best_val_psnr:
            best_val_psnr = val_psnr
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'entropy_model_state_dict': entropy_model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_psnr': val_psnr,
                'lambda': config_lambda
            }
            torch.save(checkpoint, os.path.join(checkpoint_dir, 'best_model.pth'))
            print(f"Saved best model with PSNR: {val_psnr:.2f} dB\n")
        
        # Save checkpoint every 50 epochs
        if (epoch + 1) % 50 == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'entropy_model_state_dict': entropy_model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_psnr': val_psnr,
                'lambda': config_lambda
            }, os.path.join(checkpoint_dir, f'checkpoint_epoch_{epoch+1}.pth'))
    
    print(f"Training completed! Best validation PSNR: {best_val_psnr:.2f} dB")


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Train ICMDL Image Compression Model')
    parser.add_argument('--data', type=str, default=r'\dataset\256X256IMAGES\images',
                       help='Path to training data (directory or .txt file with image paths)')
    parser.add_argument('--lambda_val', type=float, default=0.0025,
                       help='Lambda value for rate-distortion trade-off (default: use all from config)')
    args = parser.parse_args()
    
    # Train with specified lambda or all lambdas
    lambdas_to_train = [args.lambda_val] if args.lambda_val is not None else Config.lambdas
    
    for lambda_val in lambdas_to_train:
        print(f"\n{'='*80}")
        print(f"Training with λ = {lambda_val}")
        print(f"{'='*80}\n")
        train(config_lambda=lambda_val, data_source=args.data)
