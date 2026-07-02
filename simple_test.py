"""
Simple test script for ICMDL compression and reconstruction
Supports CPU/GPU inference
"""
import torch
import numpy as np
from PIL import Image
import os
import sys
import time
from tqdm import tqdm
import json

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.icmdl import ICMDL
from config import Config


def calculate_psnr(original, reconstructed):
    """Calculate PSNR between two images"""
    original = np.clip(original, 0, 1)
    reconstructed = np.clip(reconstructed, 0, 1)
    
    mse = np.mean((original - reconstructed) ** 2)
    if mse == 0:
        return 100.0
    psnr = 20 * np.log10(1.0 / np.sqrt(mse))
    return psnr


def calculate_ssim(original, reconstructed):
    """Calculate SSIM (simplified version)"""
    try:
        from skimage.metrics import structural_similarity
        original_gray = 0.299 * original[:, :, 0] + 0.587 * original[:, :, 1] + 0.114 * original[:, :, 2]
        reconstructed_gray = 0.299 * reconstructed[:, :, 0] + 0.587 * reconstructed[:, :, 1] + 0.114 * reconstructed[:, :, 2]
        ssim = structural_similarity(original_gray, reconstructed_gray, data_range=1.0)
        return ssim
    except:
        return 0.0


def compress_and_reconstruct(model, image_path, device='cpu', save_compressed=False, compressed_dir=None):
    """
    Compress and reconstruct a single image
    
    Args:
        model: Trained ICMDL model
        image_path: Path to input image
        device: Computing device (cpu or cuda)
        save_compressed: Whether to save compressed data
        compressed_dir: Directory to save compressed files
    
    Returns:
        original: Original image array
        reconstructed: Reconstructed image array
        metrics: Dictionary with PSNR, SSIM, MSE
        bpp: Bits per pixel (estimated)
        compress_time: Compression time in seconds
        decompress_time: Decompression time in seconds
        compressed_size: Size of compressed data in bytes (if saved)
    """
    # Load image
    img = Image.open(image_path).convert('RGB')
    img_array = np.array(img).astype(np.float32) / 255.0
    
    # Convert to tensor
    img_tensor = torch.from_numpy(img_array).permute(2, 0, 1).unsqueeze(0).to(device)
    
    # ===== COMPRESSION =====
    model.eval()
    start_time = time.time()
    
    with torch.no_grad():
        # Encode
        y, z = model.encode(img_tensor)
        
        # Quantize (inference mode - use rounding)
        y_hat = torch.round(y)
        z_hat = torch.round(z)
        
        # Get entropy parameters
        params = model.hyper_decoder(z_hat)
    
    compress_time = time.time() - start_time
    
    # Calculate estimated bpp (bits per pixel)
    # This is a rough estimate based on the number of quantized values
    B, C, H, W = y_hat.shape
    _, _, ZH, ZW = z_hat.shape
    
    # Count bits needed for y_hat and z_hat (simplified estimation)
    # In practice, arithmetic coding would achieve close to entropy
    y_bits = H * W * C * 16  # Assume 16 bits per value after quantization
    z_bits = ZH * ZW * model.hyper_latent_channels * 16
    total_bits = y_bits + z_bits
    
    pixels = img_array.shape[0] * img_array.shape[1]
    bpp = total_bits / pixels
    
    # Save compressed data if requested
    compressed_size = 0
    if save_compressed and compressed_dir:
        base_name = os.path.basename(image_path)
        name_without_ext = os.path.splitext(base_name)[0]
        compressed_file = os.path.join(compressed_dir, f"{name_without_ext}.npz")
        
        # Save quantized latent representations
        np.savez_compressed(
            compressed_file,
            y_hat=y_hat.cpu().numpy(),
            z_hat=z_hat.cpu().numpy(),
            shape=img_array.shape
        )
        compressed_size = os.path.getsize(compressed_file)
    
    # ===== DECOMPRESSION =====
    start_time = time.time()
    
    with torch.no_grad():
        # Decode
        x_hat = model.decode(y_hat)
    
    decompress_time = time.time() - start_time
    
    # Convert to numpy
    reconstructed = x_hat.squeeze(0).permute(1, 2, 0).cpu().numpy()
    reconstructed = np.clip(reconstructed, 0, 1)
    
    # Calculate metrics
    psnr = calculate_psnr(img_array, reconstructed)
    ssim = calculate_ssim(img_array, reconstructed)
    mse = np.mean((img_array - reconstructed) ** 2)
    
    metrics = {
        'psnr': psnr,
        'ssim': ssim,
        'mse': mse
    }
    
    return img_array, reconstructed, metrics, bpp, compress_time, decompress_time, compressed_size


def test_compression(model_path, test_dir, save_dir='./data/results', device='cpu'):
    """
    Test compression and reconstruction on a directory of images
    
    Args:
        model_path: Path to trained model checkpoint
        test_dir: Directory containing test images
        save_dir: Directory to save results
        device: Computing device
    """
    print("="*80)
    print("ICMDL Compression Model Testing")
    print("="*80)
    print(f"Model: {model_path}")
    print(f"Test directory: {test_dir}")
    print(f"Device: {device}")
    print("="*80)
    
    # Load model
    print("\nLoading model...")
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model = ICMDL(
        latent_channels=Config.latent_channels,
        hyper_latent_channels=Config.hyper_latent_channels,
        num_mixtures=Config.num_gaussian_mixtures
    ).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    print(f"Model loaded successfully!")
    print(f"Parameters: {model.get_num_parameters():,}")
    
    # Scan test images
    import glob
    image_extensions = ['*.png', '*.jpg', '*.jpeg', '*.bmp', '*.tif', '*.tiff']
    test_images = []
    for ext in image_extensions:
        test_images.extend(glob.glob(os.path.join(test_dir, ext)))
    
    if not test_images:
        print(f"\nNo images found in {test_dir}")
        return
    
    print(f"\nFound {len(test_images)} test images")
    print(f"Starting compression and reconstruction...\n")
    
    # Create save directories
    os.makedirs(save_dir, exist_ok=True)
    recon_dir = os.path.join(save_dir, 'reconstructed')
    comp_dir = os.path.join(save_dir, 'comparison')
    compressed_dir = os.path.join(save_dir, 'compressed')
    os.makedirs(recon_dir, exist_ok=True)
    os.makedirs(comp_dir, exist_ok=True)
    os.makedirs(compressed_dir, exist_ok=True)
    
    # Process each image
    all_metrics = {
        'psnr': [],
        'ssim': [],
        'mse': [],
        'bpp': [],
        'compress_time': [],
        'decompress_time': [],
        'compressed_size': []
    }
    
    for idx, img_path in enumerate(tqdm(test_images, desc="Processing")):
        try:
            # Compress and reconstruct (save compressed files)
            original, reconstructed, metrics, bpp, comp_time, decomp_time, comp_size = \
                compress_and_reconstruct(model, img_path, device, 
                                        save_compressed=True, 
                                        compressed_dir=compressed_dir)
            
            # Store metrics
            all_metrics['psnr'].append(metrics['psnr'])
            all_metrics['ssim'].append(metrics['ssim'])
            all_metrics['mse'].append(metrics['mse'])
            all_metrics['bpp'].append(bpp)
            all_metrics['compress_time'].append(comp_time)
            all_metrics['decompress_time'].append(decomp_time)
            all_metrics['compressed_size'].append(comp_size)
            
            # Save reconstructed image
            base_name = os.path.basename(img_path)
            name_without_ext = os.path.splitext(base_name)[0]
            
            recon_img = Image.fromarray((reconstructed * 255).astype(np.uint8))
            recon_img.save(os.path.join(recon_dir, f"{name_without_ext}_recon.png"))
            
            # Save comparison image (original | reconstructed)
            orig_uint8 = (original * 255).astype(np.uint8)
            recon_uint8 = (reconstructed * 255).astype(np.uint8)
            comparison = np.hstack([orig_uint8, recon_uint8])
            comp_img = Image.fromarray(comparison)
            comp_img.save(os.path.join(comp_dir, f"{name_without_ext}_comp.png"))
            
        except Exception as e:
            print(f"\nError processing {img_path}: {str(e)}")
            import traceback
            traceback.print_exc()
            continue
    
    # Calculate average metrics
    avg_metrics = {
        'avg_psnr': float(np.mean(all_metrics['psnr'])),
        'std_psnr': float(np.std(all_metrics['psnr'])),
        'avg_ssim': float(np.mean(all_metrics['ssim'])),
        'std_ssim': float(np.std(all_metrics['ssim'])),
        'avg_mse': float(np.mean(all_metrics['mse'])),
        'avg_bpp': float(np.mean(all_metrics['bpp'])),
        'avg_compress_time': float(np.mean(all_metrics['compress_time'])),
        'avg_decompress_time': float(np.mean(all_metrics['decompress_time'])),
        'avg_compressed_size': float(np.mean(all_metrics['compressed_size']))
    }
    
    # Print results
    print("\n" + "="*80)
    print("Testing Results Summary")
    print("="*80)
    print(f"Images processed: {len(all_metrics['psnr'])}")
    print(f"\nQuality Metrics:")
    print(f"  Average PSNR:     {avg_metrics['avg_psnr']:.2f} ± {avg_metrics['std_psnr']:.2f} dB")
    print(f"  Average SSIM:     {avg_metrics['avg_ssim']:.4f} ± {avg_metrics['std_ssim']:.4f}")
    print(f"  Average MSE:      {avg_metrics['avg_mse']:.6f}")
    print(f"\nCompression Metrics:")
    print(f"  Average bpp:      {avg_metrics['avg_bpp']:.4f} (estimated)")
    print(f"  Avg compressed size: {avg_metrics['avg_compressed_size']/1024:.2f} KB/image")
    print(f"\nPerformance:")
    print(f"  Avg Compress:     {avg_metrics['avg_compress_time']*1000:.2f} ms/image")
    print(f"  Avg Decompress:   {avg_metrics['avg_decompress_time']*1000:.2f} ms/image")
    print("="*80)
    
    # Save metrics to JSON
    metrics_file = os.path.join(save_dir, 'test_metrics.json')
    with open(metrics_file, 'w', encoding='utf-8') as f:
        json.dump({
            'average_metrics': avg_metrics,
            'individual_results': [
                {
                    'image': os.path.basename(test_images[i]),
                    'psnr': float(all_metrics['psnr'][i]),
                    'ssim': float(all_metrics['ssim'][i]),
                    'mse': float(all_metrics['mse'][i]),
                    'bpp': float(all_metrics['bpp'][i]),
                    'compressed_size_bytes': int(all_metrics['compressed_size'][i]),
                    'compressed_size_kb': float(all_metrics['compressed_size'][i] / 1024)
                }
                for i in range(len(all_metrics['psnr']))
            ]
        }, f, indent=2, ensure_ascii=False)
    
    print(f"\nResults saved to: {save_dir}")
    print(f"Metrics saved to: {metrics_file}")
    
    return avg_metrics


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Test ICMDL Compression Model')
    parser.add_argument('--model_path', type=str, 
                       default='./checkpoints/lambda_0.0018/best_model.pth',
                       help='Path to trained model checkpoint')
    parser.add_argument('--test_dir', type=str, 
                       default='./data/test',
                       help='Directory containing test images')
    parser.add_argument('--save_dir', type=str,
                       default='./data/results',
                       help='Directory to save results')
    parser.add_argument('--device', type=str, default='cpu',
                       help='Device to use (cpu or cuda)')
    args = parser.parse_args()
    
    # Run test
    test_compression(
        model_path=args.model_path,
        test_dir=args.test_dir,
        save_dir=args.save_dir,
        device=args.device
    )
