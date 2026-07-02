
An End-to-End Deep Learning Image Compression Method for Satellite Images based on Entropy Model

## Key Features

- ✅ **Residual Bottleneck Network** - Efficient feature extraction with 75% reduction in computational cost
- ✅ **Attention Mechanism** - Combined channel and spatial attention
- ✅ **Hyperprior Model** - Hierarchical probability modeling
- ✅ **Gaussian Mixture Entropy Model** - CDF-based discrete likelihood computation
- ✅ **Checkerboard Context** - Parallel probability estimation
- ✅ **Hybrid Quantization Strategy** - Noise quantization during training, uniform scalar quantization during inference
- ✅ **Supports Any RGB Image** - Not limited to specific datasets

## Project Structure

```
ImageCompressionMethod/
├── models/                      # Model definitions
│   ├── modules.py              # Basic modules (ResBlock, Attention, etc.)
│   ├── icmdl.py                # Main model (Encoder, Decoder, HyperPrior)
│   ├── entropy_model.py        # Entropy model (GMM-CDF, Checkerboard)
│   └── arithmetic_codec.py     # Arithmetic codec
├── config.py                    # Configuration file
├── train.py                     # Training script
├── simple_test.py              # Testing and evaluation script
├── data_processing.py          # Data processing tools (VIIRS HDF5, synthetic data)
└── requirements.txt            # Dependencies
```

## Quick Start

### Requirements

- Python >= 3.8
- PyTorch >= 2.1.0
- CUDA >= 12.1 (recommended for GPU training)

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Train the Model

```bash
# Train with default configuration for a single lambda value
python train.py --data /path/to/your/images --lambda_val 0.0025

# Train using all images in a directory
python train.py --data ./datasets/natural_images

# Train using a file list (create train.txt containing all image paths)
python train.py --data ./train.txt

# Quick test with synthetic data (no data preparation needed)
python train.py
```

**Supported Input Formats:** PNG, JPG, JPEG, BMP, TIFF (automatically converted to RGB)

### Test the Model

```bash
# Test compression performance
python simple_test.py --model_path ./checkpoints/lambda_0.0018/best_model.pth \
                      --test_dir ./data/test \
                      --save_dir ./data/results
```

Output includes:
- Reconstructed images (`results/reconstructed/`)
- Comparison images (`results/comparison/`, original|reconstructed)
- Compressed files (`results/compressed/`, .npz format)
- Evaluation metrics (`results/test_metrics.json`)

### Single Image Compression Example

```python
from models.icmdl import ICMDL
import torch
from PIL import Image
import numpy as np

# Load model
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = ICMDL().to(device)
checkpoint = torch.load('checkpoints/bak_lambda_0.0018/best_model.pth', weights_only=False)
model.load_state_dict(checkpoint['model_state_dict'])

# Load image
img = Image.open('test.png').convert('RGB')
img_array = np.array(img).astype(np.float32) / 255.0
img_tensor = torch.from_numpy(img_array).permute(2, 0, 1).unsqueeze(0).to(device)

# Encode
model.eval()
with torch.no_grad():
    y, z = model.encode(img_tensor)
    y_hat = torch.round(y)
    x_hat = model.decode(y_hat)

# Save reconstructed image
reconstructed = x_hat.squeeze(0).permute(1, 2, 0).cpu().numpy()
reconstructed = np.clip(reconstructed, 0, 1)
Image.fromarray((reconstructed * 255).astype(np.uint8)).save('reconstructed.png')
```

## Core Architecture

### Encoder (Analysis Transform)

```
Input (3×256×256)
    ↓
Conv2d(3→128, 5×5, stride=2) + 3×ResBlock
    ↓
Conv2d(128→192, 5×5, stride=2) + 3×ResBlock + Attention
    ↓
Conv2d(192→256, 5×5, stride=2) + 3×ResBlock + Conv2d(256→192) + Attention
    ↓
Latent Representation y (192×32×32)
```

### Decoder (Synthesis Transform)

```
Latent y_hat (192×32×32)
    ↓
Attention + DeConv2d(192→256) + 3×ResBlock
    ↓
Attention + DeConv2d(256→192) + 3×ResBlock
    ↓
Attention + DeConv2d(192→128) + DeConv2d(128→3)
    ↓
Reconstructed Image (3×256×256)
```

### Key Technologies

**1. Residual Bottleneck Network**
- 1×1 convolution compresses channels to 1/4
- 3×3 convolution extracts spatial features
- 1×1 convolution restores channel count
- Residual connections ensure gradient flow

**2. Hybrid Quantization Strategy**
- **Training Phase**: Add uniform noise U(-0.5, 0.5) to maintain differentiable gradients
- **Inference Phase**: Use round() operation for discrete quantization

**3. Rate-Distortion Optimization**
- Loss function: L = D + λ × R
- D: Distortion (MSE)
- R: Bit rate (bpp)
- λ: Trade-off parameter `[0.0018, 0.0035, 0.0067, 0.0130, 0.0250]`

**4. Patch Processing**
- For large images (e.g., 1200×1200 pixels):
  1. Crop into 256×256 patches
  2. Compress each patch independently
  3. Stitch decompressed patches to restore full image

## Configuration

Edit `config.py` to modify training parameters:

```python
class Config:
    # Model parameters
    latent_channels = 192
    hyper_latent_channels = 128
    num_gaussian_mixtures = 3
    
    # Training parameters
    epochs = 300
    batch_size = 16
    initial_lr = 1e-4
    
    # Lambda values (rate-distortion trade-off)
    lambdas = [0.0018, 0.0035, 0.0067, 0.0130, 0.0250]
    
    # Data parameters
    image_size = 256
    num_channels = 3
```

## FAQ

### Q: How to train on my own dataset?

A: 
1. Prepare an image folder (PNG/JPG/BMP/TIFF)
2. Run `python train.py --data /path/to/images`
3. Adjust parameters in `config.py` as needed

### Q: How long does training take?

A: On an RTX 4090 GPU with 1000 training images, 300 epochs takes less than 1 day. You can use a smaller dataset for quick validation.

### Q: How to handle images larger than 256×256?

A: Images are automatically resized to 256×256 during training. To preserve full resolution, use the `crop_to_patches()` method in `data_processing.py` to split images.

### Q: What is the memory footprint of the model?

A: The full model has approximately 150MB of parameters. Training with batch_size=16 requires about 8-12GB VRAM. Inference for a single image requires less than 1GB VRAM.

### Q: What data types are supported?

A: Supports any RGB images, including:
- Natural images (Kodak, ImageNet, etc.)
- Medical images (MRI, CT, X-ray, etc.)
- Remote sensing images (VIIRS, Landsat, etc.)
- Industrial inspection images
- Artistic paintings, etc.

## License

This project is for academic research purposes only.
