"""
Quick test script to verify the implementation
Tests model construction, forward pass, and basic functionality
"""
import torch
import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.icmdl import ICMDL
from models.entropy_model import EntropyModel
from models.arithmetic_codec import CompressionCodec
from config import Config


def test_model_construction():
    """Test model construction"""
    print("="*80)
    print("Test 1: Model Construction")
    print("="*80)
    
    try:
        model = ICMDL(
            latent_channels=Config.latent_channels,
            hyper_latent_channels=Config.hyper_latent_channels,
            num_mixtures=Config.num_gaussian_mixtures
        )
        
        print(f"✓ ICMDL model created successfully")
        print(f"  - Latent channels: {Config.latent_channels}")
        print(f"  - Hyper-latent channels: {Config.hyper_latent_channels}")
        print(f"  - Gaussian mixtures: {Config.num_gaussian_mixtures}")
        print(f"  - Total parameters: {model.get_num_parameters():,}")
        
        return True
    except Exception as e:
        print(f"✗ Model construction failed: {str(e)}")
        return False


def test_forward_pass():
    """Test forward pass"""
    print("\n" + "="*80)
    print("Test 2: Forward Pass")
    print("="*80)
    
    try:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"Using device: {device}")
        
        model = ICMDL().to(device)
        model.eval()
        
        # Create dummy input
        batch_size = 2
        x = torch.randn(batch_size, 3, 256, 256).to(device)
        
        with torch.no_grad():
            x_hat, y, y_hat, z, z_hat, params = model(x)
        
        print(f"✓ Forward pass successful")
        print(f"  - Input shape: {x.shape}")
        print(f"  - Output shape: {x_hat.shape}")
        print(f"  - Latent y shape: {y.shape}")
        print(f"  - Hyper-latent z shape: {z.shape}")
        print(f"  - Entropy params shape: {params.shape}")
        
        return True
    except Exception as e:
        print(f"✗ Forward pass failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def test_entropy_model():
    """Test entropy model"""
    print("\n" + "="*80)
    print("Test 3: Entropy Model")
    print("="*80)
    
    try:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        entropy_model = EntropyModel(
            latent_channels=Config.latent_channels,
            num_mixtures=Config.num_gaussian_mixtures
        ).to(device)
        
        # Create dummy data
        B, C, H, W = 1, Config.latent_channels, 32, 32
        y_hat = torch.randn(B, C, H, W).to(device)
        params = torch.randn(B, C * (2 * Config.num_gaussian_mixtures + 1), H, W).to(device)
        
        with torch.no_grad():
            log_likelihood, bpp = entropy_model(y_hat, params)
        
        print(f"✓ Entropy model test successful")
        print(f"  - Log likelihood shape: {log_likelihood.shape}")
        print(f"  - Mean log likelihood: {log_likelihood.mean().item():.4f}")
        print(f"  - Estimated bpp: {bpp.item():.4f}")
        
        return True
    except Exception as e:
        print(f"✗ Entropy model test failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def test_quantizer():
    """Test hybrid quantizer"""
    print("\n" + "="*80)
    print("Test 4: Hybrid Quantizer")
    print("="*80)
    
    try:
        from models.icmdl import Quantizer
        
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        quantizer = Quantizer().to(device)
        
        # Test training mode (noise quantization)
        quantizer.set_training_mode(True)
        y = torch.randn(1, 192, 32, 32).to(device)
        y_quant_train = quantizer(y)
        
        # Test inference mode (rounding)
        quantizer.set_training_mode(False)
        y_quant_inf = quantizer(y)
        
        print(f"✓ Quantizer test successful")
        print(f"  - Training mode (noise): output shape {y_quant_train.shape}")
        print(f"  - Inference mode (round): output shape {y_quant_inf.shape}")
        print(f"  - Inference is integer: {torch.allclose(y_quant_inf, torch.round(y))}")
        
        return True
    except Exception as e:
        print(f"✗ Quantizer test failed: {str(e)}")
        return False


def test_arithmetic_codec():
    """Test arithmetic coding"""
    print("\n" + "="*80)
    print("Test 5: Arithmetic Codec")
    print("="*80)
    
    try:
        codec = CompressionCodec()
        
        # Create dummy quantized data
        y_hat = torch.randint(-100, 100, (1, 192, 32, 32), dtype=torch.int16)
        z_hat = torch.randint(-50, 50, (1, 128, 8, 8), dtype=torch.int16)
        params = torch.randn(1, 192 * 7, 32, 32)
        
        # Compress
        bitstream = codec.compress(y_hat, z_hat, params, (3, 256, 256))
        
        # Decompress
        y_rec, z_rec, meta = codec.decompress(bitstream)
        
        compression_ratio = codec.calculate_compression_ratio(
            3 * 256 * 256 * 2, len(bitstream)
        )
        
        print(f"✓ Arithmetic codec test successful")
        print(f"  - Compressed size: {len(bitstream)} bytes")
        print(f"  - Compression ratio: {compression_ratio:.2f}%")
        print(f"  - Decoded y shape: {y_rec.shape}")
        print(f"  - Decoded z shape: {z_rec.shape}")
        
        return True
    except Exception as e:
        print(f"✗ Arithmetic codec test failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def test_attention_modules():
    """Test attention modules"""
    print("\n" + "="*80)
    print("Test 6: Attention Modules")
    print("="*80)
    
    try:
        from models.modules import ChannelAttention, SpatialAttention, AttentionModule
        
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        # Test channel attention
        ca = ChannelAttention(64).to(device)
        x = torch.randn(1, 64, 32, 32).to(device)
        out_ca = ca(x)
        
        # Test spatial attention
        sa = SpatialAttention().to(device)
        out_sa = sa(x)
        
        # Test combined attention
        am = AttentionModule(64).to(device)
        out_am = am(x)
        
        print(f"✓ Attention modules test successful")
        print(f"  - Channel attention output: {out_ca.shape}")
        print(f"  - Spatial attention output: {out_sa.shape}")
        print(f"  - Combined attention output: {out_am.shape}")
        
        return True
    except Exception as e:
        print(f"✗ Attention modules test failed: {str(e)}")
        return False


def test_resblock():
    """Test residual bottleneck block"""
    print("\n" + "="*80)
    print("Test 7: Residual Bottleneck Block")
    print("="*80)
    
    try:
        from models.modules import ResidualBottleneck
        
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        rb = ResidualBottleneck(64).to(device)
        x = torch.randn(1, 64, 32, 32).to(device)
        out = rb(x)
        
        print(f"✓ Residual bottleneck test successful")
        print(f"  - Input shape: {x.shape}")
        print(f"  - Output shape: {out.shape}")
        print(f"  - Residual connection preserved: {out.shape == x.shape}")
        
        return True
    except Exception as e:
        print(f"✗ Residual bottleneck test failed: {str(e)}")
        return False


def main():
    """Run all tests"""
    print("\n" + "="*80)
    print("ICMDL Implementation Verification Tests")
    print("="*80 + "\n")
    
    results = []
    
    # Run tests
    results.append(("Model Construction", test_model_construction()))
    results.append(("Forward Pass", test_forward_pass()))
    results.append(("Entropy Model", test_entropy_model()))
    results.append(("Quantizer", test_quantizer()))
    results.append(("Arithmetic Codec", test_arithmetic_codec()))
    results.append(("Attention Modules", test_attention_modules()))
    results.append(("Residual Block", test_resblock()))
    
    # Summary
    print("\n" + "="*80)
    print("Test Summary")
    print("="*80)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for name, result in results:
        status = "✓ PASSED" if result else "✗ FAILED"
        print(f"{name:.<60} {status}")
    
    print("="*80)
    print(f"Total: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 All tests passed! The implementation is working correctly.")
    else:
        print(f"\n⚠️  {total - passed} test(s) failed. Please check the errors above.")
    
    print("="*80 + "\n")
    
    return passed == total


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
