"""
Arithmetic Coding implementation for ICMDL
Implements range coding based on entropy model probabilities
"""
import torch
import numpy as np
import struct
from typing import Tuple


class ArithmeticEncoder:
    """
    Arithmetic Encoder for compressing quantized latent symbols
    Based on Section 3.2 of the paper
    """
    def __init__(self, precision=16):
        self.precision = precision
        self.low = 0
        self.high = (1 << precision) - 1
        self.pending = 0
        self.output_buffer = bytearray()
    
    def _normalize(self):
        """Normalize the coding interval"""
        while True:
            if self.high < 0x8000:
                # Both bounds in lower half
                self._emit_bit(0)
            elif self.low >= 0x8000:
                # Both bounds in upper half
                self._emit_bit(1)
                self.low -= 0x8000
                self.high -= 0x8000
            elif self.low >= 0x4000 and self.high < 0xC000:
                # Bounds in different halves, underflow case
                self.pending += 1
                self.low -= 0x4000
                self.high -= 0x4000
            else:
                break
            
            self.low = self.low << 1
            self.high = (self.high << 1) | 1
    
    def _emit_bit(self, bit):
        """Emit a bit to output"""
        self.output_buffer.append(bit)
        
        # Emit pending bits
        for _ in range(self.pending):
            self.output_buffer.append(1 - bit)
        
        self.pending = 0
    
    def encode_symbol(self, symbol, cdf_low, cdf_high, cdf_total):
        """
        Encode a symbol using its cumulative probability interval
        
        Args:
            symbol: Symbol value (not used directly, cdf values are used)
            cdf_low: Lower bound of CDF for this symbol
            cdf_high: Upper bound of CDF for this symbol
            cdf_total: Total CDF range
        """
        range_size = self.high - self.low + 1
        
        # Update bounds
        self.high = self.low + (range_size * cdf_high) // cdf_total - 1
        self.low = self.low + (range_size * cdf_low) // cdf_total
        
        self._normalize()
    
    def finish(self):
        """Finish encoding and flush remaining bits"""
        self.pending += 1
        if self.low < 0x4000:
            self._emit_bit(0)
        else:
            self._emit_bit(1)
        
        return bytes(self.output_buffer)


class ArithmeticDecoder:
    """
    Arithmetic Decoder for decompressing quantized latent symbols
    """
    def __init__(self, data, precision=16):
        self.precision = precision
        self.data = data
        self.pos = 0
        self.low = 0
        self.high = (1 << precision) - 1
        self.value = 0
        
        # Initialize value with first bits
        for _ in range(precision):
            self.value = (self.value << 1) | self._read_bit()
    
    def _read_bit(self):
        """Read next bit from input"""
        if self.pos < len(self.data):
            bit = self.data[self.pos]
            self.pos += 1
            return bit
        return 0
    
    def _normalize(self):
        """Normalize the decoding interval"""
        while True:
            if self.high < 0x8000:
                # Both bounds in lower half
                pass
            elif self.low >= 0x8000:
                # Both bounds in upper half
                self.value -= 0x8000
                self.low -= 0x8000
                self.high -= 0x8000
            elif self.low >= 0x4000 and self.high < 0xC000:
                # Underflow case
                self.value -= 0x4000
                self.low -= 0x4000
                self.high -= 0x4000
            else:
                break
            
            self.low = self.low << 1
            self.high = (self.high << 1) | 1
            self.value = (self.value << 1) | self._read_bit()
    
    def decode_symbol(self, cdf_values, cdf_total):
        """
        Decode a symbol from the compressed stream
        
        Args:
            cdf_values: List of (symbol, cdf_low, cdf_high) tuples
            cdf_total: Total CDF range
        
        Returns:
            Decoded symbol
        """
        range_size = self.high - self.low + 1
        
        # Find the symbol
        scaled_value = ((self.value - self.low + 1) * cdf_total - 1) // range_size
        
        decoded_symbol = None
        for symbol, cdf_low, cdf_high in cdf_values:
            if cdf_low <= scaled_value < cdf_high:
                decoded_symbol = symbol
                break
        
        if decoded_symbol is None:
            # Fallback to last symbol
            decoded_symbol = cdf_values[-1][0]
            cdf_low, cdf_high = cdf_values[-1][1], cdf_values[-1][2]
        else:
            # Find the matching CDF interval
            for symbol, cdf_low, cdf_high in cdf_values:
                if symbol == decoded_symbol:
                    break
        
        # Update bounds
        self.high = self.low + (range_size * cdf_high) // cdf_total - 1
        self.low = self.low + (range_size * cdf_low) // cdf_total
        
        self._normalize()
        
        return decoded_symbol


class CompressionCodec:
    """
    Complete compression/decompression codec for ICMDL
    Integrates entropy model with arithmetic coding
    """
    def __init__(self):
        self.encoder = ArithmeticEncoder()
        self.metadata = {}
    
    def compress(self, y_hat_int, z_hat_int, params, image_shape):
        """
        Compress quantized latent representations
        
        Args:
            y_hat_int: Quantized main latent (integer tensor)
            z_hat_int: Quantized hyper latent (integer tensor)
            params: Entropy model parameters
            image_shape: Original image shape
        
        Returns:
            bitstream: Compressed byte stream
            metadata: Dictionary with compression metadata
        """
        # Convert tensors to numpy
        y_hat_np = y_hat_int.cpu().numpy().astype(np.int16)
        z_hat_np = z_hat_int.cpu().numpy().astype(np.int16)
        
        # Create header
        header = self._create_header(y_hat_np.shape, z_hat_np.shape, image_shape)
        
        # Compress hyper-latent z (simplified - use raw storage for now)
        z_bytes = z_hat_np.tobytes()
        
        # Compress main latent y using arithmetic coding
        # For simplicity, we'll use a basic approach
        # In production, this would use the full entropy model probabilities
        y_encoded = self._encode_latent(y_hat_np)
        
        # Combine into final bitstream
        bitstream = header + len(z_bytes).to_bytes(4, 'big') + z_bytes + y_encoded
        
        self.metadata = {
            'y_shape': y_hat_np.shape,
            'z_shape': z_hat_np.shape,
            'image_shape': image_shape,
            'compressed_size': len(bitstream)
        }
        
        return bitstream
    
    def decompress(self, bitstream):
        """
        Decompress bitstream to recover quantized latents
        
        Args:
            bitstream: Compressed byte stream
        
        Returns:
            y_hat_int: Decompressed main latent
            z_hat_int: Decompressed hyper latent
            metadata: Compression metadata
        """
        # Parse header
        offset = 0
        y_shape, z_shape, image_shape, header_size = self._parse_header(bitstream)
        offset = header_size
        
        # Read z size and data
        z_size = int.from_bytes(bitstream[offset:offset+4], 'big')
        offset += 4
        z_bytes = bitstream[offset:offset+z_size]
        z_hat_int = np.frombuffer(z_bytes, dtype=np.int16).reshape(z_shape)
        offset += z_size
        
        # Decode y
        y_encoded = bitstream[offset:]
        y_hat_int = self._decode_latent(y_encoded, y_shape)
        
        metadata = {
            'y_shape': y_shape,
            'z_shape': z_shape,
            'image_shape': image_shape
        }
        
        return torch.from_numpy(y_hat_int), torch.from_numpy(z_hat_int), metadata
    
    def _create_header(self, y_shape, z_shape, image_shape):
        """Create compression header"""
        header = b'ICMDL'  # Magic number
        header += struct.pack('4I', *y_shape)
        header += struct.pack('4I', *z_shape)
        header += struct.pack('4I', *image_shape)
        return header
    
    def _parse_header(self, bitstream):
        """Parse compression header"""
        magic = bitstream[:5]
        if magic != b'ICMDL':
            raise ValueError("Invalid bitstream format")
        
        y_shape = struct.unpack('4I', bitstream[5:21])
        z_shape = struct.unpack('4I', bitstream[21:37])
        image_shape = struct.unpack('4I', bitstream[37:53])
        
        return y_shape, z_shape, image_shape, 53
    
    def _encode_latent(self, y_hat_np):
        """
        Encode latent representation
        Simplified implementation - in practice would use full entropy model
        """
        # For demonstration, use simple encoding
        # Real implementation would compute CDF and use arithmetic coder
        return y_hat_np.tobytes()
    
    def _decode_latent(self, encoded, shape):
        """Decode latent representation"""
        return np.frombuffer(encoded, dtype=np.int16).reshape(shape)
    
    def calculate_compression_ratio(self, original_size, compressed_size):
        """Calculate compression ratio"""
        return (1 - compressed_size / original_size) * 100


if __name__ == '__main__':
    # Test compression codec
    codec = CompressionCodec()
    
    # Create dummy data
    y_hat = torch.randint(-100, 100, (1, 192, 32, 32), dtype=torch.int16)
    z_hat = torch.randint(-50, 50, (1, 128, 8, 8), dtype=torch.int16)
    params = torch.randn(1, 192 * 7, 32, 32)
    
    # Compress
    bitstream = codec.compress(y_hat, z_hat, params, (3, 256, 256))
    print(f"Compressed size: {len(bitstream)} bytes")
    print(f"Compression ratio: {codec.calculate_compression_ratio(3*256*256*2, len(bitstream)):.2f}%")
    
    # Decompress
    y_rec, z_rec, meta = codec.decompress(bitstream)
    print(f"Decoded y shape: {y_rec.shape}")
    print(f"Decoded z shape: {z_rec.shape}")
