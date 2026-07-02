"""
VIIRS Satellite Data Preprocessing
Handles HDF5 format VIIRS data extraction and preparation
Based on Section 4.1 of the paper
"""
import h5py
import numpy as np
from PIL import Image
import os
import glob
from tqdm import tqdm


class VIIRSDataProcessor:
    """
    Process VIIRS satellite data from HDF5 format
    Extracts M3, M4, M5 bands corresponding to RGB channels
    """
    
    def __init__(self, data_dir='./data/viirs'):
        self.data_dir = data_dir
        # Scale and offset for M3, M4, M5 bands (example values)
        self.band_scales = {
            'M3': 1.0,
            'M4': 1.0,
            'M5': 1.0
        }
        self.band_offsets = {
            'M3': 0.0,
            'M4': 0.0,
            'M5': 0.0
        }
    
    def extract_bands(self, hdf5_file):
        """
        Extract M3, M4, M5 bands from VIIRS HDF5 file
        
        Args:
            hdf5_file: Path to HDF5 file
        
        Returns:
            rgb_data: Combined RGB data (H, W, 3)
        """
        try:
            with h5py.File(hdf5_file, 'r') as f:
                # List all datasets (adjust keys based on actual VIIRS structure)
                print(f"Datasets in {hdf5_file}:")
                for key in f.keys():
                    print(f"  - {key}")
                
                # Extract M3, M4, M5 bands
                # Note: Adjust dataset paths based on actual VIIRS HDF5 structure
                m3_key = 'SurfReflect_M3_1' if 'SurfReflect_M3_1' in f else None
                m4_key = 'SurfReflect_M4_1' if 'SurfReflect_M4_1' in f else None
                m5_key = 'SurfReflect_M5_1' if 'SurfReflect_M5_1' in f else None
                
                if not all([m3_key, m4_key, m5_key]):
                    print("Warning: Not all required bands found in HDF5 file")
                    return None
                
                m3_data = f[m3_key][:]
                m4_data = f[m4_key][:]
                m5_data = f[m5_key][:]
                
                # Apply scale and offset
                m3_data = m3_data * self.band_scales['M3'] + self.band_offsets['M3']
                m4_data = m4_data * self.band_scales['M4'] + self.band_offsets['M4']
                m5_data = m5_data * self.band_scales['M5'] + self.band_offsets['M5']
                
                # Stack into RGB
                rgb_data = np.stack([m5_data, m4_data, m3_data], axis=-1)  # M5=R, M4=G, M3=B
                
                # Normalize to [0, 1]
                min_val = rgb_data.min()
                max_val = rgb_data.max()
                if max_val > min_val:
                    rgb_data = (rgb_data - min_val) / (max_val - min_val)
                
                return rgb_data
                
        except Exception as e:
            print(f"Error extracting bands from {hdf5_file}: {str(e)}")
            return None
    
    def crop_to_patches(self, image, patch_size=256):
        """
        Crop large image into smaller patches
        
        Args:
            image: Input image (H, W, C)
            patch_size: Size of each patch
        
        Returns:
            patches: List of image patches
        """
        h, w, c = image.shape
        patches = []
        
        for i in range(0, h - patch_size + 1, patch_size):
            for j in range(0, w - patch_size + 1, patch_size):
                patch = image[i:i+patch_size, j:j+patch_size, :]
                patches.append(patch)
        
        return patches
    
    def process_hdf5_directory(self, output_dir='./data/processed'):
        """
        Process all HDF5 files in directory
        
        Args:
            output_dir: Directory to save processed patches
        """
        os.makedirs(output_dir, exist_ok=True)
        
        hdf5_files = glob.glob(os.path.join(self.data_dir, '*.h5'))
        print(f"Found {len(hdf5_files)} HDF5 files")
        
        patch_count = 0
        
        for hdf5_file in tqdm(hdf5_files, desc="Processing HDF5 files"):
            # Extract RGB data
            rgb_data = self.extract_bands(hdf5_file)
            
            if rgb_data is None:
                continue
            
            # Crop to patches
            patches = self.crop_to_patches(rgb_data, patch_size=256)
            
            # Save patches
            base_name = os.path.splitext(os.path.basename(hdf5_file))[0]
            for idx, patch in enumerate(patches):
                img = Image.fromarray((patch * 255).astype(np.uint8))
                save_path = os.path.join(output_dir, f"{base_name}_patch_{idx}.png")
                img.save(save_path)
                patch_count += 1
        
        print(f"Extracted {patch_count} patches to {output_dir}")
        return patch_count
    
    def create_dataset_splits(self, processed_dir='./data/processed', 
                             train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
        """
        Create train/validation/test splits
        
        Args:
            processed_dir: Directory with processed patches
            train_ratio: Ratio for training set
            val_ratio: Ratio for validation set
            test_ratio: Ratio for test set
        """
        import random
        
        images = glob.glob(os.path.join(processed_dir, '*.png'))
        random.shuffle(images)
        
        n_total = len(images)
        n_train = int(n_total * train_ratio)
        n_val = int(n_total * val_ratio)
        
        train_images = images[:n_train]
        val_images = images[n_train:n_train+n_val]
        test_images = images[n_train+n_val:]
        
        # Save file lists
        with open(os.path.join(processed_dir, 'train.txt'), 'w') as f:
            f.write('\n'.join(train_images))
        
        with open(os.path.join(processed_dir, 'val.txt'), 'w') as f:
            f.write('\n'.join(val_images))
        
        with open(os.path.join(processed_dir, 'test.txt'), 'w') as f:
            f.write('\n'.join(test_images))
        
        print(f"Dataset split:")
        print(f"  Train: {len(train_images)} images")
        print(f"  Val:   {len(val_images)} images")
        print(f"  Test:  {len(test_images)} images")


def generate_synthetic_viirs_data(output_dir='./data/synthetic_viirs', num_samples=100):
    """
    Generate synthetic satellite-like data for testing
    (since we don't have actual VIIRS data)
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Generating {num_samples} synthetic satellite images...")
    
    for i in tqdm(range(num_samples)):
        # Create synthetic satellite-like image
        # Mix of different textures and colors
        img = np.zeros((256, 256, 3), dtype=np.float32)
        
        # Add some patterns
        for _ in range(10):
            x, y = np.random.randint(0, 200, 2)
            size = np.random.randint(20, 60)
            color = np.random.rand(3)
            img[y:y+size, x:x+size, :] = color
        
        # Add noise
        img += np.random.normal(0, 0.05, img.shape)
        
        # Clip to [0, 1]
        img = np.clip(img, 0, 1)
        
        # Save
        pil_img = Image.fromarray((img * 255).astype(np.uint8))
        pil_img.save(os.path.join(output_dir, f'synthetic_{i+1:04d}.png'))
    
    print(f"Generated {num_samples} synthetic images in {output_dir}")


if __name__ == '__main__':
    # Generate synthetic data for demonstration
    generate_synthetic_viirs_data()
    
    # If you have real VIIRS HDF5 data, use:
    # processor = VIIRSDataProcessor(data_dir='./data/viirs')
    # processor.process_hdf5_directory()
    # processor.create_dataset_splits()
