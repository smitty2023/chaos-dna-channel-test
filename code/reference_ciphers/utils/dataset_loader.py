"""
Multi-Dataset Loader for Medical Image Encryption
===================================================

Supports loading and preprocessing 6 medical imaging datasets:
1. APTOS 2019 - Retinal Fundus
2. NIH ChestX-ray14 - Chest X-ray
3. BraTS 2021 - Brain MRI
4. ISIC 2020 - Dermoscopy
5. BreakHis - Histopathology
6. COVID-CT - CT Scan
"""

import numpy as np
import cv2
import os
from pathlib import Path
from typing import List, Tuple, Dict, Optional
from tqdm import tqdm
import random


class DatasetLoader:
    """
    Unified loader for multiple medical imaging datasets.
    """

    # Dataset configurations
    DATASETS = {
        'aptos2019': {
            'name': 'APTOS 2019 Blindness Detection',
            'modality': 'Retinal Fundus',
            'default_path': 'datasets/aptos2019/train_images',
            'extensions': ['.png', '.jpg', '.jpeg'],
            'total_images': 3662,
            'typical_size': (2048, 2048)
        },
        'nih_xray': {
            'name': 'NIH ChestX-ray14',
            'modality': 'Chest X-ray',
            'default_path': 'datasets/nih_xray/images',
            'extensions': ['.png'],
            'total_images': 112120,
            'typical_size': (1024, 1024)
        },
        'brats2021': {
            'name': 'BraTS 2021',
            'modality': 'Brain MRI',
            'default_path': 'datasets/brats2021',
            'extensions': ['.png', '.nii.gz'],
            'total_images': 2000,
            'typical_size': (240, 240)
        },
        'isic2020': {
            'name': 'ISIC 2020',
            'modality': 'Dermoscopy',
            'default_path': 'datasets/isic2020/train',
            'extensions': ['.jpg', '.jpeg'],
            'total_images': 33126,
            'typical_size': (1024, 1024)
        },
        'breakhis': {
            'name': 'BreakHis',
            'modality': 'Histopathology',
            'default_path': 'datasets/breakhis',
            'extensions': ['.png'],
            'total_images': 7909,
            'typical_size': (700, 460)
        },
        'covid_ct': {
            'name': 'COVID-CT',
            'modality': 'CT Scan',
            'default_path': 'datasets/covid_ct',
            'extensions': ['.png', '.jpg'],
            'total_images': 20000,
            'typical_size': (512, 512)
        }
    }

    def __init__(self, base_path: str = None):
        """
        Initialize dataset loader.

        Args:
            base_path: Base path for all datasets
        """
        if base_path is None:
            base_path = str(Path(__file__).parent.parent)
        self.base_path = Path(base_path)

    def get_available_datasets(self) -> List[str]:
        """Get list of available dataset keys."""
        return list(self.DATASETS.keys())

    def get_dataset_info(self, dataset_key: str) -> Dict:
        """Get information about a dataset."""
        if dataset_key not in self.DATASETS:
            raise ValueError(f"Unknown dataset: {dataset_key}")
        return self.DATASETS[dataset_key]

    def load_dataset(self, dataset_key: str, num_samples: int = 100,
                     target_size: Tuple[int, int] = (256, 256),
                     custom_path: str = None,
                     random_seed: int = 42) -> List[np.ndarray]:
        """
        Load images from a dataset.

        Args:
            dataset_key: Dataset identifier (e.g., 'aptos2019')
            num_samples: Number of images to load
            target_size: Resize images to this size (width, height)
            custom_path: Override default path
            random_seed: Seed for random sampling

        Returns:
            List of RGB images as numpy arrays
        """
        if dataset_key not in self.DATASETS:
            raise ValueError(f"Unknown dataset: {dataset_key}")

        config = self.DATASETS[dataset_key]

        # Determine path
        if custom_path:
            dataset_path = Path(custom_path)
        else:
            dataset_path = self.base_path / config['default_path']

        if not dataset_path.exists():
            raise FileNotFoundError(
                f"Dataset path not found: {dataset_path}\n"
                f"Please download {config['name']} and place it in the correct location."
            )

        # Get all image files
        image_files = []
        for ext in config['extensions']:
            image_files.extend(dataset_path.glob(f'**/*{ext}'))
            image_files.extend(dataset_path.glob(f'**/*{ext.upper()}'))

        if not image_files:
            raise FileNotFoundError(f"No images found in {dataset_path}")

        # Random sampling
        random.seed(random_seed)
        if len(image_files) > num_samples:
            image_files = random.sample(image_files, num_samples)
        else:
            image_files = list(image_files)[:num_samples]

        # Load images
        images = []
        for img_path in tqdm(image_files, desc=f"Loading {dataset_key}"):
            try:
                img = self._load_and_preprocess(str(img_path), target_size)
                if img is not None:
                    images.append(img)
            except Exception as e:
                print(f"Error loading {img_path}: {e}")
                continue

        print(f"Loaded {len(images)} images from {config['name']}")
        return images

    def _load_and_preprocess(self, image_path: str,
                             target_size: Tuple[int, int]) -> Optional[np.ndarray]:
        """
        Load and preprocess a single image.

        Args:
            image_path: Path to image
            target_size: Target size (width, height)

        Returns:
            Preprocessed RGB image or None if failed
        """
        # Read image
        img = cv2.imread(image_path)
        if img is None:
            return None

        # Convert BGR to RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Handle grayscale images (convert to RGB)
        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

        # Resize
        img = cv2.resize(img, target_size)

        # Ensure square for Arnold map compatibility
        h, w = img.shape[:2]
        min_dim = min(h, w)
        img = img[:min_dim, :min_dim, :]

        return img.astype(np.uint8)

    def load_all_datasets(self, num_samples_per_dataset: int = 100,
                          target_size: Tuple[int, int] = (256, 256)) -> Dict[str, List[np.ndarray]]:
        """
        Load images from all available datasets.

        Args:
            num_samples_per_dataset: Number of images per dataset
            target_size: Resize images to this size

        Returns:
            Dictionary mapping dataset_key to list of images
        """
        all_images = {}

        for dataset_key in self.DATASETS:
            try:
                images = self.load_dataset(
                    dataset_key,
                    num_samples=num_samples_per_dataset,
                    target_size=target_size
                )
                all_images[dataset_key] = images
            except FileNotFoundError as e:
                print(f"Skipping {dataset_key}: {e}")
                continue

        return all_images

    def create_synthetic_dataset(self, dataset_key: str, num_images: int = 100,
                                  size: int = 256) -> List[np.ndarray]:
        """
        Create synthetic images mimicking a dataset's characteristics.

        Args:
            dataset_key: Dataset to mimic
            num_images: Number of images to create
            size: Image size

        Returns:
            List of synthetic images
        """
        images = []

        for i in range(num_images):
            if dataset_key == 'aptos2019':
                # Retinal fundus - circular pattern with vessels
                img = self._create_retinal_image(size)
            elif dataset_key == 'nih_xray':
                # X-ray - grayscale with bone structures
                img = self._create_xray_image(size)
            elif dataset_key == 'brats2021':
                # Brain MRI - soft tissue contrast
                img = self._create_mri_image(size)
            elif dataset_key == 'isic2020':
                # Dermoscopy - skin lesions
                img = self._create_dermoscopy_image(size)
            elif dataset_key == 'breakhis':
                # Histopathology - cellular structures
                img = self._create_histopathology_image(size)
            elif dataset_key == 'covid_ct':
                # CT scan - lung patterns
                img = self._create_ct_image(size)
            else:
                # Generic medical image
                img = self._create_generic_image(size)

            images.append(img)

        return images

    def _create_retinal_image(self, size: int) -> np.ndarray:
        """Create synthetic retinal fundus image."""
        img = np.zeros((size, size, 3), dtype=np.uint8)

        # Background
        img[:, :, 0] = 40  # Dark red background
        img[:, :, 1] = 20
        img[:, :, 2] = 10

        # Optic disc
        center = (size // 2, size // 2)
        cv2.circle(img, center, size // 8, (200, 180, 100), -1)

        # Blood vessels (red channel)
        red_channel = img[:, :, 0].copy()
        for _ in range(30):
            pt1 = (np.random.randint(0, size), np.random.randint(0, size))
            pt2 = (np.random.randint(0, size), np.random.randint(0, size))
            cv2.line(red_channel, pt1, pt2, int(np.random.randint(80, 150)), 1)
        img[:, :, 0] = red_channel

        return img

    def _create_xray_image(self, size: int) -> np.ndarray:
        """Create synthetic chest X-ray image."""
        # Grayscale base
        gray = np.random.randint(100, 180, (size, size), dtype=np.uint8)
        gray = cv2.GaussianBlur(gray, (15, 15), 0)

        # Add rib-like structures
        for i in range(5, size - 5, size // 10):
            cv2.line(gray, (10, i), (size - 10, i + 5),
                     int(np.random.randint(60, 100)), 2)

        # Convert to RGB
        img = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        return img

    def _create_mri_image(self, size: int) -> np.ndarray:
        """Create synthetic brain MRI image."""
        img = np.zeros((size, size, 3), dtype=np.uint8)

        # Brain tissue (different intensities)
        center = (size // 2, size // 2)
        cv2.circle(img, center, size // 3, (150, 150, 150), -1)
        cv2.circle(img, center, size // 4, (120, 120, 120), -1)

        # Ventricles
        cv2.ellipse(img, center, (size // 8, size // 12), 0, 0, 360, (50, 50, 50), -1)

        # Add noise
        noise = np.random.randint(0, 20, img.shape, dtype=np.uint8)
        img = cv2.add(img, noise)

        return img

    def _create_dermoscopy_image(self, size: int) -> np.ndarray:
        """Create synthetic dermoscopy image."""
        # Skin tone background
        img = np.zeros((size, size, 3), dtype=np.uint8)
        img[:, :, 0] = 180
        img[:, :, 1] = 140
        img[:, :, 2] = 120

        # Lesion
        center = (size // 2 + np.random.randint(-20, 20),
                  size // 2 + np.random.randint(-20, 20))
        radius = size // 4 + np.random.randint(-10, 10)
        cv2.circle(img, center, radius, (80, 50, 40), -1)

        # Add texture
        noise = np.random.randint(0, 15, img.shape, dtype=np.uint8)
        img = cv2.add(img, noise)

        return img

    def _create_histopathology_image(self, size: int) -> np.ndarray:
        """Create synthetic histopathology image."""
        # Pink/purple staining
        img = np.zeros((size, size, 3), dtype=np.uint8)
        img[:, :, 0] = 200
        img[:, :, 1] = 150
        img[:, :, 2] = 180

        # Cell nuclei (blue/purple dots)
        for _ in range(50):
            x = np.random.randint(5, size - 5)
            y = np.random.randint(5, size - 5)
            cv2.circle(img, (x, y), 3, (100, 50, 150), -1)

        return img

    def _create_ct_image(self, size: int) -> np.ndarray:
        """Create synthetic CT scan image."""
        # Grayscale base
        gray = np.random.randint(20, 60, (size, size), dtype=np.uint8)
        gray = cv2.GaussianBlur(gray, (11, 11), 0)

        # Lung regions (darker)
        cv2.ellipse(gray, (size // 3, size // 2), (size // 6, size // 4),
                    0, 0, 360, 30, -1)
        cv2.ellipse(gray, (2 * size // 3, size // 2), (size // 6, size // 4),
                    0, 0, 360, 30, -1)

        # Convert to RGB
        img = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        return img

    def _create_generic_image(self, size: int) -> np.ndarray:
        """Create generic synthetic medical image."""
        img = np.random.randint(50, 200, (size, size, 3), dtype=np.uint8)
        img = cv2.GaussianBlur(img, (7, 7), 0)
        return img


def test_dataset_loader():
    """Test the dataset loader with synthetic data."""
    print("Testing Dataset Loader...")

    loader = DatasetLoader()

    # Print available datasets
    print("\nAvailable datasets:")
    for key in loader.get_available_datasets():
        info = loader.get_dataset_info(key)
        print(f"  {key}: {info['name']} ({info['modality']})")

    # Create synthetic datasets for each
    print("\nCreating synthetic datasets...")
    for dataset_key in ['aptos2019', 'nih_xray', 'brats2021', 'isic2020', 'breakhis', 'covid_ct']:
        images = loader.create_synthetic_dataset(dataset_key, num_images=5, size=256)
        print(f"  {dataset_key}: Created {len(images)} synthetic images")

    print("\nDataset loader test completed!")
    print("\nTo use real datasets, download them and place in:")
    for key, info in loader.DATASETS.items():
        print(f"  {key}: {info['default_path']}")


if __name__ == "__main__":
    test_dataset_loader()
