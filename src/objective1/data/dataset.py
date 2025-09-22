"""
Data Loader and Augmentation for Hyperspectral Anomaly Detection
Handles dataset creation, loading, and augmentation for training
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import cv2
from typing import Tuple, List, Optional, Callable, Dict, Any
import random
from pathlib import Path
import logging
from abc import ABC, abstractmethod

class HyperspectralDataset(Dataset):
    """
    PyTorch Dataset for hyperspectral anomaly detection
    
    Handles both labeled and unlabeled data for supervised and unsupervised learning
    """
    
    def __init__(self, 
                 patches: np.ndarray,
                 labels: Optional[np.ndarray] = None,
                 coordinates: Optional[List[Tuple[int, int]]] = None,
                 transform: Optional[Callable] = None,
                 augment: bool = True):
        """
        Initialize the dataset
        
        Args:
            patches: Hyperspectral patches (N, H, W, C)
            labels: Labels for supervised learning (N,) - 0: normal, 1: anomaly
            coordinates: Original coordinates of patches
            transform: Additional transformations
            augment: Whether to apply data augmentation
        """
        self.patches = patches
        self.labels = labels
        self.coordinates = coordinates
        self.transform = transform
        self.augment = augment
        
        self.logger = logging.getLogger(__name__)
        
        # Convert to torch tensors
        self.patches = torch.FloatTensor(patches).permute(0, 3, 1, 2)  # (N, C, H, W)
        if self.labels is not None:
            self.labels = torch.LongTensor(labels)
            
        self.logger.info(f"Created dataset with {len(self.patches)} samples")
        if self.labels is not None:
            unique_labels, counts = torch.unique(self.labels, return_counts=True)
            self.logger.info(f"Label distribution: {dict(zip(unique_labels.tolist(), counts.tolist()))}")

    def __len__(self) -> int:
        return len(self.patches)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        patch = self.patches[idx]
        
        # Apply augmentation if enabled
        if self.augment and self.training:
            patch = self._augment_patch(patch)
            
        # Apply additional transforms
        if self.transform:
            patch = self.transform(patch)
            
        item = {"patch": patch, "index": idx}
        
        if self.labels is not None:
            item["label"] = self.labels[idx]
            
        if self.coordinates is not None:
            item["coordinates"] = self.coordinates[idx]
            
        return item

    def _augment_patch(self, patch: torch.Tensor) -> torch.Tensor:
        """Apply data augmentation to a single patch"""
        # Convert to numpy for augmentation
        patch_np = patch.permute(1, 2, 0).numpy()  # (H, W, C)
        
        # Random rotation
        if random.random() < 0.5:
            angle = random.choice([0, 90, 180, 270])
            if angle != 0:
                patch_np = self._rotate_patch(patch_np, angle)
                
        # Random flip
        if random.random() < 0.5:
            if random.random() < 0.5:
                patch_np = np.fliplr(patch_np)  # Horizontal flip
            else:
                patch_np = np.flipud(patch_np)  # Vertical flip
                
        # Add noise
        if random.random() < 0.3:
            noise = np.random.normal(0, 0.01, patch_np.shape)
            patch_np = patch_np + noise
            
        # Spectral mixing (simulate subpixel mixing)
        if random.random() < 0.2:
            patch_np = self._spectral_mixing(patch_np)
            
        return torch.FloatTensor(patch_np).permute(2, 0, 1)  # Back to (C, H, W)

    def _rotate_patch(self, patch: np.ndarray, angle: int) -> np.ndarray:
        """Rotate patch by given angle"""
        if angle == 90:
            return np.rot90(patch, k=1)
        elif angle == 180:
            return np.rot90(patch, k=2)
        elif angle == 270:
            return np.rot90(patch, k=3)
        return patch

    def _spectral_mixing(self, patch: np.ndarray, alpha: float = 0.1) -> np.ndarray:
        """Apply spectral mixing augmentation"""
        h, w, c = patch.shape
        # Create random mixing weights
        mixing_weights = np.random.beta(2, 2, size=(h, w, 1))
        
        # Random shift in spectral domain
        spectral_shift = np.random.normal(0, alpha, size=(1, 1, c))
        mixed_patch = patch * mixing_weights + spectral_shift
        
        return mixed_patch

class AnomalyDataModule:
    """
    Data module for managing training, validation, and test datasets
    """
    
    def __init__(self, 
                 train_patches: np.ndarray,
                 train_labels: Optional[np.ndarray] = None,
                 val_patches: Optional[np.ndarray] = None,
                 val_labels: Optional[np.ndarray] = None,
                 test_patches: Optional[np.ndarray] = None,
                 test_labels: Optional[np.ndarray] = None,
                 batch_size: int = 32,
                 num_workers: int = 4,
                 pin_memory: bool = True):
        """
        Initialize the data module
        
        Args:
            train_patches: Training patches
            train_labels: Training labels (optional for unsupervised)
            val_patches: Validation patches
            val_labels: Validation labels
            test_patches: Test patches
            test_labels: Test labels
            batch_size: Batch size for data loaders
            num_workers: Number of workers for data loading
            pin_memory: Whether to pin memory for faster GPU transfer
        """
        self.train_patches = train_patches
        self.train_labels = train_labels
        self.val_patches = val_patches
        self.val_labels = val_labels
        self.test_patches = test_patches
        self.test_labels = test_labels
        
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        
        self.logger = logging.getLogger(__name__)

    def create_dataloaders(self) -> Tuple[DataLoader, Optional[DataLoader], Optional[DataLoader]]:
        """
        Create train, validation, and test data loaders
        
        Returns:
            Tuple of (train_loader, val_loader, test_loader)
        """
        # Training dataset
        train_dataset = HyperspectralDataset(
            patches=self.train_patches,
            labels=self.train_labels,
            augment=True
        )
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            drop_last=True
        )
        
        val_loader = None
        if self.val_patches is not None:
            val_dataset = HyperspectralDataset(
                patches=self.val_patches,
                labels=self.val_labels,
                augment=False
            )
            
            val_loader = DataLoader(
                val_dataset,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.num_workers,
                pin_memory=self.pin_memory
            )
            
        test_loader = None
        if self.test_patches is not None:
            test_dataset = HyperspectralDataset(
                patches=self.test_patches,
                labels=self.test_labels,
                augment=False
            )
            
            test_loader = DataLoader(
                test_dataset,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.num_workers,
                pin_memory=self.pin_memory
            )
            
        self.logger.info("Created data loaders")
        return train_loader, val_loader, test_loader

class DataSplitter:
    """
    Utility class for splitting hyperspectral data into train/val/test sets
    """
    
    @staticmethod
    def split_data(patches: np.ndarray, 
                   labels: Optional[np.ndarray] = None,
                   val_ratio: float = 0.2,
                   test_ratio: float = 0.1,
                   stratify: bool = True,
                   random_state: int = 42) -> Tuple[np.ndarray, ...]:
        """
        Split data into train/validation/test sets
        
        Args:
            patches: Input patches
            labels: Labels (optional)
            val_ratio: Validation set ratio
            test_ratio: Test set ratio
            stratify: Whether to maintain label distribution
            random_state: Random seed
            
        Returns:
            Tuple of split data
        """
        from sklearn.model_selection import train_test_split
        
        n_samples = len(patches)
        indices = np.arange(n_samples)
        
        # First split: train + val vs test
        if labels is not None and stratify:
            train_val_idx, test_idx = train_test_split(
                indices, test_size=test_ratio, stratify=labels, random_state=random_state
            )
        else:
            train_val_idx, test_idx = train_test_split(
                indices, test_size=test_ratio, random_state=random_state
            )
            
        # Second split: train vs val
        val_ratio_adjusted = val_ratio / (1 - test_ratio)
        
        if labels is not None and stratify:
            train_idx, val_idx = train_test_split(
                train_val_idx, test_size=val_ratio_adjusted, 
                stratify=labels[train_val_idx], random_state=random_state
            )
        else:
            train_idx, val_idx = train_test_split(
                train_val_idx, test_size=val_ratio_adjusted, random_state=random_state
            )
            
        # Extract splits
        train_patches = patches[train_idx]
        val_patches = patches[val_idx]
        test_patches = patches[test_idx]
        
        if labels is not None:
            train_labels = labels[train_idx]
            val_labels = labels[val_idx]
            test_labels = labels[test_idx]
            return (train_patches, train_labels, val_patches, val_labels, 
                   test_patches, test_labels)
        else:
            return train_patches, val_patches, test_patches

class SyntheticDataGenerator:
    """
    Generate synthetic hyperspectral data for testing and augmentation
    """
    
    def __init__(self, spectral_bands: int = 224, spatial_size: int = 64):
        self.spectral_bands = spectral_bands
        self.spatial_size = spatial_size
        self.logger = logging.getLogger(__name__)

    def generate_normal_patches(self, n_samples: int = 1000) -> np.ndarray:
        """
        Generate synthetic 'normal' hyperspectral patches representing natural scenes
        
        Args:
            n_samples: Number of patches to generate
            
        Returns:
            Generated patches (n_samples, spatial_size, spatial_size, spectral_bands)
        """
        patches = []
        
        for _ in range(n_samples):
            # Generate base spectral signature (vegetation-like)
            wavelengths = np.linspace(400, 2500, self.spectral_bands)
            
            # Simulate vegetation reflectance curve
            base_reflectance = self._vegetation_spectrum(wavelengths)
            
            # Add spatial variation
            spatial_patch = self._add_spatial_variation(base_reflectance)
            patches.append(spatial_patch)
            
        patches = np.array(patches)
        self.logger.info(f"Generated {n_samples} synthetic normal patches")
        return patches

    def generate_anomaly_patches(self, n_samples: int = 200) -> np.ndarray:
        """
        Generate synthetic anomaly patches representing manmade objects
        
        Args:
            n_samples: Number of anomaly patches to generate
            
        Returns:
            Generated anomaly patches
        """
        patches = []
        
        for _ in range(n_samples):
            # Generate different types of anomalies
            anomaly_type = random.choice(['concrete', 'metal', 'asphalt', 'roof'])
            
            wavelengths = np.linspace(400, 2500, self.spectral_bands)
            
            if anomaly_type == 'concrete':
                base_reflectance = self._concrete_spectrum(wavelengths)
            elif anomaly_type == 'metal':
                base_reflectance = self._metal_spectrum(wavelengths)
            elif anomaly_type == 'asphalt':
                base_reflectance = self._asphalt_spectrum(wavelengths)
            else:  # roof
                base_reflectance = self._roof_spectrum(wavelengths)
                
            # Add spatial structure
            spatial_patch = self._add_spatial_structure(base_reflectance, anomaly_type)
            patches.append(spatial_patch)
            
        patches = np.array(patches)
        self.logger.info(f"Generated {n_samples} synthetic anomaly patches")
        return patches

    def _vegetation_spectrum(self, wavelengths: np.ndarray) -> np.ndarray:
        """Generate vegetation-like spectral signature"""
        # Simplified vegetation spectrum with chlorophyll absorption and NIR plateau
        spectrum = np.zeros_like(wavelengths)
        
        # Visible (low reflectance, green peak)
        visible_mask = wavelengths < 700
        spectrum[visible_mask] = 0.05 + 0.1 * np.exp(-((wavelengths[visible_mask] - 550) / 50) ** 2)
        
        # NIR plateau (high reflectance)
        nir_mask = (wavelengths >= 700) & (wavelengths < 1300)
        spectrum[nir_mask] = 0.4 + 0.1 * np.random.normal(0, 0.05, np.sum(nir_mask))
        
        # SWIR (decreasing reflectance)
        swir_mask = wavelengths >= 1300
        spectrum[swir_mask] = 0.3 * np.exp(-((wavelengths[swir_mask] - 1300) / 800))
        
        return spectrum

    def _concrete_spectrum(self, wavelengths: np.ndarray) -> np.ndarray:
        """Generate concrete-like spectral signature"""
        # Concrete has relatively flat, high reflectance
        base_reflectance = 0.3 + 0.1 * np.random.normal(0, 0.02, len(wavelengths))
        
        # Slight increase in NIR
        nir_mask = wavelengths > 700
        base_reflectance[nir_mask] *= 1.2
        
        return np.clip(base_reflectance, 0, 1)

    def _metal_spectrum(self, wavelengths: np.ndarray) -> np.ndarray:
        """Generate metal-like spectral signature"""
        # Metal has high, relatively flat reflectance
        base_reflectance = 0.5 + 0.2 * np.random.normal(0, 0.05, len(wavelengths))
        return np.clip(base_reflectance, 0, 1)

    def _asphalt_spectrum(self, wavelengths: np.ndarray) -> np.ndarray:
        """Generate asphalt-like spectral signature"""
        # Asphalt has low, flat reflectance
        base_reflectance = 0.05 + 0.03 * np.random.normal(0, 0.01, len(wavelengths))
        return np.clip(base_reflectance, 0, 1)

    def _roof_spectrum(self, wavelengths: np.ndarray) -> np.ndarray:
        """Generate roof-like spectral signature"""
        # Variable depending on roof material
        roof_type = random.choice(['clay', 'metal', 'concrete'])
        
        if roof_type == 'clay':
            # Reddish spectrum
            base_reflectance = 0.2 + 0.1 * np.exp(-((wavelengths - 650) / 100) ** 2)
        elif roof_type == 'metal':
            base_reflectance = self._metal_spectrum(wavelengths)
        else:
            base_reflectance = self._concrete_spectrum(wavelengths)
            
        return base_reflectance

    def _add_spatial_variation(self, base_spectrum: np.ndarray) -> np.ndarray:
        """Add spatial variation to create a patch"""
        patch = np.zeros((self.spatial_size, self.spatial_size, self.spectral_bands))
        
        # Create smooth spatial variation
        for i in range(self.spatial_size):
            for j in range(self.spatial_size):
                # Add some spatial correlation
                spatial_factor = 1 + 0.2 * np.sin(i * 0.1) * np.cos(j * 0.1)
                noise = np.random.normal(0, 0.05, self.spectral_bands)
                patch[i, j, :] = base_spectrum * spatial_factor + noise
                
        return np.clip(patch, 0, 1)

    def _add_spatial_structure(self, base_spectrum: np.ndarray, structure_type: str) -> np.ndarray:
        """Add spatial structure typical of manmade objects"""
        patch = np.zeros((self.spatial_size, self.spatial_size, self.spectral_bands))
        
        if structure_type in ['concrete', 'asphalt']:
            # Create rectangular/linear structures
            structure_mask = self._create_rectangular_mask()
        else:
            # Create more complex shapes
            structure_mask = self._create_complex_mask()
            
        # Fill the patch
        for i in range(self.spatial_size):
            for j in range(self.spatial_size):
                if structure_mask[i, j]:
                    # Anomaly material
                    noise = np.random.normal(0, 0.03, self.spectral_bands)
                    patch[i, j, :] = base_spectrum + noise
                else:
                    # Background (vegetation-like)
                    wavelengths = np.linspace(400, 2500, self.spectral_bands)
                    bg_spectrum = self._vegetation_spectrum(wavelengths)
                    noise = np.random.normal(0, 0.05, self.spectral_bands)
                    patch[i, j, :] = bg_spectrum + noise
                    
        return np.clip(patch, 0, 1)

    def _create_rectangular_mask(self) -> np.ndarray:
        """Create rectangular structure mask"""
        mask = np.zeros((self.spatial_size, self.spatial_size), dtype=bool)
        
        # Random rectangle
        x1 = random.randint(5, self.spatial_size // 3)
        y1 = random.randint(5, self.spatial_size // 3)
        x2 = random.randint(2 * self.spatial_size // 3, self.spatial_size - 5)
        y2 = random.randint(2 * self.spatial_size // 3, self.spatial_size - 5)
        
        mask[x1:x2, y1:y2] = True
        return mask

    def _create_complex_mask(self) -> np.ndarray:
        """Create more complex structure mask"""
        mask = np.zeros((self.spatial_size, self.spatial_size), dtype=bool)
        
        # Create circular or irregular shapes
        center_x, center_y = self.spatial_size // 2, self.spatial_size // 2
        radius = random.randint(8, self.spatial_size // 3)
        
        for i in range(self.spatial_size):
            for j in range(self.spatial_size):
                if (i - center_x) ** 2 + (j - center_y) ** 2 < radius ** 2:
                    mask[i, j] = True
                    
        return mask