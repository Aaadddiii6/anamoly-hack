"""
Hyperspectral Data Preprocessing Pipeline for Objective 1
Handles radiometric calibration, atmospheric correction, noise reduction, and data preparation
"""

import numpy as np
import rasterio
from rasterio.enums import Resampling
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from scipy import ndimage
from scipy.signal import savgol_filter
import cv2
from typing import Tuple, Optional, Union, List
import logging
from pathlib import Path

class HyperspectralPreprocessor:
    """
    Comprehensive preprocessing pipeline for hyperspectral satellite imagery (400-2500 nm)
    
    Features:
    - Radiometric calibration
    - Atmospheric correction 
    - Noise reduction using Savitzky-Golay filter
    - Spatial and spectral normalization
    - Dimensionality reduction via PCA
    - Data augmentation for training
    """
    
    def __init__(self, 
                 wavelength_range: Tuple[float, float] = (400, 2500),
                 target_bands: int = 224,
                 apply_atmospheric_correction: bool = True,
                 apply_noise_reduction: bool = True,
                 pca_components: Optional[int] = 50):
        """
        Initialize the preprocessor
        
        Args:
            wavelength_range: Spectral range in nanometers (min, max)
            target_bands: Target number of spectral bands
            apply_atmospheric_correction: Whether to apply atmospheric correction
            apply_noise_reduction: Whether to apply spectral noise reduction
            pca_components: Number of PCA components for dimensionality reduction
        """
        self.wavelength_min, self.wavelength_max = wavelength_range
        self.target_bands = target_bands
        self.apply_atmospheric_correction = apply_atmospheric_correction
        self.apply_noise_reduction = apply_noise_reduction
        self.pca_components = pca_components
        
        # Initialize transformers
        self.spectral_scaler = StandardScaler()
        self.spatial_scaler = MinMaxScaler()
        self.pca_transformer = PCA(n_components=pca_components) if pca_components else None
        
        # Fitted flags
        self.is_fitted = False
        
        self.logger = logging.getLogger(__name__)

    def load_hyperspectral_image(self, file_path: Union[str, Path]) -> Tuple[np.ndarray, dict]:
        """
        Load hyperspectral image from file
        
        Args:
            file_path: Path to hyperspectral image file
            
        Returns:
            Tuple of (image_data, metadata)
            image_data shape: (height, width, bands)
        """
        file_path = Path(file_path)
        
        try:
            with rasterio.open(file_path) as src:
                # Read all bands
                image_data = src.read()  # Shape: (bands, height, width)
                
                # Transpose to (height, width, bands)
                image_data = np.transpose(image_data, (1, 2, 0))
                
                # Get metadata
                metadata = {
                    'crs': src.crs,
                    'transform': src.transform,
                    'width': src.width,
                    'height': src.height,
                    'count': src.count,
                    'dtype': src.dtypes[0],
                    'nodata': src.nodata
                }
                
                self.logger.info(f"Loaded hyperspectral image: {image_data.shape}")
                return image_data, metadata
                
        except Exception as e:
            self.logger.error(f"Error loading hyperspectral image: {e}")
            raise

    def radiometric_calibration(self, image_data: np.ndarray, 
                              gain: Optional[np.ndarray] = None,
                              offset: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Apply radiometric calibration to convert DN to radiance/reflectance
        
        Args:
            image_data: Raw image data
            gain: Gain coefficients for each band
            offset: Offset coefficients for each band
            
        Returns:
            Calibrated image data
        """
        if gain is None:
            gain = np.ones(image_data.shape[-1])
        if offset is None:
            offset = np.zeros(image_data.shape[-1])
            
        # Apply calibration: Radiance = DN * gain + offset
        calibrated = image_data * gain + offset
        
        self.logger.info("Applied radiometric calibration")
        return calibrated

    def atmospheric_correction(self, image_data: np.ndarray) -> np.ndarray:
        """
        Simple atmospheric correction using dark object subtraction
        More sophisticated methods (6S, FLAASH) would require additional parameters
        
        Args:
            image_data: Calibrated image data
            
        Returns:
            Atmospherically corrected image data
        """
        if not self.apply_atmospheric_correction:
            return image_data
            
        corrected = image_data.copy()
        
        # For each band, subtract the minimum value (dark object subtraction)
        for band_idx in range(image_data.shape[-1]):
            band_data = image_data[:, :, band_idx]
            dark_object_value = np.percentile(band_data[band_data > 0], 1)
            corrected[:, :, band_idx] = np.maximum(band_data - dark_object_value, 0)
            
        self.logger.info("Applied atmospheric correction (dark object subtraction)")
        return corrected

    def spectral_noise_reduction(self, image_data: np.ndarray, 
                                window_length: int = 11, 
                                polyorder: int = 3) -> np.ndarray:
        """
        Apply Savitzky-Golay filter for spectral noise reduction
        
        Args:
            image_data: Image data to denoise
            window_length: Length of the filter window
            polyorder: Order of the polynomial used to fit the samples
            
        Returns:
            Denoised image data
        """
        if not self.apply_noise_reduction:
            return image_data
            
        height, width, bands = image_data.shape
        denoised = np.zeros_like(image_data)
        
        # Apply Savitzky-Golay filter to each pixel's spectral signature
        for i in range(height):
            for j in range(width):
                spectral_signature = image_data[i, j, :]
                if np.any(spectral_signature > 0):  # Skip no-data pixels
                    denoised[i, j, :] = savgol_filter(spectral_signature, 
                                                    window_length, polyorder)
                    
        self.logger.info("Applied spectral noise reduction (Savitzky-Golay filter)")
        return denoised

    def spatial_smoothing(self, image_data: np.ndarray, sigma: float = 1.0) -> np.ndarray:
        """
        Apply Gaussian smoothing for spatial noise reduction
        
        Args:
            image_data: Image data to smooth
            sigma: Standard deviation for Gaussian kernel
            
        Returns:
            Spatially smoothed image data
        """
        smoothed = np.zeros_like(image_data)
        
        for band_idx in range(image_data.shape[-1]):
            smoothed[:, :, band_idx] = ndimage.gaussian_filter(
                image_data[:, :, band_idx], sigma=sigma)
                
        self.logger.info("Applied spatial smoothing")
        return smoothed

    def normalize_spectral(self, image_data: np.ndarray, method: str = "standard") -> np.ndarray:
        """
        Normalize spectral data
        
        Args:
            image_data: Image data to normalize
            method: Normalization method ("standard", "minmax", "l2")
            
        Returns:
            Normalized image data
        """
        height, width, bands = image_data.shape
        reshaped_data = image_data.reshape(-1, bands)
        
        # Remove no-data pixels
        valid_mask = np.any(reshaped_data > 0, axis=1)
        valid_data = reshaped_data[valid_mask]
        
        if method == "standard":
            if not self.is_fitted:
                self.spectral_scaler.fit(valid_data)
            normalized_valid = self.spectral_scaler.transform(valid_data)
        elif method == "minmax":
            if not self.is_fitted:
                self.spatial_scaler.fit(valid_data)
            normalized_valid = self.spatial_scaler.transform(valid_data)
        elif method == "l2":
            # L2 normalization per pixel
            normalized_valid = valid_data / (np.linalg.norm(valid_data, axis=1, keepdims=True) + 1e-8)
        else:
            raise ValueError(f"Unknown normalization method: {method}")
            
        # Reconstruct full data
        normalized_data = np.zeros_like(reshaped_data)
        normalized_data[valid_mask] = normalized_valid
        
        self.logger.info(f"Applied spectral normalization: {method}")
        return normalized_data.reshape(height, width, bands)

    def apply_pca(self, image_data: np.ndarray) -> np.ndarray:
        """
        Apply PCA for dimensionality reduction
        
        Args:
            image_data: Image data to reduce
            
        Returns:
            PCA-transformed image data
        """
        if self.pca_transformer is None:
            return image_data
            
        height, width, bands = image_data.shape
        reshaped_data = image_data.reshape(-1, bands)
        
        # Remove no-data pixels
        valid_mask = np.any(reshaped_data > 0, axis=1)
        valid_data = reshaped_data[valid_mask]
        
        if not self.is_fitted:
            self.pca_transformer.fit(valid_data)
            
        transformed_valid = self.pca_transformer.transform(valid_data)
        
        # Reconstruct full data
        transformed_data = np.zeros((reshaped_data.shape[0], self.pca_components))
        transformed_data[valid_mask] = transformed_valid
        
        explained_variance_ratio = self.pca_transformer.explained_variance_ratio_
        total_variance = np.sum(explained_variance_ratio)
        
        self.logger.info(f"Applied PCA: {bands} -> {self.pca_components} bands")
        self.logger.info(f"Explained variance ratio: {total_variance:.3f}")
        
        return transformed_data.reshape(height, width, self.pca_components)

    def extract_patches(self, image_data: np.ndarray, 
                       patch_size: int = 64, 
                       overlap: float = 0.5) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
        """
        Extract spatial patches from the image
        
        Args:
            image_data: Input image data
            patch_size: Size of each patch (square)
            overlap: Overlap ratio between patches
            
        Returns:
            Tuple of (patches, patch_coordinates)
            patches shape: (num_patches, patch_size, patch_size, bands)
        """
        height, width, bands = image_data.shape
        stride = int(patch_size * (1 - overlap))
        
        patches = []
        coordinates = []
        
        for i in range(0, height - patch_size + 1, stride):
            for j in range(0, width - patch_size + 1, stride):
                patch = image_data[i:i+patch_size, j:j+patch_size, :]
                patches.append(patch)
                coordinates.append((i, j))
                
        patches = np.array(patches)
        self.logger.info(f"Extracted {len(patches)} patches of size {patch_size}x{patch_size}")
        
        return patches, coordinates

    def preprocess_pipeline(self, image_data: np.ndarray, 
                          fit_transformers: bool = False) -> np.ndarray:
        """
        Complete preprocessing pipeline
        
        Args:
            image_data: Raw hyperspectral image data
            fit_transformers: Whether to fit the transformers (True for training data)
            
        Returns:
            Preprocessed image data
        """
        if fit_transformers:
            self.is_fitted = False
            
        # Step 1: Radiometric calibration
        processed = self.radiometric_calibration(image_data)
        
        # Step 2: Atmospheric correction
        processed = self.atmospheric_correction(processed)
        
        # Step 3: Spectral noise reduction
        processed = self.spectral_noise_reduction(processed)
        
        # Step 4: Spatial smoothing (optional)
        # processed = self.spatial_smoothing(processed, sigma=0.5)
        
        # Step 5: Spectral normalization
        processed = self.normalize_spectral(processed, method="standard")
        
        # Step 6: PCA dimensionality reduction
        processed = self.apply_pca(processed)
        
        if fit_transformers:
            self.is_fitted = True
            
        self.logger.info("Completed preprocessing pipeline")
        return processed

    def get_preprocessing_info(self) -> dict:
        """Get information about the preprocessing configuration"""
        return {
            "wavelength_range": (self.wavelength_min, self.wavelength_max),
            "target_bands": self.target_bands,
            "atmospheric_correction": self.apply_atmospheric_correction,
            "noise_reduction": self.apply_noise_reduction,
            "pca_components": self.pca_components,
            "is_fitted": self.is_fitted
        }