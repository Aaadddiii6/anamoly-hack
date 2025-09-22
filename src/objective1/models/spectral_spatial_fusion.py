"""
Spectral-Spatial Fusion Anomaly Detection (SSFAD)
Implementation based on the research paper approach
"""

import numpy as np
from typing import Tuple, Optional, Dict, Any
import logging
from scipy.spatial.distance import mahalanobis
from scipy.ndimage import uniform_filter
from sklearn.decomposition import PCA

class SpectralSpatialFusionDetector:
    """
    Implementation of Spectral-Spatial Fusion Anomaly Detection
    Based on the paper: "A Spectral-Spatial Fusion Anomaly Detection Method for Hyperspectral Imagery"
    """
    
    def __init__(self, 
                 window_size: int = 7,
                 spectral_weight: float = 0.6,
                 spatial_weight: float = 0.4,
                 enhancement_factor: float = 2.0):
        """
        Initialize SSFAD detector
        
        Args:
            window_size: Size of local window for spatial analysis
            spectral_weight: Weight for spectral features
            spatial_weight: Weight for spatial features  
            enhancement_factor: Feature enhancement factor
        """
        self.window_size = window_size
        self.spectral_weight = spectral_weight
        self.spatial_weight = spatial_weight
        self.enhancement_factor = enhancement_factor
        
        self.logger = logging.getLogger(__name__)
        
    def local_median_mean_line_projection(self, data: np.ndarray, 
                                        center_pixel: Tuple[int, int]) -> np.ndarray:
        """
        Project local pixels onto median-mean line (LMML)
        This helps rectify background sample positions
        """
        y, x = center_pixel
        h, w, bands = data.shape
        
        # Define local window
        half_window = self.window_size // 2
        y_start = max(0, y - half_window)
        y_end = min(h, y + half_window + 1)
        x_start = max(0, x - half_window)
        x_end = min(w, x + half_window + 1)
        
        # Extract local window
        local_window = data[y_start:y_end, x_start:x_end, :]
        local_pixels = local_window.reshape(-1, bands)
        
        # Remove zero/invalid pixels
        valid_mask = np.any(local_pixels > 0, axis=1)
        if np.sum(valid_mask) < 2:
            return np.zeros(bands)
            
        valid_pixels = local_pixels[valid_mask]
        
        # Calculate median and mean spectra
        median_spectrum = np.median(valid_pixels, axis=0)
        mean_spectrum = np.mean(valid_pixels, axis=0)
        
        # Project testing pixel onto median-mean line
        test_pixel = data[y, x, :]
        
        # Project onto line connecting median and mean
        line_vector = mean_spectrum - median_spectrum
        line_norm = np.linalg.norm(line_vector)
        
        if line_norm > 0:
            # Project test pixel onto the median-mean line
            projection_coeff = np.dot(test_pixel - median_spectrum, line_vector) / (line_norm ** 2)
            projected_pixel = median_spectrum + projection_coeff * line_vector
        else:
            projected_pixel = test_pixel
            
        return projected_pixel
    
    def spectral_feature_enhancement(self, data: np.ndarray, 
                                   projected_data: np.ndarray,
                                   center_pixel: Tuple[int, int]) -> float:
        """
        Enhance spectral features using inverse distance weighting
        """
        y, x = center_pixel
        h, w, bands = data.shape
        
        # Calculate local background statistics
        half_window = self.window_size // 2
        y_start = max(0, y - half_window)
        y_end = min(h, y + half_window + 1)
        x_start = max(0, x - half_window)
        x_end = min(w, x + half_window + 1)
        
        local_window = data[y_start:y_end, x_start:x_end, :]
        local_pixels = local_window.reshape(-1, bands)
        
        # Remove invalid pixels
        valid_mask = np.any(local_pixels > 0, axis=1)
        if np.sum(valid_mask) < 2:
            return 0.0
            
        valid_pixels = local_pixels[valid_mask]
        
        # Calculate background covariance
        if len(valid_pixels) > bands:
            background_cov = np.cov(valid_pixels.T)
            background_mean = np.mean(valid_pixels, axis=0)
            
            # Calculate Mahalanobis distance for enhanced discrimination
            try:
                diff = projected_data - background_mean
                inv_cov = np.linalg.pinv(background_cov)
                mahal_dist = np.sqrt(diff.T @ inv_cov @ diff)
                
                # Apply enhancement function (monotonic increasing)
                enhanced_score = np.log(1 + self.enhancement_factor * mahal_dist)
                return enhanced_score
                
            except:
                # Fallback to Euclidean distance
                euclidean_dist = np.linalg.norm(projected_data - background_mean)
                return np.log(1 + self.enhancement_factor * euclidean_dist)
        else:
            # Simple distance measure
            background_mean = np.mean(valid_pixels, axis=0)
            return np.linalg.norm(projected_data - background_mean)
    
    def saliency_weight_detector(self, data: np.ndarray) -> np.ndarray:
        """
        Apply saliency weighting to enhance anomaly detection in spectral domain
        """
        h, w, bands = data.shape
        spectral_scores = np.zeros((h, w))
        
        self.logger.info("Computing spectral anomaly scores...")
        
        for y in range(h):
            for x in range(w):
                if np.any(data[y, x, :] > 0):  # Skip invalid pixels
                    # LMML projection
                    projected_pixel = self.local_median_mean_line_projection(data, (y, x))
                    
                    # Feature enhancement
                    enhanced_score = self.spectral_feature_enhancement(data, projected_pixel, (y, x))
                    spectral_scores[y, x] = enhanced_score
                    
        return spectral_scores
    
    def local_spatial_similarity_measurement(self, data: np.ndarray) -> np.ndarray:
        """
        Extract spatial features using local similarity measurement
        """
        h, w, bands = data.shape
        spatial_scores = np.zeros((h, w))
        
        self.logger.info("Computing spatial similarity scores...")
        
        # Create spatial patches for analysis
        patch_size = self.window_size
        half_patch = patch_size // 2
        
        for y in range(half_patch, h - half_patch):
            for x in range(half_patch, w - half_patch):
                # Extract center patch
                center_patch = data[y-half_patch:y+half_patch+1, 
                                 x-half_patch:x+half_patch+1, :]
                
                # Calculate spatial homogeneity
                spatial_variance = self._calculate_spatial_homogeneity(center_patch)
                spatial_scores[y, x] = spatial_variance
                
        return spatial_scores
    
    def _calculate_spatial_homogeneity(self, patch: np.ndarray) -> float:
        """
        Calculate spatial homogeneity within a patch
        Higher values indicate more spatial anomalies
        """
        patch_h, patch_w, bands = patch.shape
        
        # Reshape patch for analysis
        patch_pixels = patch.reshape(-1, bands)
        valid_mask = np.any(patch_pixels > 0, axis=1)
        
        if np.sum(valid_mask) < 2:
            return 0.0
            
        valid_pixels = patch_pixels[valid_mask]
        
        # Calculate spatial variance (measure of heterogeneity)
        # Higher variance suggests more spatial anomalies
        spatial_variance = np.mean(np.var(valid_pixels, axis=0))
        
        # Calculate center pixel difference from local mean
        center_idx = len(patch_pixels) // 2
        if valid_mask[center_idx]:
            center_pixel = patch_pixels[center_idx]
            local_mean = np.mean(valid_pixels, axis=0)
            center_diff = np.linalg.norm(center_pixel - local_mean)
            
            # Combine spatial variance with center pixel anomaly
            spatial_score = spatial_variance + center_diff
        else:
            spatial_score = spatial_variance
            
        return spatial_score
    
    def adaptive_score_fusion(self, spectral_scores: np.ndarray, 
                            spatial_scores: np.ndarray) -> np.ndarray:
        """
        Adaptively fuse spectral and spatial detection maps
        """
        # Normalize scores to [0, 1]
        def normalize_scores(scores):
            min_val, max_val = np.min(scores), np.max(scores)
            if max_val > min_val:
                return (scores - min_val) / (max_val - min_val)
            return scores
        
        norm_spectral = normalize_scores(spectral_scores)
        norm_spatial = normalize_scores(spatial_scores)
        
        # Calculate adaptive weights based on local confidence
        spectral_confidence = self._calculate_confidence(norm_spectral)
        spatial_confidence = self._calculate_confidence(norm_spatial)
        
        # Adaptive fusion weights
        total_confidence = spectral_confidence + spatial_confidence + 1e-8
        adaptive_spectral_weight = spectral_confidence / total_confidence
        adaptive_spatial_weight = spatial_confidence / total_confidence
        
        # Fuse the scores
        fused_scores = (adaptive_spectral_weight * norm_spectral + 
                       adaptive_spatial_weight * norm_spatial)
        
        self.logger.info(f"Adaptive fusion - Spectral weight: {np.mean(adaptive_spectral_weight):.3f}, "
                        f"Spatial weight: {np.mean(adaptive_spatial_weight):.3f}")
        
        return fused_scores
    
    def _calculate_confidence(self, scores: np.ndarray) -> np.ndarray:
        """
        Calculate confidence map for adaptive weighting
        """
        # Use local standard deviation as confidence measure
        confidence = uniform_filter(scores, size=3)
        return confidence
    
    def detect_anomalies(self, data: np.ndarray, 
                        threshold_percentile: float = 95.0) -> Dict[str, Any]:
        """
        Main anomaly detection function implementing SSFAD
        
        Args:
            data: Hyperspectral data (H, W, Bands)
            threshold_percentile: Percentile for anomaly threshold
            
        Returns:
            Detection results dictionary
        """
        self.logger.info(f"Starting SSFAD detection on {data.shape} data")
        
        # Step 1: Spectral domain feature extraction
        spectral_scores = self.saliency_weight_detector(data)
        
        # Step 2: Spatial domain feature extraction
        spatial_scores = self.local_spatial_similarity_measurement(data)
        
        # Step 3: Adaptive fusion
        fused_scores = self.adaptive_score_fusion(spectral_scores, spatial_scores)
        
        # Step 4: Threshold for binary detection
        threshold = np.percentile(fused_scores[fused_scores > 0], threshold_percentile)
        binary_anomalies = fused_scores > threshold
        
        num_anomalies = np.sum(binary_anomalies)
        total_pixels = np.sum(fused_scores > 0)  # Valid pixels only
        anomaly_percentage = (num_anomalies / total_pixels) * 100 if total_pixels > 0 else 0
        
        self.logger.info(f"SSFAD Detection complete:")
        self.logger.info(f"  Threshold: {threshold:.4f}")
        self.logger.info(f"  Anomalies detected: {num_anomalies} / {total_pixels} pixels")
        self.logger.info(f"  Anomaly percentage: {anomaly_percentage:.2f}%")
        
        return {
            'fused_scores': fused_scores,
            'spectral_scores': spectral_scores,
            'spatial_scores': spatial_scores,
            'binary_anomalies': binary_anomalies.astype(int),
            'threshold': threshold,
            'num_anomalies': int(num_anomalies),
            'anomaly_percentage': anomaly_percentage,
            'detection_method': 'SSFAD'
        }

def create_ssfad_detector(window_size: int = 7,
                         spectral_weight: float = 0.6,
                         spatial_weight: float = 0.4) -> SpectralSpatialFusionDetector:
    """
    Factory function to create SSFAD detector
    """
    return SpectralSpatialFusionDetector(
        window_size=window_size,
        spectral_weight=spectral_weight,
        spatial_weight=spatial_weight
    )