"""
Hybrid Anomaly Detection System
Combines CNN classification and GAN-based anomaly scoring for robust detection
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Tuple, Optional, List, Union
from enum import Enum
import logging
from scipy import ndimage
from sklearn.metrics import roc_auc_score, precision_recall_curve
import cv2

from .cnn import SpectralSpatialCNN, DeepSpectralSpatialCNN
from .gan import HyperspectralGAN

class FusionMethod(Enum):
    """Enumeration of fusion methods for combining CNN and GAN outputs"""
    WEIGHTED = "weighted"
    VOTING = "voting"
    STACKING = "stacking"
    ADAPTIVE = "adaptive"

class HybridAnomalyDetector(nn.Module):
    """
    Hybrid anomaly detection system combining CNN and GAN approaches
    
    The system uses:
    1. CNN for direct anomaly classification based on learned features
    2. GAN for anomaly scoring based on reconstruction/discrimination
    3. Fusion mechanism to combine both approaches
    """
    
    def __init__(self,
                 cnn_model: nn.Module,
                 gan_model: HyperspectralGAN,
                 fusion_method: FusionMethod = FusionMethod.WEIGHTED,
                 cnn_weight: float = 0.6,
                 gan_weight: float = 0.4,
                 anomaly_threshold: float = 0.5,
                 confidence_threshold: float = 0.8):
        """
        Initialize hybrid anomaly detector
        
        Args:
            cnn_model: Trained CNN model for classification
            gan_model: Trained GAN model for anomaly scoring
            fusion_method: Method for combining CNN and GAN outputs
            cnn_weight: Weight for CNN output in fusion
            gan_weight: Weight for GAN output in fusion
            anomaly_threshold: Threshold for anomaly detection
            confidence_threshold: Minimum confidence for predictions
        """
        super(HybridAnomalyDetector, self).__init__()
        
        self.cnn_model = cnn_model
        self.gan_model = gan_model
        self.fusion_method = fusion_method
        self.cnn_weight = cnn_weight
        self.gan_weight = gan_weight
        self.anomaly_threshold = anomaly_threshold
        self.confidence_threshold = confidence_threshold
        
        # Stacking classifier for learned fusion
        if fusion_method == FusionMethod.STACKING:
            self.stacking_classifier = nn.Sequential(
                nn.Linear(3, 64),  # CNN prob, GAN score, uncertainty
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(64, 32),
                nn.ReLU(),
                nn.Linear(32, 1),
                nn.Sigmoid()
            )
            
        # Adaptive fusion parameters
        if fusion_method == FusionMethod.ADAPTIVE:
            self.adaptive_weights = nn.Parameter(torch.tensor([0.6, 0.4]))
            
        self.logger = logging.getLogger(__name__)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass through hybrid system
        
        Args:
            x: Input hyperspectral patches (N, C, H, W)
            
        Returns:
            Dictionary containing:
            - 'cnn_logits': CNN classification logits
            - 'cnn_probs': CNN class probabilities
            - 'gan_scores': GAN anomaly scores
            - 'hybrid_scores': Combined anomaly scores
            - 'predictions': Binary predictions
            - 'confidence': Prediction confidence
        """
        # CNN inference
        cnn_logits, cnn_features = self.cnn_model(x)
        cnn_probs = F.softmax(cnn_logits, dim=1)
        cnn_anomaly_prob = cnn_probs[:, 1]  # Probability of anomaly class
        
        # GAN inference
        gan_scores = self.gan_model.compute_anomaly_scores(x)
        
        # Compute hybrid scores
        hybrid_scores = self._fuse_scores(cnn_anomaly_prob, gan_scores, cnn_features)
        
        # Make predictions
        predictions = (hybrid_scores > self.anomaly_threshold).float()
        
        # Compute confidence
        confidence = self._compute_confidence(cnn_probs, gan_scores, hybrid_scores)
        
        return {
            'cnn_logits': cnn_logits,
            'cnn_probs': cnn_probs,
            'gan_scores': gan_scores,
            'hybrid_scores': hybrid_scores,
            'predictions': predictions,
            'confidence': confidence,
            'cnn_features': cnn_features
        }

    def _fuse_scores(self, cnn_scores: torch.Tensor, 
                    gan_scores: torch.Tensor,
                    features: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Fuse CNN and GAN scores using specified method
        
        Args:
            cnn_scores: CNN anomaly probabilities
            gan_scores: GAN anomaly scores
            features: Optional CNN features for adaptive fusion
            
        Returns:
            Fused anomaly scores
        """
        if self.fusion_method == FusionMethod.WEIGHTED:
            return self._weighted_fusion(cnn_scores, gan_scores)
        elif self.fusion_method == FusionMethod.VOTING:
            return self._voting_fusion(cnn_scores, gan_scores)
        elif self.fusion_method == FusionMethod.STACKING:
            return self._stacking_fusion(cnn_scores, gan_scores)
        elif self.fusion_method == FusionMethod.ADAPTIVE:
            return self._adaptive_fusion(cnn_scores, gan_scores, features)
        else:
            raise ValueError(f"Unknown fusion method: {self.fusion_method}")

    def _weighted_fusion(self, cnn_scores: torch.Tensor, 
                        gan_scores: torch.Tensor) -> torch.Tensor:
        """Simple weighted combination"""
        return self.cnn_weight * cnn_scores + self.gan_weight * gan_scores

    def _voting_fusion(self, cnn_scores: torch.Tensor,
                      gan_scores: torch.Tensor) -> torch.Tensor:
        """Majority voting fusion"""
        cnn_votes = (cnn_scores > 0.5).float()
        gan_votes = (gan_scores > 0.5).float()
        
        # Return the average vote (can be 0, 0.5, or 1)
        return (cnn_votes + gan_votes) / 2

    def _stacking_fusion(self, cnn_scores: torch.Tensor,
                        gan_scores: torch.Tensor) -> torch.Tensor:
        """Learned fusion using stacking classifier"""
        # Compute uncertainty measures
        cnn_uncertainty = -torch.abs(cnn_scores - 0.5) + 0.5  # Higher when near 0.5
        
        # Stack features
        stacked_features = torch.stack([cnn_scores, gan_scores, cnn_uncertainty], dim=1)
        
        # Apply stacking classifier
        fused_scores = self.stacking_classifier(stacked_features).squeeze()
        
        return fused_scores

    def _adaptive_fusion(self, cnn_scores: torch.Tensor,
                        gan_scores: torch.Tensor,
                        features: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Adaptive fusion with learnable weights"""
        # Normalize adaptive weights
        normalized_weights = F.softmax(self.adaptive_weights, dim=0)
        
        return normalized_weights[0] * cnn_scores + normalized_weights[1] * gan_scores

    def _compute_confidence(self, cnn_probs: torch.Tensor,
                           gan_scores: torch.Tensor,
                           hybrid_scores: torch.Tensor) -> torch.Tensor:
        """
        Compute prediction confidence based on agreement and certainty
        
        Args:
            cnn_probs: CNN class probabilities
            gan_scores: GAN anomaly scores
            hybrid_scores: Fused anomaly scores
            
        Returns:
            Confidence scores [0, 1]
        """
        # CNN confidence (how far from 0.5)
        cnn_confidence = torch.abs(cnn_probs.max(dim=1)[0] - 0.5) * 2
        
        # GAN confidence (how far from 0.5)
        gan_confidence = torch.abs(gan_scores - 0.5) * 2
        
        # Agreement between methods
        cnn_anomaly_prob = cnn_probs[:, 1]
        agreement = 1 - torch.abs(cnn_anomaly_prob - gan_scores)
        
        # Overall confidence
        confidence = (cnn_confidence + gan_confidence + agreement) / 3
        
        return confidence

class AnomalyPostProcessor:
    """
    Post-processing utilities for anomaly detection results
    """
    
    def __init__(self,
                 min_anomaly_size: int = 16,
                 connectivity: int = 8,
                 apply_morphological_ops: bool = True):
        """
        Initialize post-processor
        
        Args:
            min_anomaly_size: Minimum size for valid anomalies (pixels)
            connectivity: Connectivity for connected components
            apply_morphological_ops: Whether to apply morphological operations
        """
        self.min_anomaly_size = min_anomaly_size
        self.connectivity = connectivity
        self.apply_morphological_ops = apply_morphological_ops
        
        self.logger = logging.getLogger(__name__)

    def process_predictions(self, predictions: np.ndarray,
                          confidence: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
        """
        Post-process anomaly predictions
        
        Args:
            predictions: Binary anomaly predictions (H, W)
            confidence: Prediction confidence scores (H, W)
            
        Returns:
            Dictionary with processed results
        """
        # Apply morphological operations
        if self.apply_morphological_ops:
            predictions = self._apply_morphological_ops(predictions)
            
        # Remove small anomalies
        predictions = self._remove_small_anomalies(predictions)
        
        # Find connected components
        labeled_anomalies, num_anomalies = self._find_connected_components(predictions)
        
        # Compute anomaly statistics
        anomaly_stats = self._compute_anomaly_statistics(labeled_anomalies, 
                                                        num_anomalies, confidence)
        
        return {
            'predictions': predictions,
            'labeled_anomalies': labeled_anomalies,
            'num_anomalies': num_anomalies,
            'anomaly_stats': anomaly_stats
        }

    def _apply_morphological_ops(self, predictions: np.ndarray) -> np.ndarray:
        """Apply morphological operations to clean up predictions"""
        # Define structuring element
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        
        # Apply opening (erosion followed by dilation) to remove noise
        cleaned = cv2.morphologyEx(predictions.astype(np.uint8), 
                                  cv2.MORPH_OPEN, kernel)
        
        # Apply closing (dilation followed by erosion) to fill gaps
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)
        
        return cleaned.astype(bool)

    def _remove_small_anomalies(self, predictions: np.ndarray) -> np.ndarray:
        """Remove anomalies smaller than minimum size"""
        labeled, num_features = ndimage.label(predictions, 
                                            structure=np.ones((3, 3)))
        
        # Calculate sizes of each component
        component_sizes = np.bincount(labeled.flat)[1:]  # Exclude background (0)
        
        # Keep only large enough components
        keep_components = np.where(component_sizes >= self.min_anomaly_size)[0] + 1
        
        # Create mask for components to keep
        keep_mask = np.isin(labeled, keep_components)
        
        return predictions * keep_mask

    def _find_connected_components(self, predictions: np.ndarray) -> Tuple[np.ndarray, int]:
        """Find connected components in predictions"""
        structure = np.ones((3, 3)) if self.connectivity == 8 else None
        labeled, num_features = ndimage.label(predictions, structure=structure)
        
        return labeled, num_features

    def _compute_anomaly_statistics(self, labeled_anomalies: np.ndarray,
                                   num_anomalies: int,
                                   confidence: Optional[np.ndarray] = None) -> List[Dict]:
        """Compute statistics for each detected anomaly"""
        stats = []
        
        for anomaly_id in range(1, num_anomalies + 1):
            mask = labeled_anomalies == anomaly_id
            
            # Basic statistics
            coords = np.where(mask)
            centroid = (float(np.mean(coords[0])), float(np.mean(coords[1])))
            area = int(np.sum(mask))
            bbox = (int(np.min(coords[0])), int(np.min(coords[1])),
                   int(np.max(coords[0])), int(np.max(coords[1])))
            
            # Confidence statistics if available
            if confidence is not None:
                mean_confidence = float(np.mean(confidence[mask]))
                min_confidence = float(np.min(confidence[mask]))
                max_confidence = float(np.max(confidence[mask]))
            else:
                mean_confidence = min_confidence = max_confidence = None
                
            stats.append({
                'id': anomaly_id,
                'centroid': centroid,
                'area': area,
                'bbox': bbox,
                'mean_confidence': mean_confidence,
                'min_confidence': min_confidence,
                'max_confidence': max_confidence
            })
            
        return stats

class HybridTrainer:
    """
    Trainer for the hybrid anomaly detection system
    """
    
    def __init__(self,
                 hybrid_model: HybridAnomalyDetector,
                 device: torch.device,
                 learning_rate: float = 0.001):
        """
        Initialize trainer
        
        Args:
            hybrid_model: Hybrid anomaly detection model
            device: Training device
            learning_rate: Learning rate for optimization
        """
        self.hybrid_model = hybrid_model
        self.device = device
        
        # Only optimize fusion parameters if using learnable fusion
        if hybrid_model.fusion_method in [FusionMethod.STACKING, FusionMethod.ADAPTIVE]:
            params_to_optimize = []
            
            if hybrid_model.fusion_method == FusionMethod.STACKING:
                params_to_optimize.extend(hybrid_model.stacking_classifier.parameters())
            elif hybrid_model.fusion_method == FusionMethod.ADAPTIVE:
                params_to_optimize.append(hybrid_model.adaptive_weights)
                
            self.optimizer = torch.optim.Adam(params_to_optimize, lr=learning_rate)
            self.criterion = nn.BCELoss()
        else:
            self.optimizer = None
            
        self.logger = logging.getLogger(__name__)

    def train_fusion(self, train_loader, val_loader, num_epochs: int = 50):
        """
        Train the fusion mechanism (for learnable fusion methods)
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            num_epochs: Number of training epochs
        """
        if self.optimizer is None:
            self.logger.info("No learnable parameters in fusion method")
            return
            
        self.hybrid_model.train()
        best_val_auc = 0.0
        
        for epoch in range(num_epochs):
            train_loss = self._train_epoch(train_loader)
            val_auc = self._validate_epoch(val_loader)
            
            self.logger.info(f"Epoch {epoch+1}/{num_epochs}: "
                           f"Train Loss: {train_loss:.4f}, Val AUC: {val_auc:.4f}")
            
            if val_auc > best_val_auc:
                best_val_auc = val_auc
                # Save best model state
                torch.save(self.hybrid_model.state_dict(), 'best_hybrid_model.pth')

    def _train_epoch(self, train_loader) -> float:
        """Train for one epoch"""
        total_loss = 0.0
        num_batches = 0
        
        for batch in train_loader:
            data = batch['patch'].to(self.device)
            labels = batch['label'].to(self.device).float()
            
            self.optimizer.zero_grad()
            
            # Forward pass
            outputs = self.hybrid_model(data)
            hybrid_scores = outputs['hybrid_scores']
            
            # Compute loss
            loss = self.criterion(hybrid_scores, labels)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            
        return total_loss / num_batches

    def _validate_epoch(self, val_loader) -> float:
        """Validate for one epoch"""
        self.hybrid_model.eval()
        all_scores = []
        all_labels = []
        
        with torch.no_grad():
            for batch in val_loader:
                data = batch['patch'].to(self.device)
                labels = batch['label']
                
                outputs = self.hybrid_model(data)
                scores = outputs['hybrid_scores'].cpu().numpy()
                
                all_scores.extend(scores)
                all_labels.extend(labels.numpy())
                
        # Compute AUC
        auc = roc_auc_score(all_labels, all_scores)
        
        self.hybrid_model.train()
        return auc

def create_hybrid_detector(cnn_config: dict, gan_config: dict, 
                         hybrid_config: dict) -> HybridAnomalyDetector:
    """
    Factory function to create hybrid anomaly detector
    
    Args:
        cnn_config: CNN configuration
        gan_config: GAN configuration  
        hybrid_config: Hybrid system configuration
        
    Returns:
        Initialized hybrid detector
    """
    # Create models (assuming they are already trained)
    from .cnn import create_cnn_model
    from .gan import create_gan_model
    
    cnn_model = create_cnn_model(cnn_config)
    gan_model = create_gan_model(gan_config)
    
    # Create hybrid detector
    hybrid_detector = HybridAnomalyDetector(
        cnn_model=cnn_model,
        gan_model=gan_model,
        fusion_method=FusionMethod(hybrid_config['fusion_method']),
        cnn_weight=hybrid_config['cnn_weight'],
        gan_weight=hybrid_config['gan_weight'],
        anomaly_threshold=hybrid_config['anomaly_threshold'],
        confidence_threshold=hybrid_config['confidence_threshold']
    )
    
    return hybrid_detector