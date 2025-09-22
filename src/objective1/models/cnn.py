"""
CNN Architecture for Hyperspectral Anomaly Detection
Implements 3D CNN for spatial-spectral feature extraction and anomaly classification
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple
import logging

class SpectralSpatialCNN(nn.Module):
    """
    3D CNN for hyperspectral anomaly detection
    
    Combines spectral and spatial feature extraction using 3D convolutions
    followed by classification head for anomaly detection
    """
    
    def __init__(self, 
                 input_channels: int = 224,
                 spatial_size: int = 64,
                 hidden_channels: List[int] = [64, 128, 256, 512],
                 num_classes: int = 2,
                 dropout_rate: float = 0.3,
                 use_attention: bool = True):
        """
        Initialize the CNN model
        
        Args:
            input_channels: Number of spectral bands
            spatial_size: Spatial dimension of input patches
            hidden_channels: Hidden layer channel dimensions
            num_classes: Number of output classes (2 for binary anomaly detection)
            dropout_rate: Dropout probability
            use_attention: Whether to use attention mechanism
        """
        super(SpectralSpatialCNN, self).__init__()
        
        self.input_channels = input_channels
        self.spatial_size = spatial_size
        self.num_classes = num_classes
        self.use_attention = use_attention
        
        # 3D Convolutional layers for spectral-spatial feature extraction
        self.conv_layers = nn.ModuleList()
        self.bn_layers = nn.ModuleList()
        
        in_channels = 1  # Input has shape (N, 1, C, H, W)
        
        for i, out_channels in enumerate(hidden_channels):
            # 3D convolution: (kernel_depth, kernel_height, kernel_width)
            if i == 0:
                # First layer: larger spectral kernel to capture spectral features
                conv = nn.Conv3d(in_channels, out_channels, 
                               kernel_size=(11, 3, 3), 
                               stride=(2, 1, 1), 
                               padding=(5, 1, 1))
            else:
                # Subsequent layers: smaller kernels
                conv = nn.Conv3d(in_channels, out_channels,
                               kernel_size=(3, 3, 3),
                               stride=(1, 2, 2),
                               padding=(1, 1, 1))
                               
            self.conv_layers.append(conv)
            self.bn_layers.append(nn.BatchNorm3d(out_channels))
            in_channels = out_channels
            
        # Attention mechanism
        if self.use_attention:
            self.attention = SpectralSpatialAttention(hidden_channels[-1])
            
        # Global average pooling and classification head
        self.global_pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.dropout = nn.Dropout(dropout_rate)
        
        # Classification layers
        self.classifier = nn.Sequential(
            nn.Linear(hidden_channels[-1], hidden_channels[-1] // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_channels[-1] // 2, num_classes)
        )
        
        # Feature extraction layers (before classification)
        self.feature_dim = hidden_channels[-1]
        
        self.logger = logging.getLogger(__name__)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass
        
        Args:
            x: Input tensor (N, C, H, W)
            
        Returns:
            Tuple of (logits, features) where:
            - logits: Classification logits (N, num_classes)
            - features: Extracted features (N, feature_dim)
        """
        # Reshape for 3D convolution: (N, C, H, W) -> (N, 1, C, H, W)
        x = x.unsqueeze(1)
        
        # 3D Convolutional layers
        for conv, bn in zip(self.conv_layers, self.bn_layers):
            x = conv(x)
            x = bn(x)
            x = F.relu(x, inplace=True)
            
        # Apply attention if enabled
        if self.use_attention:
            x = self.attention(x)
            
        # Global pooling and flatten
        features = self.global_pool(x)  # (N, C, 1, 1, 1)
        features = features.squeeze(-1).squeeze(-1).squeeze(-1)  # (N, C)
        
        # Classification
        x = self.dropout(features)
        logits = self.classifier(x)
        
        return logits, features

    def get_feature_maps(self, x: torch.Tensor) -> List[torch.Tensor]:
        """
        Extract feature maps from all convolutional layers
        
        Args:
            x: Input tensor
            
        Returns:
            List of feature maps from each layer
        """
        x = x.unsqueeze(1)
        feature_maps = []
        
        for conv, bn in zip(self.conv_layers, self.bn_layers):
            x = conv(x)
            x = bn(x)
            x = F.relu(x, inplace=True)
            feature_maps.append(x.clone())
            
        return feature_maps

class SpectralSpatialAttention(nn.Module):
    """
    Attention mechanism for spectral-spatial features
    """
    
    def __init__(self, channels: int, reduction_ratio: int = 16):
        """
        Initialize attention module
        
        Args:
            channels: Number of input channels
            reduction_ratio: Channel reduction ratio for attention
        """
        super(SpectralSpatialAttention, self).__init__()
        
        # Channel attention
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Conv3d(channels, channels // reduction_ratio, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv3d(channels // reduction_ratio, channels, 1, bias=False),
            nn.Sigmoid()
        )
        
        # Spatial attention
        self.spatial_attention = nn.Sequential(
            nn.Conv3d(channels, 1, kernel_size=7, padding=3, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply attention mechanism
        
        Args:
            x: Input feature tensor
            
        Returns:
            Attention-weighted features
        """
        # Channel attention
        ca_weights = self.channel_attention(x)
        x = x * ca_weights
        
        # Spatial attention
        sa_weights = self.spatial_attention(x)
        x = x * sa_weights
        
        return x

class ResidualSpectralBlock(nn.Module):
    """
    Residual block for spectral processing
    """
    
    def __init__(self, channels: int, spectral_kernel_size: int = 7):
        super(ResidualSpectralBlock, self).__init__()
        
        self.conv1 = nn.Conv3d(channels, channels, 
                              kernel_size=(spectral_kernel_size, 1, 1),
                              padding=(spectral_kernel_size // 2, 0, 0))
        self.bn1 = nn.BatchNorm3d(channels)
        
        self.conv2 = nn.Conv3d(channels, channels,
                              kernel_size=(spectral_kernel_size, 1, 1),
                              padding=(spectral_kernel_size // 2, 0, 0))
        self.bn2 = nn.BatchNorm3d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        
        out += residual
        return F.relu(out, inplace=True)

class DeepSpectralSpatialCNN(nn.Module):
    """
    Deeper CNN with residual connections and specialized spectral processing
    """
    
    def __init__(self,
                 input_channels: int = 224,
                 spatial_size: int = 64,
                 hidden_channels: List[int] = [64, 128, 256, 512],
                 num_classes: int = 2,
                 dropout_rate: float = 0.3,
                 num_residual_blocks: int = 2):
        """
        Initialize deep CNN model
        
        Args:
            input_channels: Number of spectral bands
            spatial_size: Spatial dimension of input patches
            hidden_channels: Hidden layer channel dimensions
            num_classes: Number of output classes
            dropout_rate: Dropout probability
            num_residual_blocks: Number of residual blocks per stage
        """
        super(DeepSpectralSpatialCNN, self).__init__()
        
        self.input_channels = input_channels
        self.num_classes = num_classes
        
        # Initial convolution
        self.initial_conv = nn.Sequential(
            nn.Conv3d(1, hidden_channels[0], kernel_size=(11, 7, 7), 
                     stride=(2, 2, 2), padding=(5, 3, 3)),
            nn.BatchNorm3d(hidden_channels[0]),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2))
        )
        
        # Residual stages
        self.stages = nn.ModuleList()
        in_channels = hidden_channels[0]
        
        for i, out_channels in enumerate(hidden_channels[1:], 1):
            stage = self._make_stage(in_channels, out_channels, num_residual_blocks,
                                   stride=(1, 2, 2) if i > 1 else (2, 1, 1))
            self.stages.append(stage)
            in_channels = out_channels
            
        # Attention and classification
        self.attention = SpectralSpatialAttention(hidden_channels[-1])
        self.global_pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.dropout = nn.Dropout(dropout_rate)
        
        self.classifier = nn.Sequential(
            nn.Linear(hidden_channels[-1], hidden_channels[-1] // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_channels[-1] // 2, num_classes)
        )
        
        self.feature_dim = hidden_channels[-1]

    def _make_stage(self, in_channels: int, out_channels: int, 
                   num_blocks: int, stride: Tuple[int, int, int]) -> nn.Module:
        """Create a residual stage"""
        layers = []
        
        # Downsampling layer
        layers.append(nn.Conv3d(in_channels, out_channels, kernel_size=3,
                               stride=stride, padding=1))
        layers.append(nn.BatchNorm3d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        
        # Residual blocks
        for _ in range(num_blocks):
            layers.append(ResidualSpectralBlock(out_channels))
            
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass"""
        x = x.unsqueeze(1)  # Add channel dimension
        
        # Initial convolution
        x = self.initial_conv(x)
        
        # Residual stages
        for stage in self.stages:
            x = stage(x)
            
        # Attention and pooling
        x = self.attention(x)
        features = self.global_pool(x).squeeze(-1).squeeze(-1).squeeze(-1)
        
        # Classification
        x = self.dropout(features)
        logits = self.classifier(x)
        
        return logits, features

class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance in anomaly detection
    """
    
    def __init__(self, alpha: float = 1.0, gamma: float = 2.0, 
                 reduction: str = 'mean'):
        """
        Initialize Focal Loss
        
        Args:
            alpha: Weighting factor for rare class
            gamma: Focusing parameter
            reduction: Reduction method
        """
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute focal loss
        
        Args:
            inputs: Model predictions (logits)
            targets: Ground truth labels
            
        Returns:
            Computed focal loss
        """
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

def create_cnn_model(config: dict) -> nn.Module:
    """
    Factory function to create CNN model based on configuration
    
    Args:
        config: Model configuration dictionary
        
    Returns:
        Initialized CNN model
    """
    model_type = config.get('model_type', 'standard')
    
    if model_type == 'deep':
        model = DeepSpectralSpatialCNN(
            input_channels=config['input_channels'],
            spatial_size=config.get('spatial_size', 64),
            hidden_channels=config['hidden_channels'],
            num_classes=config['num_classes'],
            dropout_rate=config['dropout_rate'],
            num_residual_blocks=config.get('num_residual_blocks', 2)
        )
    else:
        model = SpectralSpatialCNN(
            input_channels=config['input_channels'],
            spatial_size=config.get('spatial_size', 64),
            hidden_channels=config['hidden_channels'],
            num_classes=config['num_classes'],
            dropout_rate=config['dropout_rate'],
            use_attention=config.get('use_attention', True)
        )
    
    return model

def count_parameters(model: nn.Module) -> int:
    """Count the number of trainable parameters in the model"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)