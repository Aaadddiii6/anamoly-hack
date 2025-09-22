"""
Configuration settings for Objective 1: Manmade Anomaly Detection
Hyperspectral image processing and model parameters
"""

from dataclasses import dataclass
from typing import Tuple, List, Optional
import torch

@dataclass
class HyperspectralConfig:
    """Configuration for hyperspectral data processing"""
    # Spectral range
    wavelength_min: float = 400.0  # nm
    wavelength_max: float = 2500.0  # nm
    spectral_bands: int = 224  # Typical for hyperspectral sensors
    
    # Spatial dimensions
    patch_size: int = 64  # Spatial patch size for CNN input
    overlap: float = 0.5  # Overlap between patches
    
    # Data preprocessing
    apply_atmospheric_correction: bool = True
    apply_noise_reduction: bool = True
    normalize_spectral: bool = True
    pca_components: Optional[int] = 50  # For dimensionality reduction
    
    # Data augmentation
    augment_data: bool = True
    rotation_angles: List[int] = None
    flip_horizontal: bool = True
    flip_vertical: bool = True
    noise_std: float = 0.01
    
    def __post_init__(self):
        if self.rotation_angles is None:
            self.rotation_angles = [0, 90, 180, 270]

@dataclass
class CNNConfig:
    """Configuration for CNN anomaly detection model"""
    # Architecture
    input_channels: int = 224  # Number of spectral bands
    hidden_channels: List[int] = None
    num_classes: int = 2  # Normal vs Anomaly
    dropout_rate: float = 0.3
    
    # Training
    batch_size: int = 32
    learning_rate: float = 0.001
    num_epochs: int = 100
    weight_decay: float = 1e-4
    
    # Loss and optimization
    loss_function: str = "focal"  # focal, cross_entropy, weighted_cross_entropy
    optimizer: str = "adam"  # adam, sgd, adamw
    scheduler: str = "cosine"  # cosine, step, exponential
    
    def __post_init__(self):
        if self.hidden_channels is None:
            self.hidden_channels = [64, 128, 256, 512]

@dataclass
class GANConfig:
    """Configuration for GAN synthetic data generation"""
    # Architecture
    latent_dim: int = 100
    spectral_bands: int = 224
    spatial_size: int = 64
    
    # Generator
    gen_hidden_dims: List[int] = None
    gen_learning_rate: float = 0.0002
    
    # Discriminator
    disc_hidden_dims: List[int] = None
    disc_learning_rate: float = 0.0002
    
    # Training
    batch_size: int = 32
    num_epochs: int = 200
    beta1: float = 0.5  # Adam optimizer parameter
    beta2: float = 0.999
    
    # Loss weights
    adversarial_loss_weight: float = 1.0
    reconstruction_loss_weight: float = 10.0
    
    def __post_init__(self):
        if self.gen_hidden_dims is None:
            self.gen_hidden_dims = [256, 512, 1024]
        if self.disc_hidden_dims is None:
            self.disc_hidden_dims = [512, 256, 128]

@dataclass
class HybridConfig:
    """Configuration for hybrid CNN-GAN anomaly detection"""
    # Fusion strategy
    fusion_method: str = "weighted"  # weighted, voting, stacking
    cnn_weight: float = 0.6
    gan_weight: float = 0.4
    
    # Thresholds
    anomaly_threshold: float = 0.5
    confidence_threshold: float = 0.8
    
    # Post-processing
    apply_morphological_ops: bool = True
    min_anomaly_size: int = 16  # Minimum pixels for valid anomaly
    connectivity: int = 8  # For connected components

@dataclass
class ExperimentConfig:
    """Overall experiment configuration"""
    # Paths
    data_dir: str = "data"
    output_dir: str = "experiments"
    checkpoint_dir: str = "checkpoints"
    
    # Hardware
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    num_workers: int = 4
    pin_memory: bool = True
    
    # Logging and monitoring
    log_interval: int = 10
    save_interval: int = 50
    use_wandb: bool = True
    project_name: str = "hyperspectral-anomaly-detection"
    
    # Random seed for reproducibility
    seed: int = 42
    
    # Validation
    validation_split: float = 0.2
    test_split: float = 0.1
    cross_validation_folds: int = 5

# Default configurations
def get_default_config() -> dict:
    """Get default configuration for Objective 1"""
    return {
        "hyperspectral": HyperspectralConfig(),
        "cnn": CNNConfig(),
        "gan": GANConfig(),
        "hybrid": HybridConfig(),
        "experiment": ExperimentConfig()
    }