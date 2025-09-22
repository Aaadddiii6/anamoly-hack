"""
GAN Architecture for Generating Synthetic Normal Hyperspectral Scenes
Implements Generator and Discriminator for creating baseline "normal" environments
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, List, Optional
import numpy as np
import logging

class HyperspectralGenerator(nn.Module):
    """
    Generator network for creating synthetic hyperspectral patches
    
    Generates "normal" hyperspectral scenes that represent natural environments
    without human-made anomalies
    """
    
    def __init__(self,
                 latent_dim: int = 100,
                 spectral_bands: int = 224,
                 spatial_size: int = 64,
                 hidden_dims: List[int] = [256, 512, 1024],
                 use_spectral_constraints: bool = True):
        """
        Initialize the Generator
        
        Args:
            latent_dim: Dimension of input noise vector
            spectral_bands: Number of output spectral bands
            spatial_size: Spatial dimension of output patches
            hidden_dims: Hidden layer dimensions
            use_spectral_constraints: Whether to apply spectral validity constraints
        """
        super(HyperspectralGenerator, self).__init__()
        
        self.latent_dim = latent_dim
        self.spectral_bands = spectral_bands
        self.spatial_size = spatial_size
        self.use_spectral_constraints = use_spectral_constraints
        
        # Calculate initial spatial size for upsampling
        self.init_size = spatial_size // (2 ** len(hidden_dims))
        
        # Project latent vector to initial feature map
        self.projection = nn.Sequential(
            nn.Linear(latent_dim, hidden_dims[0] * self.init_size * self.init_size),
            nn.BatchNorm1d(hidden_dims[0] * self.init_size * self.init_size),
            nn.ReLU(inplace=True)
        )
        
        # Upsampling blocks for spatial generation
        self.spatial_blocks = nn.ModuleList()
        in_channels = hidden_dims[0]
        
        for i, out_channels in enumerate(hidden_dims[1:] + [spectral_bands]):
            is_final = (i == len(hidden_dims) - 1)
            
            block = nn.Sequential(
                nn.ConvTranspose2d(in_channels, out_channels,
                                 kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(out_channels) if not is_final else nn.Identity(),
                nn.ReLU(inplace=True) if not is_final else nn.Tanh()
            )
            
            self.spatial_blocks.append(block)
            in_channels = out_channels
            
        # Spectral refinement network
        if use_spectral_constraints:
            self.spectral_refiner = SpectralRefinementNetwork(spectral_bands)
            
        self.logger = logging.getLogger(__name__)

    def forward(self, z: torch.Tensor, 
                spectral_condition: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Generate synthetic hyperspectral patches
        
        Args:
            z: Latent noise vector (N, latent_dim)
            spectral_condition: Optional spectral conditioning (N, spectral_bands)
            
        Returns:
            Generated hyperspectral patches (N, spectral_bands, H, W)
        """
        batch_size = z.size(0)
        
        # Project to initial feature map
        x = self.projection(z)
        x = x.view(batch_size, -1, self.init_size, self.init_size)
        
        # Apply spatial upsampling blocks
        for block in self.spatial_blocks:
            x = block(x)
            
        # Apply spectral constraints if enabled
        if self.use_spectral_constraints:
            x = self.spectral_refiner(x, spectral_condition)
            
        return x

class SpectralRefinementNetwork(nn.Module):
    """
    Network to ensure generated spectra follow physical constraints
    """
    
    def __init__(self, spectral_bands: int):
        super(SpectralRefinementNetwork, self).__init__()
        
        self.spectral_bands = spectral_bands
        
        # 1D convolutions for spectral processing
        self.spectral_conv = nn.Sequential(
            nn.Conv1d(spectral_bands, spectral_bands, kernel_size=11, padding=5),
            nn.BatchNorm1d(spectral_bands),
            nn.ReLU(inplace=True),
            nn.Conv1d(spectral_bands, spectral_bands, kernel_size=7, padding=3),
            nn.BatchNorm1d(spectral_bands),
            nn.ReLU(inplace=True),
            nn.Conv1d(spectral_bands, spectral_bands, kernel_size=3, padding=1),
            nn.Sigmoid()  # Ensure values are in [0, 1]
        )

    def forward(self, x: torch.Tensor, 
                condition: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Refine spectral characteristics
        
        Args:
            x: Input hyperspectral data (N, C, H, W)
            condition: Optional spectral condition
            
        Returns:
            Refined hyperspectral data
        """
        N, C, H, W = x.shape
        
        # Apply spectral refinement to each spatial location
        x_reshaped = x.view(N * H * W, C, 1)  # Treat each pixel as 1D signal
        
        refined = self.spectral_conv(x_reshaped)
        refined = refined.view(N, C, H, W)
        
        # Apply spectral conditioning if provided
        if condition is not None:
            condition = condition.unsqueeze(-1).unsqueeze(-1)  # (N, C, 1, 1)
            refined = refined * condition
            
        return refined

class HyperspectralDiscriminator(nn.Module):
    """
    Discriminator network for distinguishing real vs synthetic hyperspectral patches
    
    Uses both spatial and spectral analysis to determine authenticity
    """
    
    def __init__(self,
                 spectral_bands: int = 224,
                 spatial_size: int = 64,
                 hidden_dims: List[int] = [64, 128, 256, 512],
                 dropout_rate: float = 0.3,
                 use_spectral_analysis: bool = True):
        """
        Initialize the Discriminator
        
        Args:
            spectral_bands: Number of input spectral bands
            spatial_size: Spatial dimension of input patches
            hidden_dims: Hidden layer dimensions
            dropout_rate: Dropout probability
            use_spectral_analysis: Whether to include spectral analysis branch
        """
        super(HyperspectralDiscriminator, self).__init__()
        
        self.spectral_bands = spectral_bands
        self.spatial_size = spatial_size
        self.use_spectral_analysis = use_spectral_analysis
        
        # Spatial analysis branch (2D CNN)
        self.spatial_branch = self._build_spatial_branch(spectral_bands, hidden_dims)
        
        # Spectral analysis branch (1D CNN)
        if use_spectral_analysis:
            self.spectral_branch = self._build_spectral_branch(spectral_bands, hidden_dims)
            feature_dim = hidden_dims[-1] * 2  # Concatenate both branches
        else:
            feature_dim = hidden_dims[-1]
            
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(feature_dim, feature_dim // 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(feature_dim // 2, 1)
        )
        
        self.logger = logging.getLogger(__name__)

    def _build_spatial_branch(self, input_channels: int, 
                            hidden_dims: List[int]) -> nn.Module:
        """Build spatial analysis branch"""
        layers = []
        in_channels = input_channels
        
        for i, out_channels in enumerate(hidden_dims):
            layers.extend([
                nn.Conv2d(in_channels, out_channels, kernel_size=4, 
                         stride=2, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.LeakyReLU(0.2, inplace=True)
            ])
            in_channels = out_channels
            
        layers.append(nn.AdaptiveAvgPool2d(1))
        
        return nn.Sequential(*layers)

    def _build_spectral_branch(self, spectral_bands: int,
                             hidden_dims: List[int]) -> nn.Module:
        """Build spectral analysis branch"""
        layers = []
        in_channels = 1  # Each pixel's spectrum
        
        for out_channels in hidden_dims:
            layers.extend([
                nn.Conv1d(in_channels, out_channels, kernel_size=7, 
                         stride=2, padding=3),
                nn.BatchNorm1d(out_channels),
                nn.LeakyReLU(0.2, inplace=True)
            ])
            in_channels = out_channels
            
        layers.append(nn.AdaptiveAvgPool1d(1))
        
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Discriminate real vs fake hyperspectral patches
        
        Args:
            x: Input hyperspectral patches (N, C, H, W)
            
        Returns:
            Tuple of (logits, features)
        """
        batch_size = x.size(0)
        
        # Spatial branch analysis
        spatial_features = self.spatial_branch(x)
        spatial_features = spatial_features.view(batch_size, -1)
        
        if self.use_spectral_analysis:
            # Spectral branch analysis
            # Sample random pixels for spectral analysis
            N, C, H, W = x.shape
            num_pixels = min(100, H * W)  # Sample up to 100 pixels
            
            # Flatten spatial dimensions and sample
            x_flat = x.view(N, C, -1)  # (N, C, H*W)
            pixel_indices = torch.randperm(x_flat.size(2))[:num_pixels]
            sampled_pixels = x_flat[:, :, pixel_indices]  # (N, C, num_pixels)
            
            # Average over sampled pixels
            mean_spectrum = sampled_pixels.mean(dim=2, keepdim=True)  # (N, C, 1)
            
            # Reshape for 1D convolution
            mean_spectrum = mean_spectrum.transpose(1, 2)  # (N, 1, C)
            
            spectral_features = self.spectral_branch(mean_spectrum)
            spectral_features = spectral_features.view(batch_size, -1)
            
            # Concatenate features
            combined_features = torch.cat([spatial_features, spectral_features], dim=1)
        else:
            combined_features = spatial_features
            
        # Classification
        logits = self.classifier(combined_features)
        
        return logits, combined_features

class HyperspectralGAN(nn.Module):
    """
    Complete GAN system for hyperspectral anomaly detection
    
    Combines Generator and Discriminator for end-to-end training
    """
    
    def __init__(self,
                 latent_dim: int = 100,
                 spectral_bands: int = 224,
                 spatial_size: int = 64,
                 gen_hidden_dims: List[int] = [256, 512, 1024],
                 disc_hidden_dims: List[int] = [64, 128, 256, 512]):
        """
        Initialize the complete GAN system
        
        Args:
            latent_dim: Latent space dimension
            spectral_bands: Number of spectral bands
            spatial_size: Spatial patch size
            gen_hidden_dims: Generator hidden dimensions
            disc_hidden_dims: Discriminator hidden dimensions
        """
        super(HyperspectralGAN, self).__init__()
        
        self.latent_dim = latent_dim
        self.spectral_bands = spectral_bands
        self.spatial_size = spatial_size
        
        # Initialize networks
        self.generator = HyperspectralGenerator(
            latent_dim=latent_dim,
            spectral_bands=spectral_bands,
            spatial_size=spatial_size,
            hidden_dims=gen_hidden_dims
        )
        
        self.discriminator = HyperspectralDiscriminator(
            spectral_bands=spectral_bands,
            spatial_size=spatial_size,
            hidden_dims=disc_hidden_dims
        )
        
        self.logger = logging.getLogger(__name__)

    def generate_samples(self, num_samples: int, 
                        device: torch.device) -> torch.Tensor:
        """
        Generate synthetic normal samples
        
        Args:
            num_samples: Number of samples to generate
            device: Target device
            
        Returns:
            Generated samples
        """
        self.generator.eval()
        
        with torch.no_grad():
            z = torch.randn(num_samples, self.latent_dim, device=device)
            fake_samples = self.generator(z)
            
        return fake_samples

    def compute_anomaly_scores(self, real_data: torch.Tensor) -> torch.Tensor:
        """
        Compute anomaly scores for input data
        
        Args:
            real_data: Input hyperspectral data
            
        Returns:
            Anomaly scores (higher = more anomalous)
        """
        self.discriminator.eval()
        
        with torch.no_grad():
            logits, _ = self.discriminator(real_data)
            # Convert discriminator output to anomaly score
            # High discriminator output (real) -> Low anomaly score
            anomaly_scores = torch.sigmoid(-logits).squeeze()
            
        return anomaly_scores

class WassersteinLoss(nn.Module):
    """
    Wasserstein loss for improved GAN training stability
    """
    
    def __init__(self):
        super(WassersteinLoss, self).__init__()

    def discriminator_loss(self, real_logits: torch.Tensor, 
                         fake_logits: torch.Tensor) -> torch.Tensor:
        """Wasserstein discriminator loss"""
        return fake_logits.mean() - real_logits.mean()

    def generator_loss(self, fake_logits: torch.Tensor) -> torch.Tensor:
        """Wasserstein generator loss"""
        return -fake_logits.mean()

class SpectralConsistencyLoss(nn.Module):
    """
    Loss to enforce spectral consistency in generated samples
    """
    
    def __init__(self, weight: float = 1.0):
        super(SpectralConsistencyLoss, self).__init__()
        self.weight = weight

    def forward(self, generated: torch.Tensor, 
                reference_spectra: torch.Tensor) -> torch.Tensor:
        """
        Compute spectral consistency loss
        
        Args:
            generated: Generated hyperspectral data
            reference_spectra: Reference spectral profiles
            
        Returns:
            Spectral consistency loss
        """
        # Compute mean spectrum for each generated patch
        gen_mean_spectra = generated.mean(dim=(2, 3))  # (N, C)
        
        # Compare with reference spectra
        spectral_loss = F.mse_loss(gen_mean_spectra, reference_spectra)
        
        return self.weight * spectral_loss

def gradient_penalty(discriminator: nn.Module, real_data: torch.Tensor,
                    fake_data: torch.Tensor, device: torch.device) -> torch.Tensor:
    """
    Compute gradient penalty for WGAN-GP
    
    Args:
        discriminator: Discriminator network
        real_data: Real data samples
        fake_data: Fake data samples
        device: Computation device
        
    Returns:
        Gradient penalty term
    """
    batch_size = real_data.size(0)
    
    # Sample random interpolation factors
    alpha = torch.rand(batch_size, 1, 1, 1, device=device)
    
    # Create interpolated samples
    interpolated = alpha * real_data + (1 - alpha) * fake_data
    interpolated.requires_grad_(True)
    
    # Compute discriminator output for interpolated samples
    d_interpolated, _ = discriminator(interpolated)
    
    # Compute gradients
    gradients = torch.autograd.grad(
        outputs=d_interpolated,
        inputs=interpolated,
        grad_outputs=torch.ones_like(d_interpolated),
        create_graph=True,
        retain_graph=True,
        only_inputs=True
    )[0]
    
    # Compute gradient penalty
    gradients = gradients.view(batch_size, -1)
    gradient_norm = gradients.norm(2, dim=1)
    penalty = ((gradient_norm - 1) ** 2).mean()
    
    return penalty

def create_gan_model(config: dict) -> HyperspectralGAN:
    """
    Factory function to create GAN model based on configuration
    
    Args:
        config: Model configuration dictionary
        
    Returns:
        Initialized GAN model
    """
    model = HyperspectralGAN(
        latent_dim=config['latent_dim'],
        spectral_bands=config['spectral_bands'],
        spatial_size=config['spatial_size'],
        gen_hidden_dims=config['gen_hidden_dims'],
        disc_hidden_dims=config['disc_hidden_dims']
    )
    
    return model