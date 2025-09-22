"""
Training loops for CNN, GAN, and Hybrid models
Comprehensive training utilities for Objective 1
"""

from typing import Dict, List, Optional, Tuple, Union, Any
import logging
from pathlib import Path
from abc import ABC, abstractmethod
import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.optim import Adam, SGD, AdamW
    from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR, ExponentialLR
except ImportError:
    print("PyTorch not installed. Please install PyTorch to use training functionality.")
    
try:
    from tqdm import tqdm
except ImportError:
    # Fallback if tqdm not available
    def tqdm(iterable, **kwargs):
        return iterable
        
try:
    import wandb
except ImportError:
    wandb = None

from ..models.cnn import FocalLoss
from ..models.gan import WassersteinLoss, SpectralConsistencyLoss, gradient_penalty
from ..evaluation.metrics import AnomalyDetectionMetrics, ExperimentTracker

class BaseTrainer(ABC):
    """
    Abstract base class for all trainers
    """
    
    def __init__(self,
                 model: Any,
                 device: Any,
                 learning_rate: float = 0.001,
                 checkpoint_dir: Path = Path("checkpoints"),
                 log_interval: int = 10,
                 save_interval: int = 50,
                 use_wandb: bool = True):
        """
        Initialize base trainer
        
        Args:
            model: Model to train
            device: Training device
            learning_rate: Learning rate
            checkpoint_dir: Directory to save checkpoints
            log_interval: Logging interval
            save_interval: Model saving interval
            use_wandb: Whether to use Weights & Biases logging
        """
        self.model = model.to(device)
        self.device = device
        self.learning_rate = learning_rate
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.log_interval = log_interval
        self.save_interval = save_interval
        self.use_wandb = use_wandb and wandb is not None
        
        self.logger = logging.getLogger(__name__)
        
        # Training state
        self.current_epoch = 0
        self.best_metric = 0.0
        self.training_history = []
        
        # Optimizer and scheduler (to be set by subclasses)
        self.optimizer: Optional[Any] = None
        self.scheduler: Optional[Any] = None

    @abstractmethod
    def train_epoch(self, train_loader, epoch: int) -> Dict[str, float]:
        """Train for one epoch"""
        pass

    @abstractmethod
    def validate_epoch(self, val_loader, epoch: int) -> Dict[str, float]:
        """Validate for one epoch"""
        pass

    def save_checkpoint(self, epoch: int, metrics: Dict[str, float], 
                       is_best: bool = False):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict() if self.optimizer else None,
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'metrics': metrics,
            'training_history': self.training_history
        }
        
        # Save regular checkpoint
        checkpoint_path = self.checkpoint_dir / f"checkpoint_epoch_{epoch}.pth"
        torch.save(checkpoint, checkpoint_path)
        
        # Save best model
        if is_best:
            best_path = self.checkpoint_dir / "best_model.pth"
            torch.save(checkpoint, best_path)
            self.logger.info(f"Saved best model with metric: {self.best_metric:.4f}")

    def load_checkpoint(self, checkpoint_path: Path) -> Dict[str, float]:
        """Load model checkpoint"""
        try:
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
        except Exception as e:
            self.logger.error(f"Failed to load checkpoint: {e}")
            return {}
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        
        if self.optimizer and checkpoint.get('optimizer_state_dict'):
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if self.scheduler and checkpoint.get('scheduler_state_dict'):
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            
        self.current_epoch = checkpoint['epoch']
        self.training_history = checkpoint.get('training_history', [])
        
        self.logger.info(f"Loaded checkpoint from epoch {self.current_epoch}")
        return checkpoint['metrics']

class CNNTrainer(BaseTrainer):
    """
    Trainer for CNN anomaly detection models
    """
    
    def __init__(self,
                 model: nn.Module,
                 device: torch.device,
                 learning_rate: float = 0.001,
                 weight_decay: float = 1e-4,
                 loss_function: str = "focal",
                 optimizer_type: str = "adam",
                 scheduler_type: str = "cosine",
                 focal_alpha: float = 1.0,
                 focal_gamma: float = 2.0,
                 **kwargs):
        """
        Initialize CNN trainer
        
        Args:
            model: CNN model to train
            device: Training device
            learning_rate: Learning rate
            weight_decay: Weight decay for regularization
            loss_function: Loss function type ("focal", "cross_entropy", "weighted_cross_entropy")
            optimizer_type: Optimizer type ("adam", "sgd", "adamw")
            scheduler_type: Scheduler type ("cosine", "step", "exponential")
            focal_alpha: Alpha parameter for focal loss
            focal_gamma: Gamma parameter for focal loss
        """
        super().__init__(model, device, learning_rate, **kwargs)
        
        # Initialize loss function
        if loss_function == "focal":
            self.criterion = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)
        elif loss_function == "cross_entropy":
            self.criterion = nn.CrossEntropyLoss()
        elif loss_function == "weighted_cross_entropy":
            # Weights for imbalanced dataset
            weights = torch.tensor([0.3, 0.7]).to(device)  # Less weight for normal class
            self.criterion = nn.CrossEntropyLoss(weight=weights)
        else:
            raise ValueError(f"Unknown loss function: {loss_function}")
            
        # Initialize optimizer
        if optimizer_type == "adam":
            self.optimizer = Adam(model.parameters(), lr=learning_rate, 
                                weight_decay=weight_decay)
        elif optimizer_type == "sgd":
            self.optimizer = SGD(model.parameters(), lr=learning_rate, 
                               momentum=0.9, weight_decay=weight_decay)
        elif optimizer_type == "adamw":
            self.optimizer = AdamW(model.parameters(), lr=learning_rate,
                                 weight_decay=weight_decay)
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_type}")
            
        # Initialize scheduler
        if scheduler_type == "cosine":
            self.scheduler = CosineAnnealingLR(self.optimizer, T_max=100)
        elif scheduler_type == "step":
            self.scheduler = StepLR(self.optimizer, step_size=30, gamma=0.1)
        elif scheduler_type == "exponential":
            self.scheduler = ExponentialLR(self.optimizer, gamma=0.95)
        else:
            self.scheduler = None
            
        self.metrics_calculator = AnomalyDetectionMetrics()

    def train_epoch(self, train_loader, epoch: int) -> Dict[str, float]:
        """Train CNN for one epoch"""
        self.model.train()
        
        total_loss = 0.0
        correct_predictions = 0
        total_samples = 0
        
        pbar = tqdm(train_loader, desc=f"Training Epoch {epoch}")
        
        for batch_idx, batch in enumerate(pbar):
            data = batch['patch'].to(self.device)
            labels = batch['label'].to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            logits, features = self.model(data)
            loss = self.criterion(logits, labels)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Statistics
            total_loss += loss.item()
            predictions = torch.argmax(logits, dim=1)
            correct_predictions += (predictions == labels).sum().item()
            total_samples += labels.size(0)
            
            # Update progress bar
            if batch_idx % self.log_interval == 0:
                pbar.set_postfix({
                    'Loss': f'{loss.item():.4f}',
                    'Acc': f'{correct_predictions/total_samples:.4f}'
                })
                
        # Calculate epoch metrics
        avg_loss = total_loss / len(train_loader)
        accuracy = correct_predictions / total_samples
        
        metrics = {
            'train_loss': avg_loss,
            'train_accuracy': accuracy,
            'learning_rate': self.optimizer.param_groups[0]['lr']
        }
        
        return metrics

    def validate_epoch(self, val_loader, epoch: int) -> Dict[str, float]:
        """Validate CNN for one epoch"""
        self.model.eval()
        
        total_loss = 0.0
        all_predictions = []
        all_labels = []
        all_scores = []
        
        with torch.no_grad():
            for batch in val_loader:
                data = batch['patch'].to(self.device)
                labels = batch['label'].to(self.device)
                
                # Forward pass
                logits, features = self.model(data)
                loss = self.criterion(logits, labels)
                
                total_loss += loss.item()
                
                # Collect predictions
                probs = F.softmax(logits, dim=1)
                predictions = torch.argmax(logits, dim=1)
                
                all_predictions.extend(predictions.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_scores.extend(probs[:, 1].cpu().numpy())  # Anomaly probability
                
        # Calculate metrics
        avg_loss = total_loss / len(val_loader)
        metrics = self.metrics_calculator.compute_all_metrics(
            np.array(all_labels), 
            np.array(all_predictions),
            np.array(all_scores)
        )
        
        metrics['val_loss'] = avg_loss
        
        return metrics

    def train(self, train_loader, val_loader, num_epochs: int) -> Dict[str, List[float]]:
        """
        Complete training loop
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            num_epochs: Number of training epochs
            
        Returns:
            Training history dictionary
        """
        self.logger.info(f"Starting CNN training for {num_epochs} epochs")
        
        for epoch in range(num_epochs):
            # Train
            train_metrics = self.train_epoch(train_loader, epoch)
            
            # Validate
            val_metrics = self.validate_epoch(val_loader, epoch)
            
            # Combine metrics
            epoch_metrics = {**train_metrics, **val_metrics}
            self.training_history.append(epoch_metrics)
            
            # Update scheduler
            if self.scheduler:
                self.scheduler.step()
                
            # Log metrics
            if self.use_wandb:
                wandb.log(epoch_metrics, step=epoch)
                
            # Save checkpoint
            is_best = val_metrics['f1_score'] > self.best_metric
            if is_best:
                self.best_metric = val_metrics['f1_score']
                
            if epoch % self.save_interval == 0 or is_best:
                self.save_checkpoint(epoch, epoch_metrics, is_best)
                
            # Log to console
            self.logger.info(f"Epoch {epoch}: Train Loss: {train_metrics['train_loss']:.4f}, "
                           f"Val Loss: {val_metrics['val_loss']:.4f}, "
                           f"Val F1: {val_metrics['f1_score']:.4f}")
                           
        return self.training_history

class GANTrainer(BaseTrainer):
    """
    Trainer for GAN models
    """
    
    def __init__(self,
                 gan_model,
                 device: torch.device,
                 gen_learning_rate: float = 0.0002,
                 disc_learning_rate: float = 0.0002,
                 beta1: float = 0.5,
                 beta2: float = 0.999,
                 adversarial_loss_weight: float = 1.0,
                 reconstruction_loss_weight: float = 10.0,
                 gradient_penalty_weight: float = 10.0,
                 **kwargs):
        """
        Initialize GAN trainer
        
        Args:
            gan_model: GAN model to train
            device: Training device
            gen_learning_rate: Generator learning rate
            disc_learning_rate: Discriminator learning rate
            beta1: Adam optimizer beta1 parameter
            beta2: Adam optimizer beta2 parameter
            adversarial_loss_weight: Weight for adversarial loss
            reconstruction_loss_weight: Weight for reconstruction loss
            gradient_penalty_weight: Weight for gradient penalty
        """
        super().__init__(gan_model, device, gen_learning_rate, **kwargs)
        
        self.gan_model = gan_model
        self.adversarial_loss_weight = adversarial_loss_weight
        self.reconstruction_loss_weight = reconstruction_loss_weight
        self.gradient_penalty_weight = gradient_penalty_weight
        
        # Initialize optimizers
        self.gen_optimizer = Adam(
            gan_model.generator.parameters(),
            lr=gen_learning_rate,
            betas=(beta1, beta2)
        )
        
        self.disc_optimizer = Adam(
            gan_model.discriminator.parameters(),
            lr=disc_learning_rate,
            betas=(beta1, beta2)
        )
        
        # Initialize loss functions
        self.adversarial_loss = WassersteinLoss()
        self.spectral_loss = SpectralConsistencyLoss(weight=reconstruction_loss_weight)

    def train_epoch(self, train_loader, epoch: int) -> Dict[str, float]:
        """Train GAN for one epoch"""
        self.model.train()
        
        total_gen_loss = 0.0
        total_disc_loss = 0.0
        total_gp_loss = 0.0
        
        pbar = tqdm(train_loader, desc=f"GAN Training Epoch {epoch}")
        
        for batch_idx, batch in enumerate(pbar):
            real_data = batch['patch'].to(self.device)
            batch_size = real_data.size(0)
            
            # Train Discriminator
            for _ in range(2):  # Train discriminator more frequently
                self.disc_optimizer.zero_grad()
                
                # Real data
                real_logits, _ = self.gan_model.discriminator(real_data)
                
                # Fake data
                z = torch.randn(batch_size, self.gan_model.latent_dim, device=self.device)
                fake_data = self.gan_model.generator(z)
                fake_logits, _ = self.gan_model.discriminator(fake_data.detach())
                
                # Discriminator loss
                disc_loss = self.adversarial_loss.discriminator_loss(real_logits, fake_logits)
                
                # Gradient penalty
                gp_loss = gradient_penalty(self.gan_model.discriminator, 
                                         real_data, fake_data, self.device)
                
                total_disc_loss = disc_loss + self.gradient_penalty_weight * gp_loss
                total_disc_loss.backward()
                self.disc_optimizer.step()
                
            # Train Generator
            self.gen_optimizer.zero_grad()
            
            z = torch.randn(batch_size, self.gan_model.latent_dim, device=self.device)
            fake_data = self.gan_model.generator(z)
            fake_logits, _ = self.gan_model.discriminator(fake_data)
            
            # Generator loss
            gen_loss = self.adversarial_loss.generator_loss(fake_logits)
            
            # Spectral consistency loss (optional)
            if hasattr(batch, 'reference_spectra'):
                reference_spectra = batch['reference_spectra'].to(self.device)
                spectral_loss = self.spectral_loss(fake_data, reference_spectra)
                gen_loss += spectral_loss
                
            gen_loss.backward()
            self.gen_optimizer.step()
            
            # Statistics
            total_gen_loss += gen_loss.item()
            total_disc_loss += disc_loss.item()
            total_gp_loss += gp_loss.item()
            
            # Update progress bar
            if batch_idx % self.log_interval == 0:
                pbar.set_postfix({
                    'G_Loss': f'{gen_loss.item():.4f}',
                    'D_Loss': f'{disc_loss.item():.4f}',
                    'GP': f'{gp_loss.item():.4f}'
                })
                
        # Calculate epoch metrics
        metrics = {
            'gen_loss': total_gen_loss / len(train_loader),
            'disc_loss': total_disc_loss / len(train_loader),
            'gradient_penalty': total_gp_loss / len(train_loader)
        }
        
        return metrics

    def validate_epoch(self, val_loader, epoch: int) -> Dict[str, float]:
        """Validate GAN for one epoch"""
        self.model.eval()
        
        total_anomaly_score = 0.0
        
        with torch.no_grad():
            for batch in val_loader:
                real_data = batch['patch'].to(self.device)
                
                # Compute anomaly scores
                anomaly_scores = self.gan_model.compute_anomaly_scores(real_data)
                total_anomaly_score += anomaly_scores.mean().item()
                
        metrics = {
            'avg_anomaly_score': total_anomaly_score / len(val_loader)
        }
        
        return metrics

    def train(self, train_loader, val_loader, num_epochs: int) -> Dict[str, List[float]]:
        """Complete GAN training loop"""
        self.logger.info(f"Starting GAN training for {num_epochs} epochs")
        
        for epoch in range(num_epochs):
            # Train
            train_metrics = self.train_epoch(train_loader, epoch)
            
            # Validate
            val_metrics = self.validate_epoch(val_loader, epoch)
            
            # Combine metrics
            epoch_metrics = {**train_metrics, **val_metrics}
            self.training_history.append(epoch_metrics)
            
            # Log metrics
            if self.use_wandb:
                wandb.log(epoch_metrics, step=epoch)
                
            # Save checkpoint
            is_best = False  # Define your own criteria for GAN
            if epoch % self.save_interval == 0:
                self.save_checkpoint(epoch, epoch_metrics, is_best)
                
            # Log to console
            self.logger.info(f"Epoch {epoch}: Gen Loss: {train_metrics['gen_loss']:.4f}, "
                           f"Disc Loss: {train_metrics['disc_loss']:.4f}")
                           
        return self.training_history

def create_trainer(model_type: str, model, config: dict) -> BaseTrainer:
    """
    Factory function to create appropriate trainer
    
    Args:
        model_type: Type of model ("cnn", "gan", "hybrid")
        model: Model instance
        config: Training configuration
        
    Returns:
        Appropriate trainer instance
    """
    device = torch.device(config['device'])
    
    if model_type == "cnn":
        return CNNTrainer(
            model=model,
            device=device,
            learning_rate=config['learning_rate'],
            weight_decay=config.get('weight_decay', 1e-4),
            loss_function=config.get('loss_function', 'focal'),
            optimizer_type=config.get('optimizer', 'adam'),
            scheduler_type=config.get('scheduler', 'cosine'),
            checkpoint_dir=Path(config.get('checkpoint_dir', 'checkpoints')),
            log_interval=config.get('log_interval', 10),
            save_interval=config.get('save_interval', 50),
            use_wandb=config.get('use_wandb', True)
        )
    elif model_type == "gan":
        return GANTrainer(
            gan_model=model,
            device=device,
            gen_learning_rate=config.get('gen_learning_rate', 0.0002),
            disc_learning_rate=config.get('disc_learning_rate', 0.0002),
            beta1=config.get('beta1', 0.5),
            beta2=config.get('beta2', 0.999),
            adversarial_loss_weight=config.get('adversarial_loss_weight', 1.0),
            reconstruction_loss_weight=config.get('reconstruction_loss_weight', 10.0),
            gradient_penalty_weight=config.get('gradient_penalty_weight', 10.0),
            checkpoint_dir=Path(config.get('checkpoint_dir', 'checkpoints')),
            log_interval=config.get('log_interval', 10),
            save_interval=config.get('save_interval', 50),
            use_wandb=config.get('use_wandb', True)
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")