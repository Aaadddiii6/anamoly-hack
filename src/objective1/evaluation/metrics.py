"""
Evaluation Metrics and Visualization Tools for Hyperspectral Anomaly Detection
Comprehensive evaluation and visualization suite for Objective 1
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import torch
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    precision_recall_curve, roc_curve
)
from typing import Dict, List, Tuple, Optional, Union
import pandas as pd
from pathlib import Path
import logging

class AnomalyDetectionMetrics:
    """
    Comprehensive metrics calculator for anomaly detection evaluation
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)

    def compute_all_metrics(self, 
                           y_true: np.ndarray,
                           y_pred: np.ndarray,
                           y_scores: Optional[np.ndarray] = None) -> Dict[str, float]:
        """
        Compute all evaluation metrics
        
        Args:
            y_true: Ground truth labels (binary)
            y_pred: Predicted labels (binary)
            y_scores: Prediction scores/probabilities (optional)
            
        Returns:
            Dictionary of computed metrics
        """
        metrics = {}
        
        # Basic classification metrics
        metrics['accuracy'] = accuracy_score(y_true, y_pred)
        metrics['precision'] = precision_score(y_true, y_pred, zero_division=0)
        metrics['recall'] = recall_score(y_true, y_pred, zero_division=0)
        metrics['f1_score'] = f1_score(y_true, y_pred, zero_division=0)
        metrics['specificity'] = self._compute_specificity(y_true, y_pred)
        
        # Confusion matrix metrics
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        metrics['true_positives'] = int(tp)
        metrics['false_positives'] = int(fp)
        metrics['true_negatives'] = int(tn)
        metrics['false_negatives'] = int(fn)
        
        # Rates
        metrics['false_positive_rate'] = fp / (fp + tn) if (fp + tn) > 0 else 0
        metrics['false_negative_rate'] = fn / (fn + tp) if (fn + tp) > 0 else 0
        
        # Probability-based metrics (if scores provided)
        if y_scores is not None:
            metrics['roc_auc'] = roc_auc_score(y_true, y_scores)
            metrics['average_precision'] = average_precision_score(y_true, y_scores)
            
        # Anomaly-specific metrics
        metrics['anomaly_rate'] = np.mean(y_pred)
        metrics['ground_truth_anomaly_rate'] = np.mean(y_true)
        
        self.logger.info(f"Computed {len(metrics)} evaluation metrics")
        return metrics

    def _compute_specificity(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Compute specificity (true negative rate)"""
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        return tn / (tn + fp) if (tn + fp) > 0 else 0

    def compute_per_class_metrics(self, y_true: np.ndarray, 
                                 y_pred: np.ndarray) -> Dict[str, Dict[str, float]]:
        """Compute metrics for each class separately"""
        classes = ['normal', 'anomaly']
        per_class_metrics = {}
        
        for i, class_name in enumerate(classes):
            # Convert to binary (current class vs rest)
            y_true_binary = (y_true == i).astype(int)
            y_pred_binary = (y_pred == i).astype(int)
            
            per_class_metrics[class_name] = {
                'precision': precision_score(y_true_binary, y_pred_binary, zero_division=0),
                'recall': recall_score(y_true_binary, y_pred_binary, zero_division=0),
                'f1_score': f1_score(y_true_binary, y_pred_binary, zero_division=0),
                'support': int(np.sum(y_true_binary))
            }
            
        return per_class_metrics

class HyperspectralVisualizer:
    """
    Visualization tools for hyperspectral anomaly detection results
    """
    
    def __init__(self, figsize: Tuple[int, int] = (12, 8)):
        self.figsize = figsize
        self.logger = logging.getLogger(__name__)

    def plot_spectral_signatures(self, 
                                 spectral_data: np.ndarray,
                                 wavelengths: np.ndarray,
                                 labels: Optional[np.ndarray] = None,
                                 title: str = "Spectral Signatures",
                                 save_path: Optional[Path] = None) -> go.Figure:
        """
        Plot spectral signatures
        
        Args:
            spectral_data: Spectral data (N, bands)
            wavelengths: Wavelength values (bands,)
            labels: Optional labels for coloring
            title: Plot title
            save_path: Optional path to save figure
            
        Returns:
            Plotly figure object
        """
        fig = go.Figure()
        
        if labels is not None:
            unique_labels = np.unique(labels)
            colors = px.colors.qualitative.Set1[:len(unique_labels)]
            
            for i, label in enumerate(unique_labels):
                mask = labels == label
                data_subset = spectral_data[mask]
                
                # Plot mean and std
                mean_spectrum = np.mean(data_subset, axis=0)
                std_spectrum = np.std(data_subset, axis=0)
                
                label_name = 'Anomaly' if label == 1 else 'Normal'
                
                # Mean line
                fig.add_trace(go.Scatter(
                    x=wavelengths,
                    y=mean_spectrum,
                    mode='lines',
                    name=f'{label_name} (mean)',
                    line=dict(color=colors[i], width=2)
                ))
                
                # Confidence band
                fig.add_trace(go.Scatter(
                    x=np.concatenate([wavelengths, wavelengths[::-1]]),
                    y=np.concatenate([mean_spectrum + std_spectrum, 
                                    (mean_spectrum - std_spectrum)[::-1]]),
                    fill='toself',
                    fillcolor=colors[i],
                    opacity=0.2,
                    line=dict(color='rgba(255,255,255,0)'),
                    name=f'{label_name} (±1σ)',
                    showlegend=False
                ))
        else:
            # Plot all spectra
            for i in range(min(10, len(spectral_data))):  # Limit to 10 spectra
                fig.add_trace(go.Scatter(
                    x=wavelengths,
                    y=spectral_data[i],
                    mode='lines',
                    name=f'Spectrum {i+1}',
                    opacity=0.7
                ))
                
        fig.update_layout(
            title=title,
            xaxis_title='Wavelength (nm)',
            yaxis_title='Reflectance',
            width=800,
            height=500,
            hovermode='x unified'
        )
        
        if save_path:
            fig.write_html(save_path)
            
        return fig

    def plot_anomaly_map(self, 
                        predictions: np.ndarray,
                        confidence: Optional[np.ndarray] = None,
                        ground_truth: Optional[np.ndarray] = None,
                        title: str = "Anomaly Detection Results",
                        save_path: Optional[Path] = None) -> plt.Figure:
        """
        Plot anomaly detection results as spatial maps
        
        Args:
            predictions: Binary predictions (H, W)
            confidence: Confidence scores (H, W)
            ground_truth: Ground truth labels (H, W)
            title: Plot title
            save_path: Optional path to save figure
            
        Returns:
            Matplotlib figure object
        """
        n_plots = 1 + (confidence is not None) + (ground_truth is not None)
        fig, axes = plt.subplots(1, n_plots, figsize=(6*n_plots, 5))
        
        if n_plots == 1:
            axes = [axes]
            
        plot_idx = 0
        
        # Plot predictions
        im1 = axes[plot_idx].imshow(predictions, cmap='RdYlBu_r', vmin=0, vmax=1)
        axes[plot_idx].set_title('Anomaly Predictions')
        axes[plot_idx].axis('off')
        plt.colorbar(im1, ax=axes[plot_idx], fraction=0.046, pad=0.04)
        plot_idx += 1
        
        # Plot confidence if available
        if confidence is not None:
            im2 = axes[plot_idx].imshow(confidence, cmap='viridis', vmin=0, vmax=1)
            axes[plot_idx].set_title('Prediction Confidence')
            axes[plot_idx].axis('off')
            plt.colorbar(im2, ax=axes[plot_idx], fraction=0.046, pad=0.04)
            plot_idx += 1
            
        # Plot ground truth if available
        if ground_truth is not None:
            im3 = axes[plot_idx].imshow(ground_truth, cmap='RdYlBu_r', vmin=0, vmax=1)
            axes[plot_idx].set_title('Ground Truth')
            axes[plot_idx].axis('off')
            plt.colorbar(im3, ax=axes[plot_idx], fraction=0.046, pad=0.04)
            
        plt.suptitle(title, fontsize=14)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            
        return fig

    def plot_roc_curve(self, 
                      y_true: np.ndarray,
                      y_scores: np.ndarray,
                      title: str = "ROC Curve",
                      save_path: Optional[Path] = None) -> plt.Figure:
        """
        Plot ROC curve
        
        Args:
            y_true: Ground truth labels
            y_scores: Prediction scores
            title: Plot title
            save_path: Optional path to save figure
            
        Returns:
            Matplotlib figure object
        """
        fpr, tpr, _ = roc_curve(y_true, y_scores)
        auc = roc_auc_score(y_true, y_scores)
        
        fig, ax = plt.subplots(figsize=self.figsize)
        
        ax.plot(fpr, tpr, color='darkorange', lw=2, 
               label=f'ROC curve (AUC = {auc:.3f})')
        ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title(title)
        ax.legend(loc="lower right")
        ax.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            
        return fig

    def plot_precision_recall_curve(self,
                                   y_true: np.ndarray,
                                   y_scores: np.ndarray,
                                   title: str = "Precision-Recall Curve",
                                   save_path: Optional[Path] = None) -> plt.Figure:
        """
        Plot Precision-Recall curve
        
        Args:
            y_true: Ground truth labels
            y_scores: Prediction scores
            title: Plot title
            save_path: Optional path to save figure
            
        Returns:
            Matplotlib figure object
        """
        precision, recall, _ = precision_recall_curve(y_true, y_scores)
        ap = average_precision_score(y_true, y_scores)
        
        fig, ax = plt.subplots(figsize=self.figsize)
        
        ax.plot(recall, precision, color='darkorange', lw=2,
               label=f'PR curve (AP = {ap:.3f})')
        
        # Random baseline
        baseline = np.mean(y_true)
        ax.axhline(y=baseline, color='navy', linestyle='--', 
                  label=f'Random baseline (AP = {baseline:.3f})')
        
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('Recall')
        ax.set_ylabel('Precision')
        ax.set_title(title)
        ax.legend(loc="lower left")
        ax.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            
        return fig

    def plot_confusion_matrix(self,
                             y_true: np.ndarray,
                             y_pred: np.ndarray,
                             title: str = "Confusion Matrix",
                             save_path: Optional[Path] = None) -> plt.Figure:
        """
        Plot confusion matrix
        
        Args:
            y_true: Ground truth labels
            y_pred: Predicted labels
            title: Plot title
            save_path: Optional path to save figure
            
        Returns:
            Matplotlib figure object
        """
        cm = confusion_matrix(y_true, y_pred)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=['Normal', 'Anomaly'],
                   yticklabels=['Normal', 'Anomaly'],
                   ax=ax)
        
        ax.set_xlabel('Predicted Label')
        ax.set_ylabel('True Label')
        ax.set_title(title)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            
        return fig

    def plot_feature_maps(self,
                         feature_maps: List[torch.Tensor],
                         layer_names: Optional[List[str]] = None,
                         max_channels: int = 16,
                         title: str = "CNN Feature Maps",
                         save_path: Optional[Path] = None) -> plt.Figure:
        """
        Visualize CNN feature maps
        
        Args:
            feature_maps: List of feature tensors from CNN layers
            layer_names: Names of layers
            max_channels: Maximum number of channels to display per layer
            title: Plot title
            save_path: Optional path to save figure
            
        Returns:
            Matplotlib figure object
        """
        n_layers = len(feature_maps)
        
        if layer_names is None:
            layer_names = [f'Layer {i+1}' for i in range(n_layers)]
            
        fig, axes = plt.subplots(n_layers, max_channels, 
                               figsize=(max_channels*2, n_layers*2))
        
        if n_layers == 1:
            axes = axes.reshape(1, -1)
            
        for layer_idx, (feature_map, layer_name) in enumerate(zip(feature_maps, layer_names)):
            # Convert to numpy and take first sample
            if isinstance(feature_map, torch.Tensor):
                feature_map = feature_map.detach().cpu().numpy()[0]  # Take first sample
                
            # Handle 3D feature maps (take middle slice)
            if feature_map.ndim == 4:  # (C, D, H, W)
                middle_slice = feature_map.shape[1] // 2
                feature_map = feature_map[:, middle_slice, :, :]
                
            n_channels = min(feature_map.shape[0], max_channels)
            
            for ch_idx in range(n_channels):
                ax = axes[layer_idx, ch_idx]
                im = ax.imshow(feature_map[ch_idx], cmap='viridis')
                ax.set_title(f'{layer_name}\nCh {ch_idx+1}')
                ax.axis('off')
                
            # Hide unused subplots
            for ch_idx in range(n_channels, max_channels):
                axes[layer_idx, ch_idx].axis('off')
                
        plt.suptitle(title, fontsize=14)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            
        return fig

class ExperimentTracker:
    """
    Track and log experiment results
    """
    
    def __init__(self, experiment_name: str, output_dir: Path):
        self.experiment_name = experiment_name
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.results = {}
        self.logger = logging.getLogger(__name__)

    def log_metrics(self, metrics: Dict[str, float], step: Optional[int] = None):
        """Log metrics for current experiment"""
        if step is None:
            step = len(self.results)
            
        self.results[step] = metrics
        
        # Log to console
        metrics_str = ', '.join([f'{k}: {v:.4f}' for k, v in metrics.items()])
        self.logger.info(f"Step {step} - {metrics_str}")

    def save_results(self):
        """Save experiment results to file"""
        results_df = pd.DataFrame(self.results).T
        results_path = self.output_dir / f"{self.experiment_name}_results.csv"
        results_df.to_csv(results_path)
        
        self.logger.info(f"Saved results to {results_path}")

    def plot_training_curves(self, 
                           metrics_to_plot: List[str] = ['loss', 'accuracy'],
                           save_path: Optional[Path] = None) -> plt.Figure:
        """Plot training curves"""
        if not self.results:
            raise ValueError("No results to plot")
            
        df = pd.DataFrame(self.results).T
        
        n_metrics = len(metrics_to_plot)
        fig, axes = plt.subplots(1, n_metrics, figsize=(6*n_metrics, 5))
        
        if n_metrics == 1:
            axes = [axes]
            
        for i, metric in enumerate(metrics_to_plot):
            if metric in df.columns:
                axes[i].plot(df.index, df[metric], marker='o')
                axes[i].set_title(f'Training {metric.title()}')
                axes[i].set_xlabel('Step')
                axes[i].set_ylabel(metric.title())
                axes[i].grid(True, alpha=0.3)
                
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            
        return fig

def evaluate_model_performance(model: torch.nn.Module,
                              data_loader: torch.utils.data.DataLoader,
                              device: torch.device,
                              visualizer: HyperspectralVisualizer,
                              output_dir: Path) -> Dict[str, float]:
    """
    Comprehensive model evaluation
    
    Args:
        model: Trained model to evaluate
        data_loader: Test data loader
        device: Computation device
        visualizer: Visualization object
        output_dir: Directory to save results
        
    Returns:
        Dictionary of evaluation metrics
    """
    model.eval()
    
    all_predictions = []
    all_labels = []
    all_scores = []
    all_features = []
    
    # Collect predictions
    with torch.no_grad():
        for batch in data_loader:
            data = batch['patch'].to(device)
            labels = batch['label']
            
            if hasattr(model, 'forward') and 'hybrid' in str(type(model)).lower():
                # Hybrid model
                outputs = model(data)
                scores = outputs['hybrid_scores'].cpu().numpy()
                preds = outputs['predictions'].cpu().numpy()
            else:
                # CNN model
                logits, features = model(data)
                probs = torch.softmax(logits, dim=1)
                scores = probs[:, 1].cpu().numpy()  # Anomaly probability
                preds = (scores > 0.5).astype(int)
                all_features.append(features.cpu().numpy())
                
            all_predictions.extend(preds)
            all_labels.extend(labels.numpy())
            all_scores.extend(scores)
            
    # Convert to numpy arrays
    y_true = np.array(all_labels)
    y_pred = np.array(all_predictions)
    y_scores = np.array(all_scores)
    
    # Compute metrics
    metrics_calc = AnomalyDetectionMetrics()
    metrics = metrics_calc.compute_all_metrics(y_true, y_pred, y_scores)
    
    # Generate visualizations
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # ROC curve
    roc_fig = visualizer.plot_roc_curve(y_true, y_scores, 
                                       save_path=output_dir / 'roc_curve.png')
    plt.close(roc_fig)
    
    # Precision-Recall curve
    pr_fig = visualizer.plot_precision_recall_curve(y_true, y_scores,
                                                   save_path=output_dir / 'pr_curve.png')
    plt.close(pr_fig)
    
    # Confusion matrix
    cm_fig = visualizer.plot_confusion_matrix(y_true, y_pred,
                                             save_path=output_dir / 'confusion_matrix.png')
    plt.close(cm_fig)
    
    return metrics