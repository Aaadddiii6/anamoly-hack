"""
Simplified Data Loader for Real Datasets
Works with basic packages and handles data loading gracefully
"""

import numpy as np
from pathlib import Path
import logging
from typing import Tuple, Dict, List, Optional, Any
import struct
import os

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SimpleDataLoader:
    """
    Simplified data loader that works without heavy dependencies
    """
    
    def __init__(self, dataset_root: str = "src/datasets"):
        self.dataset_root = Path(dataset_root)
        logger.info(f"Initialized data loader for: {self.dataset_root}")
        
    def examine_datasets(self) -> Dict[str, Any]:
        """
        Examine what datasets are available
        """
        info = {
            'hyperspectral_path': self.dataset_root / "Hypersepctral Anomaly Datasets",
            'thermal_path': self.dataset_root / "Thermal Anomaly Datasets",
            'files_found': {}
        }
        
        # Check hyperspectral files
        hyper_path = info['hyperspectral_path']
        if hyper_path.exists():
            he5_files = list(hyper_path.rglob("*.he5"))
            info['files_found']['hyperspectral'] = [f.name for f in he5_files]
            logger.info(f"Found {len(he5_files)} hyperspectral .he5 files")
            
        # Check thermal files
        thermal_path = info['thermal_path']
        if thermal_path.exists():
            tif_files = list(thermal_path.glob("*.TIF"))
            info['files_found']['thermal'] = [f.name for f in tif_files]
            logger.info(f"Found {len(tif_files)} thermal .TIF files")
            
            # Categorize thermal files
            thermal_bands = [f for f in tif_files if 'ST_B10' in f.name]
            emissivity_files = [f for f in tif_files if 'ST_EMIS' in f.name]
            spectral_bands = [f for f in tif_files if 'SR_B' in f.name]
            
            info['files_found']['thermal_bands'] = len(thermal_bands)
            info['files_found']['emissivity_files'] = len(emissivity_files)
            info['files_found']['spectral_bands'] = len(spectral_bands)
            
        return info
    
    def try_load_with_available_packages(self):
        """
        Try to load data with whatever packages are available
        """
        results = {
            'success': False,
            'data_loaded': {},
            'errors': [],
            'packages_available': {}
        }
        
        # Check what packages are available
        packages_to_check = ['h5py', 'rasterio', 'torch', 'cv2']
        for pkg in packages_to_check:
            try:
                __import__(pkg)
                results['packages_available'][pkg] = True
            except ImportError:
                results['packages_available'][pkg] = False
                
        logger.info(f"Available packages: {results['packages_available']}")
        
        # Try loading hyperspectral data
        if results['packages_available']['h5py']:
            try:
                data = self._load_he5_data()
                if data is not None:
                    results['data_loaded']['hyperspectral'] = data
                    logger.info("Successfully loaded hyperspectral data with h5py")
            except Exception as e:
                results['errors'].append(f"H5PY loading failed: {e}")
        else:
            results['errors'].append("h5py not available - cannot load .he5 files")
            
        # Try loading thermal data
        if results['packages_available']['rasterio']:
            try:
                data = self._load_tif_data()
                if data is not None:
                    results['data_loaded']['thermal'] = data
                    logger.info("Successfully loaded thermal data with rasterio")
            except Exception as e:
                results['errors'].append(f"Rasterio loading failed: {e}")
        else:
            results['errors'].append("rasterio not available - cannot load .TIF files")
            
        # Create synthetic data as fallback
        try:
            synthetic_data = self._create_synthetic_data()
            results['data_loaded']['synthetic'] = synthetic_data
            logger.info("Created synthetic data as fallback")
            results['success'] = True
        except Exception as e:
            results['errors'].append(f"Synthetic data creation failed: {e}")
            
        return results
    
    def _load_he5_data(self):
        """Try to load HDF5/HE5 data"""
        try:
            import h5py
            he5_files = list(self.dataset_root.rglob("*.he5"))
            if not he5_files:
                return None
                
            he5_file = he5_files[0]
            logger.info(f"Attempting to load: {he5_file}")
            
            with h5py.File(he5_file, 'r') as f:
                # Try to find any 3D dataset
                datasets_info = []
                
                def collect_datasets(name, obj):
                    if hasattr(obj, 'shape'):
                        datasets_info.append((name, obj.shape, obj.dtype))
                
                f.visititems(collect_datasets)
                
                # Find the largest 3D dataset (likely the main data)
                valid_datasets = [(name, shape, dtype) for name, shape, dtype in datasets_info 
                                if len(shape) == 3 and np.prod(shape) > 1000]
                
                if valid_datasets:
                    # Sort by size and take the largest
                    valid_datasets.sort(key=lambda x: np.prod(x[1]), reverse=True)
                    dataset_name, shape, dtype = valid_datasets[0]
                    
                    logger.info(f"Loading dataset: {dataset_name}, shape: {shape}, dtype: {dtype}")
                    
                    # Load a subset if the dataset is very large
                    dataset = f[dataset_name]
                    if np.prod(shape) > 100_000_000:  # If > 100MB
                        # Load a subset
                        if len(shape) == 3:
                            subset = dataset[:min(100, shape[0]), :min(100, shape[1]), :]
                        else:
                            subset = dataset[:100, :100]
                        data = np.array(subset)
                    else:
                        data = np.array(dataset)
                    
                    return {
                        'data': data,
                        'shape': data.shape,
                        'dtype': data.dtype,
                        'dataset_name': dataset_name,
                        'file_path': str(he5_file)
                    }
                    
        except ImportError:
            logger.warning("h5py not available")
        except Exception as e:
            logger.error(f"Error loading HE5 data: {e}")
            
        return None
    
    def _load_tif_data(self):
        """Try to load TIFF data"""
        try:
            import rasterio
            
            # Look for thermal band
            thermal_files = list(self.dataset_root.rglob("*ST_B10.TIF"))
            if not thermal_files:
                return None
                
            thermal_file = thermal_files[0]
            logger.info(f"Attempting to load thermal data: {thermal_file}")
            
            with rasterio.open(thermal_file) as src:
                # Read a subset if image is very large
                if src.width * src.height > 10_000_000:  # If > 10M pixels
                    # Read a 1000x1000 subset
                    data = src.read(1, window=rasterio.windows.Window(0, 0, 1000, 1000))
                else:
                    data = src.read(1)
                
                metadata = {
                    'width': src.width,
                    'height': src.height,
                    'crs': str(src.crs) if src.crs else None,
                    'dtype': src.dtypes[0]
                }
            
            return {
                'data': data,
                'shape': data.shape,
                'dtype': data.dtype,
                'metadata': metadata,
                'file_path': str(thermal_file)
            }
            
        except ImportError:
            logger.warning("rasterio not available")
        except Exception as e:
            logger.error(f"Error loading TIF data: {e}")
            
        return None
    
    def _create_synthetic_data(self):
        """Create synthetic hyperspectral and thermal data for demonstration"""
        logger.info("Creating synthetic data for demonstration...")
        
        # Create synthetic hyperspectral data
        height, width, bands = 100, 100, 50
        
        # Generate realistic spectral signatures
        wavelengths = np.linspace(400, 900, bands)
        
        # Create base terrain types
        terrain_patches = []
        
        # Vegetation spectrum (high NIR reflectance)
        vegetation = np.zeros((height//2, width//2, bands))
        for i in range(bands):
            wl = wavelengths[i]
            if wl < 700:  # Visible - low reflectance with green peak
                refl = 0.05 + 0.1 * np.exp(-((wl - 550) / 50) ** 2)
            else:  # NIR - high reflectance
                refl = 0.4 + 0.1 * np.random.normal(0, 0.02)
            vegetation[:, :, i] = refl + np.random.normal(0, 0.02, (height//2, width//2))
        
        # Urban/concrete spectrum (flat, moderate reflectance)
        urban = np.zeros((height//2, width//2, bands))
        for i in range(bands):
            refl = 0.2 + 0.05 * np.random.normal(0, 0.01)
            urban[:, :, i] = refl + np.random.normal(0, 0.01, (height//2, width//2))
        
        # Combine into full image
        hyperspectral_data = np.zeros((height, width, bands))
        hyperspectral_data[:height//2, :width//2, :] = vegetation
        hyperspectral_data[:height//2, width//2:, :] = urban
        hyperspectral_data[height//2:, :width//2, :] = urban
        hyperspectral_data[height//2:, width//2:, :] = vegetation
        
        # Add some anomalies (bright spots representing buildings/infrastructure)
        anomaly_locations = [(25, 25), (75, 75), (25, 75)]
        for y, x in anomaly_locations:
            # Create bright anomaly
            anomaly_spectrum = 0.5 + 0.2 * np.random.random(bands)
            hyperspectral_data[y-2:y+3, x-2:x+3, :] = anomaly_spectrum
        
        # Create synthetic thermal data
        thermal_data = np.zeros((height, width))
        
        # Base temperature (in Kelvin)
        base_temp = 290  # ~17°C
        
        # Vegetation is cooler
        thermal_data[:height//2, :width//2] = base_temp - 5 + np.random.normal(0, 2, (height//2, width//2))
        thermal_data[height//2:, :width//2] = base_temp - 5 + np.random.normal(0, 2, (height//2, width//2))
        
        # Urban areas are warmer
        thermal_data[:height//2, width//2:] = base_temp + 3 + np.random.normal(0, 2, (height//2, width//2))
        thermal_data[height//2:, width//2:] = base_temp + 3 + np.random.normal(0, 2, (height//2, width//2))
        
        # Anomalies are much warmer
        for y, x in anomaly_locations:
            thermal_data[y-2:y+3, x-2:x+3] = base_temp + 15 + np.random.normal(0, 1, (5, 5))
        
        # Create labels (1 for anomaly, 0 for normal)
        labels = np.zeros((height, width))
        for y, x in anomaly_locations:
            labels[y-2:y+3, x-2:x+3] = 1
        
        return {
            'hyperspectral': {
                'data': hyperspectral_data,
                'wavelengths': wavelengths,
                'shape': hyperspectral_data.shape
            },
            'thermal': {
                'data': thermal_data,
                'shape': thermal_data.shape,
                'temperature_range': (thermal_data.min(), thermal_data.max())
            },
            'labels': {
                'data': labels,
                'num_anomalies': len(anomaly_locations),
                'anomaly_locations': anomaly_locations
            }
        }

def create_patches_for_analysis(data: np.ndarray, patch_size: int = 32, stride: int = 16) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
    """
    Create patches from data for analysis
    """
    if len(data.shape) == 2:
        height, width = data.shape
        bands = 1
        data = data[:, :, np.newaxis]
    else:
        height, width, bands = data.shape
    
    patches = []
    coordinates = []
    
    for i in range(0, height - patch_size + 1, stride):
        for j in range(0, width - patch_size + 1, stride):
            patch = data[i:i+patch_size, j:j+patch_size, :]
            patches.append(patch)
            coordinates.append((i, j))
    
    return np.array(patches), coordinates

def simple_anomaly_detection(data: np.ndarray, threshold_factor: float = 2.0) -> np.ndarray:
    """
    Simple statistical anomaly detection
    """
    if len(data.shape) == 3:
        # For hyperspectral data, use spectral angle
        mean_spectrum = np.mean(data, axis=(0, 1))
        
        anomaly_map = np.zeros(data.shape[:2])
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                pixel_spectrum = data[i, j, :]
                # Compute spectral angle
                cos_angle = np.dot(pixel_spectrum, mean_spectrum) / (
                    np.linalg.norm(pixel_spectrum) * np.linalg.norm(mean_spectrum)
                )
                angle = np.arccos(np.clip(cos_angle, -1, 1))
                anomaly_map[i, j] = angle
    else:
        # For thermal data, use statistical deviation
        mean_val = np.mean(data)
        std_val = np.std(data)
        anomaly_map = np.abs(data - mean_val) / std_val
    
    # Threshold to binary anomaly map
    threshold = threshold_factor * np.std(anomaly_map)
    binary_anomalies = anomaly_map > threshold
    
    return binary_anomalies.astype(int), anomaly_map