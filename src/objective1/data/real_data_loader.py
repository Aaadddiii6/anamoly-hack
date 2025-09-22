"""
Real Data Loader for Hyperspectral and Thermal Satellite Data
Handles PRS hyperspectral data (.he5) and Landsat 9 thermal data (.TIF)
"""

import numpy as np
import h5py
import rasterio
from pathlib import Path
import logging
from typing import Tuple, Dict, List, Optional, Union
import glob
import re

class RealDataLoader:
    """
    Loader for real satellite datasets including PRS hyperspectral and Landsat thermal data
    """
    
    def __init__(self, dataset_root: str = "src/datasets"):
        self.dataset_root = Path(dataset_root)
        self.logger = logging.getLogger(__name__)
        
        # Dataset paths
        self.hyperspectral_path = self.dataset_root / "Hypersepctral Anomaly Datasets"
        self.thermal_path = self.dataset_root / "Thermal Anomaly Datasets"
        
    def load_prs_hyperspectral(self) -> Tuple[np.ndarray, Dict]:
        """
        Load PRS hyperspectral data from .he5 file
        
        Returns:
            Tuple of (hyperspectral_data, metadata)
        """
        # Find the .he5 file
        he5_files = list(self.hyperspectral_path.rglob("*.he5"))
        
        if not he5_files:
            raise FileNotFoundError("No .he5 hyperspectral files found")
            
        he5_file = he5_files[0]
        self.logger.info(f"Loading hyperspectral data from: {he5_file}")
        
        try:
            with h5py.File(he5_file, 'r') as f:
                # Explore the structure of the HDF5 file
                self._explore_h5_structure(f)
                
                # Try to find the main data array
                # Common paths in PRS data
                possible_paths = [
                    'HDFEOS/GRIDS/PRS_L2D/Data Fields',
                    'Data',
                    'Reflectance',
                    'DN'
                ]
                
                data = None
                metadata = {}
                
                for path in possible_paths:
                    try:
                        group = f[path]
                        # Get all datasets in this group
                        datasets = list(group.keys())
                        self.logger.info(f"Found datasets in {path}: {datasets}")
                        
                        # Look for the main reflectance data
                        for dataset_name in datasets:
                            dataset = group[dataset_name]
                            if len(dataset.shape) >= 3:  # Should be 3D for hyperspectral
                                data = np.array(dataset)
                                metadata['dataset_path'] = f"{path}/{dataset_name}"
                                metadata['shape'] = data.shape
                                metadata['dtype'] = data.dtype
                                break
                        if data is not None:
                            break
                    except KeyError:
                        continue
                
                if data is None:
                    # Fallback: try to get any 3D dataset
                    data, metadata = self._find_3d_dataset(f)
                    
                if data is None:
                    raise ValueError("Could not find hyperspectral data in the .he5 file")
                
                # Ensure data is in format (height, width, bands)
                if len(data.shape) == 3:
                    # If shape is (bands, height, width), transpose to (height, width, bands)
                    if data.shape[0] < data.shape[2]:
                        data = np.transpose(data, (1, 2, 0))
                
                self.logger.info(f"Loaded hyperspectral data shape: {data.shape}")
                
                # Add wavelength information (approximate for PRS data)
                if data.shape[-1] > 1:
                    # Estimate wavelengths for PRS data (typically 400-900nm range)
                    num_bands = data.shape[-1]
                    wavelengths = np.linspace(400, 900, num_bands)
                    metadata['wavelengths'] = wavelengths
                
                return data, metadata
                
        except Exception as e:
            self.logger.error(f"Error loading hyperspectral data: {e}")
            raise
    
    def _explore_h5_structure(self, h5_file, path="", max_depth=3, current_depth=0):
        """Explore HDF5 file structure"""
        if current_depth >= max_depth:
            return
            
        items = []
        try:
            for key in h5_file.keys():
                full_path = f"{path}/{key}" if path else key
                item = h5_file[key]
                
                if hasattr(item, 'keys'):  # Group
                    items.append(f"GROUP: {full_path}")
                    self._explore_h5_structure(item, full_path, max_depth, current_depth + 1)
                else:  # Dataset
                    shape_info = f"shape={item.shape}, dtype={item.dtype}" if hasattr(item, 'shape') else ""
                    items.append(f"DATASET: {full_path} {shape_info}")
                    
        except Exception as e:
            items.append(f"ERROR exploring {path}: {e}")
            
        if current_depth == 0:
            self.logger.info("HDF5 Structure:\n" + "\n".join(items[:20]))  # Limit output
    
    def _find_3d_dataset(self, h5_file) -> Tuple[Optional[np.ndarray], Dict]:
        """Find any 3D dataset in the HDF5 file"""
        def visit_func(name, obj):
            if hasattr(obj, 'shape') and len(obj.shape) == 3:
                # Found a 3D dataset
                return obj
        
        try:
            # This is a more complex search through the file
            result = None
            def find_3d(name ):
                nonlocal result
                obj = h5_file[name]
                if hasattr(obj, 'shape') and len(obj.shape) == 3:
                    result = (np.array(obj), {'dataset_path': name, 'shape': obj.shape, 'dtype': obj.dtype})
                    return True
                return False
            
            h5_file.visit(find_3d)
            return result if result else (None, {})
            
        except Exception as e:
            self.logger.error(f"Error finding 3D dataset: {e}")
            return None, {}
    
    def load_landsat_thermal(self) -> Tuple[np.ndarray, Optional[np.ndarray], Dict]:
        """
        Load Landsat 9 thermal data including temperature and emissivity
        
        Returns:
            Tuple of (thermal_data, emissivity_data, metadata)
        """
        # Find thermal band (ST_B10) and emissivity (ST_EMIS) files
        thermal_files = list(self.thermal_path.glob("*ST_B10.TIF"))
        emissivity_files = list(self.thermal_path.glob("*ST_EMIS.TIF"))
        
        if not thermal_files:
            raise FileNotFoundError("No Landsat thermal band files found (*ST_B10.TIF)")
        
        thermal_file = thermal_files[0]
        self.logger.info(f"Loading thermal data from: {thermal_file}")
        
        try:
            # Load thermal band
            with rasterio.open(thermal_file) as src:
                thermal_data = src.read(1)  # Read first (and only) band
                thermal_meta = {
                    'crs': src.crs,
                    'transform': src.transform,
                    'width': src.width,
                    'height': src.height,
                    'dtype': src.dtypes[0],
                    'nodata': src.nodata
                }
            
            # Load emissivity if available
            emissivity_data = None
            if emissivity_files:
                emissivity_file = emissivity_files[0]
                self.logger.info(f"Loading emissivity data from: {emissivity_file}")
                
                with rasterio.open(emissivity_file) as src:
                    emissivity_data = src.read(1)
                    
            # Convert digital numbers to temperature (Kelvin)
            # Landsat thermal data scaling factors (check MTL file for exact values)
            thermal_data = thermal_data * 0.00341802 + 149.0  # Approximate scaling
            
            self.logger.info(f"Loaded thermal data shape: {thermal_data.shape}")
            if emissivity_data is not None:
                self.logger.info(f"Loaded emissivity data shape: {emissivity_data.shape}")
                
            return thermal_data, emissivity_data, thermal_meta
            
        except Exception as e:
            self.logger.error(f"Error loading thermal data: {e}")
            raise
    
    def load_all_landsat_bands(self) -> Tuple[np.ndarray, Dict]:
        """
        Load all Landsat 9 spectral bands for multispectral analysis
        
        Returns:
            Tuple of (multispectral_data, metadata)
        """
        # Find all spectral bands (SR_B1 through SR_B7)
        band_files = {}
        for i in range(1, 8):  # Bands 1-7
            pattern = f"*SR_B{i}.TIF"
            files = list(self.thermal_path.glob(pattern))
            if files:
                band_files[f'B{i}'] = files[0]
        
        if not band_files:
            raise FileNotFoundError("No Landsat spectral band files found")
            
        self.logger.info(f"Found {len(band_files)} spectral bands")
        
        # Load all bands
        bands_data = []
        metadata = {}
        
        for band_name in sorted(band_files.keys()):
            band_file = band_files[band_name]
            
            with rasterio.open(band_file) as src:
                band_data = src.read(1)
                bands_data.append(band_data)
                
                if not metadata:  # Store metadata from first band
                    metadata = {
                        'crs': src.crs,
                        'transform': src.transform,
                        'width': src.width,
                        'height': src.height,
                        'dtype': src.dtypes[0],
                        'nodata': src.nodata
                    }
        
        # Stack bands into 3D array (height, width, bands)
        multispectral_data = np.stack(bands_data, axis=-1)
        
        # Add band wavelengths (Landsat 9 center wavelengths in nm)
        band_wavelengths = {
            'B1': 443,   # Coastal/Aerosol
            'B2': 482,   # Blue
            'B3': 562,   # Green
            'B4': 655,   # Red
            'B5': 865,   # NIR
            'B6': 1610,  # SWIR1
            'B7': 2200   # SWIR2
        }
        
        wavelengths = [band_wavelengths[f'B{i}'] for i in range(1, len(bands_data) + 1)]
        metadata['wavelengths'] = np.array(wavelengths)
        metadata['band_names'] = list(band_files.keys())
        
        self.logger.info(f"Loaded multispectral data shape: {multispectral_data.shape}")
        
        return multispectral_data, metadata
    
    def create_patches_from_real_data(self, data: np.ndarray, 
                                    patch_size: int = 64, 
                                    overlap: float = 0.5,
                                    min_valid_pixels: float = 0.8) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
        """
        Extract patches from real satellite data
        
        Args:
            data: Input data (height, width, bands)
            patch_size: Size of patches to extract
            overlap: Overlap between patches
            min_valid_pixels: Minimum fraction of valid (non-zero) pixels required
            
        Returns:
            Tuple of (patches, coordinates)
        """
        if len(data.shape) == 2:
            data = data[:, :, np.newaxis]  # Add band dimension
            
        height, width, bands = data.shape
        stride = int(patch_size * (1 - overlap))
        
        patches = []
        coordinates = []
        
        for i in range(0, height - patch_size + 1, stride):
            for j in range(0, width - patch_size + 1, stride):
                patch = data[i:i+patch_size, j:j+patch_size, :]
                
                # Check if patch has enough valid pixels
                valid_pixels = np.mean(patch > 0)  # Assuming 0 is nodata
                
                if valid_pixels >= min_valid_pixels:
                    # Apply quality filtering
                    if self._is_valid_patch(patch):
                        patches.append(patch)
                        coordinates.append((i, j))
        
        patches = np.array(patches)
        self.logger.info(f"Extracted {len(patches)} valid patches of size {patch_size}x{patch_size}")
        
        return patches, coordinates
    
    def _is_valid_patch(self, patch: np.ndarray) -> bool:
        """
        Check if a patch is valid for processing
        
        Args:
            patch: Patch data
            
        Returns:
            True if patch is valid
        """
        # Check for reasonable value ranges
        if patch.max() == 0 or patch.min() == patch.max():
            return False
            
        # Check for extreme values (likely clouds or errors)
        if np.any(patch > 10000) or np.any(patch < 0):
            # For reflectance data, values should be reasonable
            return False
            
        # Check for sufficient variation
        std_dev = np.std(patch)
        if std_dev < 1:  # Very low variation might indicate water or uniform areas
            return False
            
        return True
    
    def get_dataset_info(self) -> Dict:
        """
        Get information about available datasets
        
        Returns:
            Dictionary with dataset information
        """
        info = {
            'hyperspectral_available': len(list(self.hyperspectral_path.rglob("*.he5"))) > 0,
            'thermal_available': len(list(self.thermal_path.glob("*ST_B10.TIF"))) > 0,
            'multispectral_available': len(list(self.thermal_path.glob("*SR_B1.TIF"))) > 0,
            'hyperspectral_files': [f.name for f in self.hyperspectral_path.rglob("*.he5")],
            'thermal_files': [f.name for f in self.thermal_path.glob("*ST_*.TIF")],
            'multispectral_files': [f.name for f in self.thermal_path.glob("*SR_B*.TIF")]
        }
        
        return info

# Example usage function
def load_real_datasets(dataset_root: str = "src/datasets") -> Dict:
    """
    Load all available real datasets
    
    Args:
        dataset_root: Root directory of datasets
        
    Returns:
        Dictionary containing loaded datasets
    """
    loader = RealDataLoader(dataset_root)
    datasets = {}
    
    # Get dataset info
    info = loader.get_dataset_info()
    print("Dataset Information:")
    for key, value in info.items():
        print(f"  {key}: {value}")
    
    try:
        # Load hyperspectral data
        if info['hyperspectral_available']:
            hyper_data, hyper_meta = loader.load_prs_hyperspectral()
            datasets['hyperspectral'] = {
                'data': hyper_data,
                'metadata': hyper_meta
            }
    except Exception as e:
        print(f"Could not load hyperspectral data: {e}")
    
    try:
        # Load thermal data
        if info['thermal_available']:
            thermal_data, emis_data, thermal_meta = loader.load_landsat_thermal()
            datasets['thermal'] = {
                'temperature': thermal_data,
                'emissivity': emis_data,
                'metadata': thermal_meta
            }
    except Exception as e:
        print(f"Could not load thermal data: {e}")
    
    try:
        # Load multispectral data
        if info['multispectral_available']:
            multi_data, multi_meta = loader.load_all_landsat_bands()
            datasets['multispectral'] = {
                'data': multi_data,
                'metadata': multi_meta
            }
    except Exception as e:
        print(f"Could not load multispectral data: {e}")
    
    return datasets