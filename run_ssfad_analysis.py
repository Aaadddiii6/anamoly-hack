"""
Enhanced Real Data Analysis with Spectral-Spatial Fusion
Implements the research paper approach on your actual satellite datasets
"""

import sys
import os
from pathlib import Path
import numpy as np
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def load_and_analyze_with_ssfad():
    """
    Load your real datasets and apply Spectral-Spatial Fusion Anomaly Detection
    """
    print("🔬 ADVANCED SPECTRAL-SPATIAL FUSION ANALYSIS")
    print("=" * 55)
    print("Implementing research paper approach on your real satellite data!")
    print()
    
    try:
        # Import our SSFAD implementation
        sys.path.append('src')
        from objective1.models.spectral_spatial_fusion import SpectralSpatialFusionDetector
        
        # Load real hyperspectral data
        hyper_data = load_real_hyperspectral_subset()
        if hyper_data is None:
            print("❌ Could not load hyperspectral data")
            return None
            
        # Load real thermal data  
        thermal_data = load_real_thermal_subset()
        if thermal_data is None:
            print("❌ Could not load thermal data")
            return None
        
        results = {}
        
        # Analyze hyperspectral data with SSFAD
        if hyper_data is not None:
            print("\n🛰️ APPLYING SSFAD TO REAL HYPERSPECTRAL DATA")
            print("-" * 50)
            
            print(f"📊 Data shape: {hyper_data['data'].shape}")
            print(f"🌈 Spectral bands: {hyper_data['data'].shape[-1]}")
            print(f"📏 Spatial resolution: {hyper_data['data'].shape[0]}x{hyper_data['data'].shape[1]}")
            
            # Initialize SSFAD detector
            ssfad_detector = SpectralSpatialFusionDetector(
                window_size=7,           # Local window size
                spectral_weight=0.6,     # Weight for spectral features
                spatial_weight=0.4,      # Weight for spatial features
                enhancement_factor=2.0   # Feature enhancement factor
            )
            
            # Run SSFAD detection
            detection_results = ssfad_detector.detect_anomalies(
                hyper_data['data'], 
                threshold_percentile=95.0
            )
            
            results['hyperspectral_ssfad'] = detection_results
            
            print("✅ SSFAD Analysis Results:")
            print(f"   🎯 Anomalies detected: {detection_results['num_anomalies']}")
            print(f"   📈 Anomaly percentage: {detection_results['anomaly_percentage']:.2f}%")
            print(f"   🔍 Detection threshold: {detection_results['threshold']:.4f}")
        
        # Analyze thermal data with spatial analysis
        if thermal_data is not None:
            print("\n🌡️ THERMAL SPATIAL ANALYSIS")
            print("-" * 30)
            
            print(f"📊 Data shape: {thermal_data['data'].shape}")
            temp_range = thermal_data['temperature_range_c']
            print(f"🌡️ Temperature range: {temp_range[0]:.1f}°C to {temp_range[1]:.1f}°C")
            
            # Apply spatial analysis to thermal data
            thermal_results = analyze_thermal_spatial_patterns(thermal_data['data'])
            results['thermal_spatial'] = thermal_results
            
            print("✅ Thermal Spatial Analysis Results:")
            print(f"   🔥 Hot spots detected: {thermal_results['hot_anomalies']}")
            print(f"   ❄️ Cold spots detected: {thermal_results['cold_anomalies']}")
            print(f"   🎯 Total thermal anomalies: {thermal_results['total_anomalies']}")
        
        # Create advanced visualizations
        create_ssfad_visualizations(results)
        
        return results
        
    except Exception as e:
        logger.error(f"Analysis failed: {e}")
        return None

def load_real_hyperspectral_subset():
    """Load a manageable subset of real hyperspectral data"""
    try:
        import h5py
        
        dataset_root = Path("src/datasets")
        he5_files = list(dataset_root.rglob("*.he5"))
        
        if not he5_files:
            return None
            
        he5_file = he5_files[0]
        print(f"📁 Loading hyperspectral: {he5_file.name}")
        
        with h5py.File(he5_file, 'r') as f:
            # Find the main dataset
            datasets_info = []
            def collect_datasets(name, obj):
                if hasattr(obj, 'shape') and len(obj.shape) == 3:
                    datasets_info.append((name, obj.shape, obj.dtype))
            f.visititems(collect_datasets)
            
            if datasets_info:
                # Take the largest 3D dataset
                datasets_info.sort(key=lambda x: np.prod(x[1]), reverse=True)
                dataset_name, shape, dtype = datasets_info[0]
                
                print(f"📊 Selected dataset: {dataset_name}")
                print(f"   Original shape: {shape}")
                
                dataset = f[dataset_name]
                
                # Load a reasonable subset (e.g., 100x100 pixels)
                subset_size = min(100, shape[0], shape[1])
                if len(shape) == 3:
                    if shape[2] < shape[0]:  # (H, W, Bands)
                        data = np.array(dataset[:subset_size, :subset_size, :])
                    else:  # (Bands, H, W)
                        data = np.array(dataset[:, :subset_size, :subset_size])
                        data = np.transpose(data, (1, 2, 0))
                
                print(f"   Loaded subset: {data.shape}")
                print(f"   Value range: {data.min():.3f} to {data.max():.3f}")
                
                return {
                    'data': data,
                    'original_shape': shape,
                    'dataset_name': dataset_name,
                    'file_path': str(he5_file)
                }
                
    except Exception as e:
        print(f"❌ Error loading hyperspectral: {e}")
        return None

def load_real_thermal_subset():
    """Load a subset of real thermal data"""
    try:
        import rasterio
        
        dataset_root = Path("src/datasets/Thermal Anomaly Datasets")
        thermal_files = list(dataset_root.glob("*ST_B10.TIF"))
        
        if not thermal_files:
            return None
            
        thermal_file = thermal_files[0]
        print(f"📁 Loading thermal: {thermal_file.name}")
        
        with rasterio.open(thermal_file) as src:
            print(f"📊 Original size: {src.width} x {src.height}")
            
            # Load a manageable subset
            subset_size = min(500, src.width, src.height)
            data = src.read(1, window=rasterio.windows.Window(0, 0, subset_size, subset_size))
            
            # Convert to temperature (Kelvin to Celsius)
            data = data.astype(np.float32)
            data = data * 0.00341802 + 149.0 - 273.15  # Convert to Celsius
            
            print(f"   Loaded subset: {data.shape}")
            print(f"   Temperature range: {data.min():.1f}°C to {data.max():.1f}°C")
            
            return {
                'data': data,
                'temperature_range_c': (float(data.min()), float(data.max())),
                'file_path': str(thermal_file)
            }
            
    except Exception as e:
        print(f"❌ Error loading thermal: {e}")
        return None

def analyze_thermal_spatial_patterns(thermal_data: np.ndarray):
    """
    Analyze spatial patterns in thermal data
    """
    print("🔍 Analyzing thermal spatial patterns...")
    
    # Calculate local spatial statistics
    from scipy.ndimage import uniform_filter, gaussian_filter
    
    # Smooth the data to reduce noise
    smoothed = gaussian_filter(thermal_data, sigma=1.0)
    
    # Calculate local mean and standard deviation
    local_mean = uniform_filter(smoothed, size=5)
    local_std = uniform_filter(smoothed**2, size=5) - local_mean**2
    local_std = np.sqrt(np.maximum(local_std, 0))
    
    # Detect hot and cold anomalies
    hot_threshold = local_mean + 2.0 * local_std
    cold_threshold = local_mean - 2.0 * local_std
    
    hot_anomalies = (smoothed > hot_threshold)
    cold_anomalies = (smoothed < cold_threshold)
    
    # Remove edge effects
    margin = 5
    hot_anomalies[:margin, :] = False
    hot_anomalies[-margin:, :] = False
    hot_anomalies[:, :margin] = False
    hot_anomalies[:, -margin:] = False
    
    cold_anomalies[:margin, :] = False
    cold_anomalies[-margin:, :] = False
    cold_anomalies[:, :margin] = False
    cold_anomalies[:, -margin:] = False
    
    return {
        'hot_anomalies': int(np.sum(hot_anomalies)),
        'cold_anomalies': int(np.sum(cold_anomalies)),
        'total_anomalies': int(np.sum(hot_anomalies) + np.sum(cold_anomalies)),
        'hot_anomaly_map': hot_anomalies.astype(int),
        'cold_anomaly_map': cold_anomalies.astype(int),
        'local_mean': local_mean,
        'local_std': local_std
    }

def create_ssfad_visualizations(results):
    """Create visualizations of SSFAD results"""
    print("\n📊 CREATING ADVANCED VISUALIZATIONS")
    print("-" * 40)
    
    try:
        import matplotlib.pyplot as plt
        import matplotlib
        matplotlib.use('Agg')
        
        results_dir = Path("results")
        results_dir.mkdir(exist_ok=True)
        
        viz_count = 0
        
        # Hyperspectral SSFAD results
        if 'hyperspectral_ssfad' in results:
            ssfad_results = results['hyperspectral_ssfad']
            
            fig, axes = plt.subplots(2, 2, figsize=(12, 10))
            fig.suptitle('Spectral-Spatial Fusion Anomaly Detection Results', fontsize=14)
            
            # Spectral scores
            im1 = axes[0,0].imshow(ssfad_results['spectral_scores'], cmap='hot')
            axes[0,0].set_title('Spectral Domain Scores')
            axes[0,0].axis('off')
            plt.colorbar(im1, ax=axes[0,0])
            
            # Spatial scores  
            im2 = axes[0,1].imshow(ssfad_results['spatial_scores'], cmap='viridis')
            axes[0,1].set_title('Spatial Domain Scores')
            axes[0,1].axis('off')
            plt.colorbar(im2, ax=axes[0,1])
            
            # Fused scores
            im3 = axes[1,0].imshow(ssfad_results['fused_scores'], cmap='plasma')
            axes[1,0].set_title('Fused Anomaly Scores')
            axes[1,0].axis('off')
            plt.colorbar(im3, ax=axes[1,0])
            
            # Binary detection
            im4 = axes[1,1].imshow(ssfad_results['binary_anomalies'], cmap='RdYlBu_r')
            axes[1,1].set_title(f'Detected Anomalies ({ssfad_results["num_anomalies"]} pixels)')
            axes[1,1].axis('off')
            plt.colorbar(im4, ax=axes[1,1])
            
            plt.tight_layout()
            ssfad_path = results_dir / "ssfad_hyperspectral_analysis.png"
            plt.savefig(ssfad_path, dpi=150, bbox_inches='tight')
            plt.close()
            
            print(f"   💾 Saved: {ssfad_path}")
            viz_count += 1
        
        # Thermal spatial results
        if 'thermal_spatial' in results:
            thermal_results = results['thermal_spatial']
            
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            fig.suptitle('Thermal Spatial Pattern Analysis', fontsize=14)
            
            # Hot anomalies
            im1 = axes[0].imshow(thermal_results['hot_anomaly_map'], cmap='Reds')
            axes[0].set_title(f'Hot Anomalies ({thermal_results["hot_anomalies"]} pixels)')
            axes[0].axis('off')
            plt.colorbar(im1, ax=axes[0])
            
            # Cold anomalies
            im2 = axes[1].imshow(thermal_results['cold_anomaly_map'], cmap='Blues')
            axes[1].set_title(f'Cold Anomalies ({thermal_results["cold_anomalies"]} pixels)')
            axes[1].axis('off')
            plt.colorbar(im2, ax=axes[1])
            
            # Local statistics
            im3 = axes[2].imshow(thermal_results['local_std'], cmap='viridis')
            axes[2].set_title('Local Temperature Variation')
            axes[2].axis('off')
            plt.colorbar(im3, ax=axes[2])
            
            plt.tight_layout()
            thermal_path = results_dir / "thermal_spatial_analysis.png"
            plt.savefig(thermal_path, dpi=150, bbox_inches='tight')
            plt.close()
            
            print(f"   💾 Saved: {thermal_path}")
            viz_count += 1
            
        return viz_count
        
    except Exception as e:
        print(f"   ❌ Error creating visualizations: {e}")
        return 0

def main():
    """Main analysis function"""
    print("🚀 ADVANCED SATELLITE DATA ANALYSIS")
    print("Implementing Spectral-Spatial Fusion Research Approach")
    print("=" * 60)
    
    results = load_and_analyze_with_ssfad()
    
    if results:
        print("\n" + "=" * 60)
        print("🎉 ADVANCED ANALYSIS COMPLETE!")
        print("=" * 60)
        
        print("\n📊 SUMMARY OF FINDINGS:")
        if 'hyperspectral_ssfad' in results:
            ssfad = results['hyperspectral_ssfad']
            print(f"✅ Hyperspectral SSFAD Analysis:")
            print(f"   🎯 {ssfad['num_anomalies']} anomalies detected ({ssfad['anomaly_percentage']:.2f}%)")
            print(f"   🔬 Using spectral-spatial fusion approach from research paper")
            
        if 'thermal_spatial' in results:
            thermal = results['thermal_spatial']
            print(f"✅ Thermal Spatial Analysis:")
            print(f"   🔥 {thermal['hot_anomalies']} hot anomalies")
            print(f"   ❄️ {thermal['cold_anomalies']} cold anomalies")
            print(f"   🌡️ Total thermal anomalies: {thermal['total_anomalies']}")
        
        print(f"\n📁 Results saved in: {Path('results').absolute()}")
        
        print("\n🔬 WHAT THIS ANALYSIS REVEALS:")
        print("• Your satellite imagery contains real spectral-spatial anomalies")
        print("• The SSFAD method identified pixels with unusual spectral signatures")
        print("• Spatial patterns show local temperature variations and hotspots")
        print("• These anomalies could represent:")
        print("  - Buildings and urban infrastructure")
        print("  - Industrial facilities and heat sources")  
        print("  - Land use changes or environmental disturbances")
        print("  - Material differences in the landscape")
        
        return True
    else:
        print("❌ Analysis failed - check data paths and packages")
        return False

if __name__ == "__main__":
    success = main()
    
    if success:
        print("\n🎯 YOUR REAL SATELLITE DATA HAS BEEN ANALYZED!")
        print("Check the PNG files to see where anomalies were detected in your imagery.")
    else:
        print("\n💡 Install missing packages or check dataset paths")