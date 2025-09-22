"""
Run Anomaly Detection with Real Datasets
This script works with your actual satellite data and minimal dependencies
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
from pathlib import Path
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def main():
    """
    Main function to run anomaly detection with real data
    """
    print("="*60)
    print("AI/ML Hyperspectral & Thermal Anomaly Detection System")
    print("Objective 1: Manmade Anomaly Detection")
    print("="*60)
    
    try:
        # Import our simple data loader
        from objective1.data.simple_loader import SimpleDataLoader, create_patches_for_analysis, simple_anomaly_detection
        
        # Initialize data loader
        loader = SimpleDataLoader()
        
        # Examine available datasets
        print("\n1. EXAMINING DATASETS:")
        print("-" * 30)
        dataset_info = loader.examine_datasets()
        
        for category, files in dataset_info['files_found'].items():
            if isinstance(files, list):
                print(f"{category}: {len(files)} files")
                for f in files[:3]:  # Show first 3 files
                    print(f"  - {f}")
                if len(files) > 3:
                    print(f"  ... and {len(files) - 3} more")
            else:
                print(f"{category}: {files}")
        
        # Try to load real data
        print("\n2. LOADING DATA:")
        print("-" * 20)
        results = loader.try_load_with_available_packages()
        
        print(f"Available packages: {results['packages_available']}")
        print(f"Data loaded: {list(results['data_loaded'].keys())}")
        
        if results['errors']:
            print("Errors encountered:")
            for error in results['errors']:
                print(f"  - {error}")
        
        # Analyze loaded data
        print("\n3. DATA ANALYSIS:")
        print("-" * 20)
        
        analysis_results = {}
        
        # Process each type of loaded data
        for data_type, data_info in results['data_loaded'].items():
            print(f"\nAnalyzing {data_type} data:")
            
            if data_type == 'hyperspectral' and 'data' in data_info:
                data = data_info['data']
                print(f"  Shape: {data.shape}")
                print(f"  Data type: {data.dtype}")
                print(f"  Value range: {data.min():.3f} to {data.max():.3f}")
                
                # Create patches for analysis
                if len(data.shape) == 3 and data.shape[2] > 1:
                    patches, coords = create_patches_for_analysis(data, patch_size=32, stride=16)
                    print(f"  Created {len(patches)} patches for analysis")
                    
                    # Simple anomaly detection
                    binary_anomalies, anomaly_scores = simple_anomaly_detection(data)
                    num_anomalies = np.sum(binary_anomalies)
                    total_pixels = binary_anomalies.size
                    anomaly_percentage = (num_anomalies / total_pixels) * 100
                    
                    print(f"  Detected {num_anomalies} anomalous pixels ({anomaly_percentage:.2f}%)")
                    
                    analysis_results[data_type] = {
                        'patches': patches,
                        'coordinates': coords,
                        'anomaly_map': binary_anomalies,
                        'anomaly_scores': anomaly_scores,
                        'num_anomalies': num_anomalies
                    }
            
            elif data_type == 'thermal' and 'data' in data_info:
                data = data_info['data']
                print(f"  Shape: {data.shape}")
                print(f"  Data type: {data.dtype}")
                print(f"  Temperature range: {data.min():.1f}K to {data.max():.1f}K")
                print(f"  Temperature range: {data.min()-273.15:.1f}°C to {data.max()-273.15:.1f}°C")
                
                # Simple thermal anomaly detection
                binary_anomalies, anomaly_scores = simple_anomaly_detection(data, threshold_factor=2.5)
                num_anomalies = np.sum(binary_anomalies)
                total_pixels = binary_anomalies.size
                anomaly_percentage = (num_anomalies / total_pixels) * 100
                
                print(f"  Detected {num_anomalies} thermal anomalies ({anomaly_percentage:.2f}%)")
                
                analysis_results[data_type] = {
                    'anomaly_map': binary_anomalies,
                    'anomaly_scores': anomaly_scores,
                    'num_anomalies': num_anomalies
                }
            
            elif data_type == 'synthetic':
                print("  Using synthetic data for demonstration:")
                
                # Hyperspectral synthetic data
                if 'hyperspectral' in data_info:
                    hyper_data = data_info['hyperspectral']['data']
                    print(f"  Hyperspectral shape: {hyper_data.shape}")
                    print(f"  Wavelength range: {data_info['hyperspectral']['wavelengths'][0]:.0f}-{data_info['hyperspectral']['wavelengths'][-1]:.0f} nm")
                    
                    binary_anomalies, anomaly_scores = simple_anomaly_detection(hyper_data)
                    num_anomalies = np.sum(binary_anomalies)
                    print(f"  Detected {num_anomalies} hyperspectral anomalies")
                    
                    analysis_results['synthetic_hyperspectral'] = {
                        'data': hyper_data,
                        'anomaly_map': binary_anomalies,
                        'anomaly_scores': anomaly_scores
                    }
                
                # Thermal synthetic data
                if 'thermal' in data_info:
                    thermal_data = data_info['thermal']['data']
                    print(f"  Thermal shape: {thermal_data.shape}")
                    temp_range = data_info['thermal']['temperature_range']
                    print(f"  Temperature range: {temp_range[0]:.1f}K to {temp_range[1]:.1f}K")
                    
                    binary_anomalies, anomaly_scores = simple_anomaly_detection(thermal_data, threshold_factor=2.0)
                    num_anomalies = np.sum(binary_anomalies)
                    print(f"  Detected {num_anomalies} thermal anomalies")
                    
                    analysis_results['synthetic_thermal'] = {
                        'data': thermal_data,
                        'anomaly_map': binary_anomalies,
                        'anomaly_scores': anomaly_scores
                    }
                
                # Ground truth labels
                if 'labels' in data_info:
                    labels = data_info['labels']['data']
                    true_anomalies = np.sum(labels)
                    print(f"  Ground truth: {true_anomalies} true anomalies at {data_info['labels']['num_anomalies']} locations")
        
        # Create visualizations
        print("\n4. CREATING VISUALIZATIONS:")
        print("-" * 30)
        
        output_dir = Path("results")
        output_dir.mkdir(exist_ok=True)
        
        visualization_count = 0
        
        for data_type, analysis in analysis_results.items():
            try:
                if 'anomaly_map' in analysis:
                    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
                    
                    # Plot anomaly scores
                    im1 = axes[0].imshow(analysis['anomaly_scores'], cmap='hot')
                    axes[0].set_title(f'{data_type.title()} - Anomaly Scores')
                    axes[0].axis('off')
                    plt.colorbar(im1, ax=axes[0])
                    
                    # Plot binary anomaly map
                    im2 = axes[1].imshow(analysis['anomaly_map'], cmap='RdYlBu_r')
                    axes[1].set_title(f'{data_type.title()} - Detected Anomalies')
                    axes[1].axis('off')
                    plt.colorbar(im2, ax=axes[1])
                    
                    plt.tight_layout()
                    save_path = output_dir / f"{data_type}_anomaly_detection.png"
                    plt.savefig(save_path, dpi=150, bbox_inches='tight')
                    plt.close()
                    
                    print(f"  Saved: {save_path}")
                    visualization_count += 1
                    
            except Exception as e:
                print(f"  Error creating visualization for {data_type}: {e}")
        
        # Generate summary report
        print("\n5. SUMMARY REPORT:")
        print("-" * 20)
        
        report_lines = [
            "ANOMALY DETECTION RESULTS SUMMARY",
            "=" * 40,
            f"Datasets processed: {len(analysis_results)}",
            f"Visualizations created: {visualization_count}",
            f"Output directory: {output_dir.absolute()}",
            ""
        ]
        
        for data_type, analysis in analysis_results.items():
            if 'num_anomalies' in analysis:
                report_lines.extend([
                    f"{data_type.upper()}:",
                    f"  - Anomalies detected: {analysis['num_anomalies']}",
                    f"  - Data shape: {analysis.get('data', analysis.get('anomaly_map')).shape}",
                    ""
                ])
        
        # Save report
        report_path = output_dir / "detection_report.txt"
        with open(report_path, 'w') as f:
            f.write('\n'.join(report_lines))
        
        for line in report_lines:
            print(line)
        
        print(f"Full report saved to: {report_path}")
        
        print("\n" + "="*60)
        print("EXECUTION COMPLETED SUCCESSFULLY!")
        print("="*60)
        
        return {
            'status': 'success',
            'datasets_processed': len(analysis_results),
            'visualizations_created': visualization_count,
            'output_directory': str(output_dir.absolute())
        }
        
    except Exception as e:
        logger.error(f"Execution failed: {e}")
        print(f"\nERROR: {e}")
        return {
            'status': 'error',
            'error': str(e)
        }

if __name__ == "__main__":
    result = main()
    
    print(f"\nFinal result: {result}")
    
    if result['status'] == 'success':
        print("\nNext steps:")
        print("1. Check the 'results' folder for visualizations")
        print("2. Install PyTorch when network is stable: pip install torch")
        print("3. Install advanced packages: pip install rasterio h5py")
        print("4. Run full deep learning pipeline with: python src/objective1/main.py")
    else:
        print("\nTroubleshooting:")
        print("1. Ensure datasets are in src/datasets/ folder")
        print("2. Check that Python has write permissions")
        print("3. Install minimal requirements: pip install numpy matplotlib scikit-learn")