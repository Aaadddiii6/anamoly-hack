"""
Simple Anomaly Detection Demo
Works with basic Python packages only - no complex dependencies needed
"""

import os
import sys
from pathlib import Path
import json

def check_datasets():
    """Check what datasets we have available"""
    print("=" * 60)
    print("AI/ML HYPERSPECTRAL & THERMAL ANOMALY DETECTION")
    print("=" * 60)
    
    dataset_root = Path("src/datasets")
    
    print(f"\n1. CHECKING DATASETS IN: {dataset_root.absolute()}")
    print("-" * 50)
    
    results = {
        "datasets_found": False,
        "files": {}
    }
    
    if not dataset_root.exists():
        print("❌ Dataset directory not found!")
        return results
    
    # Check hyperspectral data
    hyper_path = dataset_root / "Hypersepctral Anomaly Datasets"
    if hyper_path.exists():
        he5_files = list(hyper_path.rglob("*.he5"))
        results["files"]["hyperspectral"] = []
        
        print(f"\n📡 HYPERSPECTRAL DATA (.he5 files):")
        if he5_files:
            for f in he5_files:
                size_mb = f.stat().st_size / (1024*1024)
                print(f"   ✅ {f.name} ({size_mb:.1f} MB)")
                results["files"]["hyperspectral"].append({
                    "name": f.name,
                    "size_mb": round(size_mb, 1),
                    "path": str(f)
                })
            results["datasets_found"] = True
        else:
            print("   ❌ No .he5 files found")
    
    # Check thermal data
    thermal_path = dataset_root / "Thermal Anomaly Datasets"
    if thermal_path.exists():
        tif_files = list(thermal_path.glob("*.TIF"))
        results["files"]["thermal"] = []
        
        print(f"\n🌡️  THERMAL/LANDSAT DATA (.TIF files):")
        if tif_files:
            # Categorize files
            thermal_bands = [f for f in tif_files if 'ST_B10' in f.name]
            emissivity_files = [f for f in tif_files if 'ST_EMIS' in f.name]
            spectral_bands = [f for f in tif_files if 'SR_B' in f.name and 'QA' not in f.name]
            
            print(f"   🔥 Thermal bands: {len(thermal_bands)}")
            print(f"   📊 Emissivity files: {len(emissivity_files)}")
            print(f"   🛰️  Spectral bands: {len(spectral_bands)}")
            
            total_size_gb = sum(f.stat().st_size for f in tif_files) / (1024**3)
            print(f"   💾 Total size: {total_size_gb:.2f} GB")
            
            # Show some example files
            for f in tif_files[:5]:
                size_mb = f.stat().st_size / (1024*1024)
                print(f"   ✅ {f.name} ({size_mb:.1f} MB)")
                results["files"]["thermal"].append({
                    "name": f.name,
                    "size_mb": round(size_mb, 1),
                    "type": "thermal" if "ST_B10" in f.name else 
                           "emissivity" if "ST_EMIS" in f.name else 
                           "spectral" if "SR_B" in f.name else "other"
                })
            
            if len(tif_files) > 5:
                print(f"   ... and {len(tif_files) - 5} more files")
            
            results["datasets_found"] = True
        else:
            print("   ❌ No .TIF files found")
    
    return results

def check_python_packages():
    """Check what Python packages are available"""
    print(f"\n2. CHECKING PYTHON PACKAGES:")
    print("-" * 30)
    
    packages_to_check = [
        ('numpy', 'Essential for data processing'),
        ('matplotlib', 'For creating visualizations'),
        ('scikit-learn', 'For machine learning algorithms'),
        ('torch', 'For deep learning (PyTorch)'),
        ('rasterio', 'For reading satellite imagery'),
        ('h5py', 'For reading hyperspectral .he5 files'),
        ('pandas', 'For data analysis'),
        ('opencv-python', 'For image processing')
    ]
    
    available_packages = {}
    
    for package, description in packages_to_check:
        try:
            __import__(package.replace('-', '_'))
            print(f"   ✅ {package} - {description}")
            available_packages[package] = True
        except ImportError:
            print(f"   ❌ {package} - {description}")
            available_packages[package] = False
    
    return available_packages

def create_demo_analysis():
    """Create a simple demonstration of what the system can do"""
    print(f"\n3. CREATING DEMO ANALYSIS:")
    print("-" * 30)
    
    try:
        import numpy as np
        print("   ✅ Using NumPy for data processing")
        
        # Create synthetic data that represents what we'd do with real data
        print("\n   📊 Creating synthetic hyperspectral data...")
        height, width, bands = 50, 50, 20
        
        # Simulate different materials
        # Vegetation (high NIR reflectance)
        vegetation_spectrum = np.array([0.05, 0.04, 0.06, 0.08, 0.45, 0.50, 0.48] + [0.45] * 13)[:bands]
        
        # Urban/concrete (flat spectrum)
        urban_spectrum = np.array([0.15] * bands)
        
        # Metal/anomaly (high reflectance)
        anomaly_spectrum = np.array([0.6] * bands)
        
        # Create image with different regions
        synthetic_hyper = np.zeros((height, width, bands))
        
        # Fill with vegetation
        for i in range(bands):
            synthetic_hyper[:, :, i] = vegetation_spectrum[i] + np.random.normal(0, 0.02, (height, width))
        
        # Add urban areas
        synthetic_hyper[20:30, 20:30, :] = urban_spectrum + np.random.normal(0, 0.01, (10, 10, bands))
        
        # Add anomalies (simulating buildings/infrastructure)
        anomaly_locations = [(10, 10), (35, 35), (15, 40)]
        for y, x in anomaly_locations:
            synthetic_hyper[y-2:y+3, x-2:x+3, :] = anomaly_spectrum + np.random.normal(0, 0.05, (5, 5, bands))
        
        print(f"   📏 Created data cube: {synthetic_hyper.shape}")
        print(f"   🎯 Added {len(anomaly_locations)} synthetic anomalies")
        
        # Simple anomaly detection using spectral angle
        print("\n   🔍 Running anomaly detection...")
        
        # Calculate mean spectrum
        mean_spectrum = np.mean(synthetic_hyper.reshape(-1, bands), axis=0)
        
        # Calculate spectral angles for each pixel
        anomaly_scores = np.zeros((height, width))
        for i in range(height):
            for j in range(width):
                pixel_spectrum = synthetic_hyper[i, j, :]
                # Spectral angle calculation
                cos_angle = np.dot(pixel_spectrum, mean_spectrum) / (
                    np.linalg.norm(pixel_spectrum) * np.linalg.norm(mean_spectrum) + 1e-8
                )
                angle = np.arccos(np.clip(cos_angle, -1, 1))
                anomaly_scores[i, j] = angle
        
        # Threshold for anomalies
        threshold = np.mean(anomaly_scores) + 2 * np.std(anomaly_scores)
        detected_anomalies = anomaly_scores > threshold
        num_detected = np.sum(detected_anomalies)
        
        print(f"   🎯 Detected {num_detected} anomalous pixels")
        print(f"   📊 Anomaly threshold: {threshold:.4f}")
        print(f"   📈 Score range: {anomaly_scores.min():.4f} to {anomaly_scores.max():.4f}")
        
        # Create thermal simulation
        print("\n   🌡️  Creating synthetic thermal data...")
        
        # Base temperature (in Kelvin)
        base_temp = 290.0  # ~17°C
        thermal_data = np.full((height, width), base_temp, dtype=np.float64)
        
        # Vegetation is cooler
        thermal_data += np.random.normal(-3, 1, (height, width))
        
        # Urban areas are warmer
        thermal_data[20:30, 20:30] += 5.0
        
        # Anomalies are much warmer (representing buildings/infrastructure)
        for y, x in anomaly_locations:
            thermal_data[y-2:y+3, x-2:x+3] += 15.0
        
        # Thermal anomaly detection
        thermal_mean = np.mean(thermal_data)
        thermal_std = np.std(thermal_data)
        thermal_anomalies = np.abs(thermal_data - thermal_mean) > (2 * thermal_std)
        thermal_detected = np.sum(thermal_anomalies)
        
        print(f"   🌡️  Temperature range: {thermal_data.min():.1f}K to {thermal_data.max():.1f}K")
        print(f"   🌡️  Temperature range: {thermal_data.min()-273.15:.1f}°C to {thermal_data.max()-273.15:.1f}°C")
        print(f"   🔥 Detected {thermal_detected} thermal anomalies")
        
        # Save results
        results = {
            "hyperspectral_analysis": {
                "data_shape": synthetic_hyper.shape,
                "anomalies_detected": int(num_detected),
                "anomaly_locations": anomaly_locations,
                "detection_threshold": float(threshold)
            },
            "thermal_analysis": {
                "data_shape": thermal_data.shape,
                "temperature_range_k": [float(thermal_data.min()), float(thermal_data.max())],
                "temperature_range_c": [float(thermal_data.min()-273.15), float(thermal_data.max()-273.15)],
                "thermal_anomalies": int(thermal_detected)
            }
        }
        
        return results
        
    except ImportError:
        print("   ❌ NumPy not available - cannot run analysis")
        return None

def save_results(dataset_info, package_info, analysis_results):
    """Save results to files"""
    print(f"\n4. SAVING RESULTS:")
    print("-" * 20)
    
    # Create results directory
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    
    # Save comprehensive report
    report = {
        "system_status": {
            "datasets_available": dataset_info["datasets_found"],
            "python_packages": package_info,
            "analysis_completed": analysis_results is not None
        },
        "datasets": dataset_info,
        "analysis": analysis_results
    }
    
    # Save JSON report
    json_path = results_dir / "system_report.json"
    with open(json_path, 'w') as f:
        json.dump(report, f, indent=2)
    print(f"   💾 Saved JSON report: {json_path}")
    
    # Save text summary
    text_path = results_dir / "summary.txt"
    with open(text_path, 'w', encoding='utf-8') as f:
        f.write("ANOMALY DETECTION SYSTEM REPORT\n")
        f.write("=" * 40 + "\n\n")
        
        f.write("SYSTEM STATUS:\n")
        f.write(f"  Datasets available: {dataset_info['datasets_found']}\n")
        f.write(f"  Analysis completed: {analysis_results is not None}\n\n")
        
        if dataset_info["datasets_found"]:
            f.write("DATASETS FOUND:\n")
            for data_type, files in dataset_info["files"].items():
                f.write(f"  {data_type}: {len(files)} files\n")
        
        f.write("\nPACKAGE STATUS:\n")
        for pkg, available in package_info.items():
            status = "✅" if available else "❌"
            f.write(f"  {status} {pkg}\n")
        
        if analysis_results:
            f.write("\nANALYSIS RESULTS:\n")
            if "hyperspectral_analysis" in analysis_results:
                ha = analysis_results["hyperspectral_analysis"]
                f.write(f"  Hyperspectral anomalies detected: {ha['anomalies_detected']}\n")
            if "thermal_analysis" in analysis_results:
                ta = analysis_results["thermal_analysis"]
                f.write(f"  Thermal anomalies detected: {ta['thermal_anomalies']}\n")
    
    print(f"   📄 Saved text summary: {text_path}")
    
    return str(results_dir.absolute())

def main():
    """Main execution function"""
    try:
        # Check datasets
        dataset_info = check_datasets()
        
        # Check packages
        package_info = check_python_packages()
        
        # Run analysis
        analysis_results = create_demo_analysis()
        
        # Save results
        results_path = save_results(dataset_info, package_info, analysis_results)
        
        # Final summary
        print(f"\n" + "=" * 60)
        print("EXECUTION SUMMARY")
        print("=" * 60)
        
        print(f"✅ Dataset examination: {'COMPLETE' if dataset_info['datasets_found'] else 'NO DATASETS FOUND'}")
        print(f"✅ Package check: COMPLETE")
        print(f"✅ Demo analysis: {'COMPLETE' if analysis_results else 'FAILED - MISSING NUMPY'}")
        print(f"✅ Results saved to: {results_path}")
        
        print(f"\nNEXT STEPS:")
        print("1. Check the 'results' folder for detailed reports")
        
        if not package_info.get('numpy', False):
            print("2. Install NumPy: pip install numpy")
        
        if not package_info.get('matplotlib', False):
            print("3. Install matplotlib for visualizations: pip install matplotlib")
            
        if dataset_info["datasets_found"]:
            if not package_info.get('rasterio', False):
                print("4. To read your .TIF files: pip install rasterio (when network is stable)")
            if not package_info.get('h5py', False):
                print("5. To read your .he5 files: pip install h5py (when network is stable)")
        
        print("6. Once packages are installed, run the full system!")
        
        return True
        
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        return False

if __name__ == "__main__":
    print("Starting basic anomaly detection system...")
    success = main()
    
    if success:
        print(f"\n🎉 System check completed successfully!")
    else:
        print(f"\n💥 System check failed!")