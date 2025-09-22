# AI/ML-Based Spectral-Spatial Anomaly Detection

## Project Overview

This project implements AI/ML-based spectral-spatial anomaly detection in hyperspectral and thermal (IR) remote sensing datasets. The system focuses on detecting manmade anomalies using advanced deep learning and generative AI techniques.

## Objectives

1. **Manmade Anomaly Detection** - Using satellite hyperspectral images (400-2500 nm) through Deep Learning and Generative AI
2. **Material Characterization** - Identifying materials in detected anomalies through spectral data analytics
3. **Thermal Anomaly Detection** - Detecting heat signatures from human activities
4. **Thermal Material Identification** - Using thermal emissivity for material characterization
5. **Multimodal Data Fusion** - Combining hyperspectral and thermal data for enhanced detection

## Current Implementation Status

- ✅ **Objective 1**: In Progress - Manmade Anomaly Detection System
- ⏳ **Objective 2-5**: Planned

## Project Structure

```
anomaly/
├── src/                           # Source code
│   ├── objective1/               # Objective 1: Hyperspectral anomaly detection
│   │   ├── data/                 # Data processing and loading
│   │   ├── models/               # CNN and GAN architectures
│   │   ├── training/             # Training loops and optimization
│   │   └── evaluation/           # Metrics and visualization
│   ├── utils/                    # Shared utilities
│   └── config/                   # Configuration files
├── data/                         # Dataset storage
├── experiments/                  # Experiment tracking
├── notebooks/                    # Jupyter notebooks for exploration
└── tests/                        # Unit tests
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

Implementation details will be added as development progresses.

## Technology Stack

- **Deep Learning**: PyTorch, TensorFlow/Keras
- **Computer Vision**: OpenCV, scikit-image
- **Remote Sensing**: Rasterio, GDAL, Spectral
- **Scientific Computing**: NumPy, SciPy, Pandas
- **Visualization**: Matplotlib, Plotly
