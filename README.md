# Adaptive CNN for Influenza Antigen Prediction

Deep learning model for predicting influenza virus antigenic properties using protein sequence embeddings.

## Overview

This repository contains an Adaptive Convolutional Neural Network (CNN) that automatically adjusts its architecture to input data dimensions. The model performs binary classification of influenza antigen properties based on hemagglutinin (HA) protein sequences.

## Features

- **Adaptive Architecture**: Automatically adjusts kernel sizes and layer dimensions based on input shape
- **Deterministic Training**: Full reproducibility with fixed random seeds
- **Early Stopping**: Prevents overfitting with configurable thresholds
- **Flexible Configuration**: JSON-based configuration system for experiments
- **Comprehensive Metrics**: Accuracy, Sensitivity, Specificity, Precision, MCC

## Requirements

- Python 3.8+
- PyTorch 2.0+ (with CUDA support for GPU training)
- NumPy
- scikit-learn

See `requirements.txt` for full dependencies.

## Installation

1. Clone the repository:
```bash
git clone https://github.com/xcom1994/flu_cnn.git
cd flu_cnn
```

2. Install PyTorch (choose based on your CUDA version):
```bash
# For CUDA 11.8
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# For CPU only
pip install torch torchvision
```

3. Install other dependencies:
```bash
pip install -r requirements.txt
```

## Data Setup

**IMPORTANT**: The training data is not included in this repository due to size constraints.

### Download Data

1. Download the data archive from: https://drive.google.com/drive/folders/1Ms_1FPvneV2APBA7lg9UkY6Zl5YD6HgR?usp=sharing
2. Extract the archive
3. Create `data/` directory in project root:
   ```bash
   cd flu_cnn
   mkdir -p data
   ```
4. Place all `.npz` files directly in the `data/` directory:
   ```
   flu_cnn/
   ├── data/
   │   ├── AH40N00_2000_2022_..._v1_80_.npz    # training data
   │   ├── AH40N00_2000_2022_..._v1_20_.npz    # validation data
   │   ├── AH40N00_2023_2023_....npz           # test data
   │   ├── AH40N00_2024_2024_....npz           # test data
   │   ├── AH20N00_2000_2022_..._v1_80_.npz    # training data
   │   └── ...
   ```

**Note**: The exact filenames are specified in configuration files (`configs/*.json`). After downloading, the paths in configs should work automatically.

### Data Format

Each `.npz` file contains:
- `imgs`: 4D array (samples, height, width, channels) - encoded protein sequences
- `values`: 1D array - target RAV (Reactivity Antigenic Value) measurements
- `metadata`: Dictionary with dataset information (years, encoding parameters, etc.)

## Quick Start

Run training with a configuration file:

```bash
cd src
python train.py --config AH40N00
```

Results will be saved to `results/` directory as JSON files.

## Configuration

Experiments are configured via JSON files in `configs/` directory. Example structure:

```json
{
  "_comment": "NOTE: Download data separately (see README.md) and update paths below",
  "seed": [42],
  "rav": 2.0,
  "model_type": "AH",
  "max_train_val_gap": [0.05],
  "data": [{
    "trainPath": "data/AH40N00_2000_2022_0.6_0_WILM950101_ZIMJ680103_TSAJ990101_CHOC760102_KLEP840101_v1_80_.npz",
    "valPath": "data/AH40N00_2000_2022_0.6_0_WILM950101_ZIMJ680103_TSAJ990101_CHOC760102_KLEP840101_v1_20_.npz",
    "testPaths": [
      "data/AH40N00_2023_2023_0.6_0_WILM950101_ZIMJ680103_TSAJ990101_CHOC760102_KLEP840101.npz",
      "data/AH40N00_2024_2024_0.6_0_WILM950101_ZIMJ680103_TSAJ990101_CHOC760102_KLEP840101.npz"
    ]
  }],
  "layers": [
    {
      "filters": [320],
      "kernel_size": [(1, 2)],
      "dropout": [0.15],
      "maxpooling": [false],
      "maxpool_kernel": (2, 1)
    },
    {
      "neurons": [512],
      "dropout": [0.35]
    }
  ]
}
```

### Configuration Parameters

- `seed`: Random seed(s) for reproducibility (can be array for multiple runs)
- `rav`: RAV threshold for binary classification
- `model_type`: Model type (AH for binary classification)
- `max_train_val_gap`: Maximum train/val loss gap before stopping (anti-overfitting)
- `data`: Dataset paths
  - `trainPath`: Path to training data
  - `valPath`: Path to validation data
  - `testPaths`: Array of paths to test datasets
- `layers`: Model architecture
  - Convolutional layers: `filters`, `kernel_size`, `dropout`, `maxpooling`
  - Dense layers: `neurons`, `dropout`

## Model Architecture

The Adaptive CNN consists of:

1. **Convolutional Layers**: Extract spatial features from sequence embeddings
2. **MaxPooling Layers** (optional): Reduce dimensionality
3. **Dropout Layers**: Prevent overfitting
4. **Dense Layers**: Final classification
5. **Output Layer**: Sigmoid activation for binary classification

Architecture adapts kernel sizes automatically if input dimensions are smaller than specified.

## Training Process

1. **Data Loading**: Load train/val/test splits from .npz files
2. **Model Initialization**: Create model with specified architecture
3. **Training**: Adam optimizer with early stopping
   - Overfitting prevention: Stop if train/val gap exceeds threshold
   - Convergence detection: Stop if no improvement for N epochs
4. **Evaluation**: Calculate metrics on all splits
5. **Results**: Save to JSON file in `results/` directory

## Reproducibility

All experiments are fully reproducible with fixed random seeds:
- PyTorch: `torch.manual_seed(seed)`
- CUDA: `torch.cuda.manual_seed_all(seed)`
- NumPy: `np.random.seed(seed)`
- Python: `random.seed(seed)`
- CuDNN: `deterministic=True, benchmark=False`

**NOTE**: The same configuration will produce identical results across different runs.

## Results

Training results are saved as JSON files in `results/` directory with:
- Training/validation/test metrics
- Model configuration
- Experiment metadata
- Random seed used
- Execution time

Example result structure:
```json
{
  "experiment_id": "AH_20260206170000",
  "experiment_number": 1,
  "description": "...",
  "train_metrics": {
    "accuracy": 0.85,
    "sensitivity": 0.82,
    "specificity": 0.88,
    "mcc": 0.70
  },
  "test_metrics": [...]
}
```

## Project Structure

```
flu_cnn/
├── src/
│   ├── __init__.py
│   └── train.py           # Main training script
├── configs/
│   ├── AH20N00.json       # Configuration for AH20 model
│   └── AH40N00.json       # Configuration for AH40 model
├── data/                  # Data directory (not in repo, download separately)
├── results/               # Training results (created automatically)
├── logs/                  # Training logs (created automatically)
├── requirements.txt       # Python dependencies
├── README.md             # This file
├── LICENSE               # MIT License
└── .gitignore            # Git ignore rules
```

## Citation

If you use this code in your research, please cite:

```
[Your publication citation will be added here after acceptance]
```

## License

MIT License - see LICENSE file for details.

## Contact

For questions or issues, please open an issue on GitHub or contact [your email].

## Acknowledgments

- AAindex database for amino acid properties
- PyTorch team for the deep learning framework
- [Add other acknowledgments as needed]
