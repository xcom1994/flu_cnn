#!/usr/bin/env python3
"""
Adaptive CNN for Influenza Antigen Prediction
PyTorch implementation with automatic architecture adaptation

DETERMINISTIC MODE:
- All seeds (torch, cuda, numpy, random) are fixed for reproducibility
- torch.backends.cudnn.deterministic = True
- torch.backends.cudnn.benchmark = False
- DataLoader uses fixed generator for shuffle
This guarantees identical results with the same seed, but may slow down training.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os
import sys
import logging
import time
import math
import json
import argparse
from datetime import datetime
from enum import Enum
from itertools import product


# Setup logging
log_dir = os.path.join(os.path.dirname(__file__), '..', 'logs')
os.makedirs(log_dir, exist_ok=True)
log_filename = f"training_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
log_path = os.path.join(log_dir, log_filename)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(log_path)
    ]
)


# Global counter for train_model calls
train_model_call_count = 0


class EXP_TYPE(Enum):
    """Experiment type enumeration"""
    TRAIN = 'TRAIN'
    TEST = 'TEST'
    VALIDATION = 'VALIDATION'


def get_current_datetime():
    """Get current date and time in YYYYMMDDHHMMSS format"""
    return datetime.now().strftime("%Y%m%d%H%M%S")


def calculate_metrics(y_true, y_pred):
    """Calculate classification metrics"""
    TP = np.sum((y_true == 1) & (y_pred == 1))
    TN = np.sum((y_true == 0) & (y_pred == 0))
    FP = np.sum((y_true == 0) & (y_pred == 1))
    FN = np.sum((y_true == 1) & (y_pred == 0))
    
    sensitivity = TP / (TP + FN) if (TP + FN) > 0 else 0
    specificity = TN / (TN + FP) if (TN + FP) > 0 else 0
    accuracy = (TP + TN) / (TP + TN + FP + FN)
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0
    mcc_num = (TP * TN) - (FP * FN)
    mcc_den = np.sqrt((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN)) if (TP + FP) * (TP + FN) * (TN + FP) * (TN + FN) > 0 else 1
    mcc = mcc_num / mcc_den
    
    return {
        'loss': 0,
        'accuracy': accuracy,
        'sensitivity': sensitivity,
        'specificity': specificity,
        'precision': precision,
        'mcc': mcc,
        'TP': int(TP),
        'TN': int(TN),
        'FP': int(FP),
        'FN': int(FN)
    }


def print_metrics(metrics, prefix=""):
    """Print metrics to console"""
    print(f"\n{prefix} Metrics:")
    print(f"  Accuracy:    {metrics['accuracy']:.4f}")
    print(f"  Sensitivity: {metrics['sensitivity']:.4f}")
    print(f"  Specificity: {metrics['specificity']:.4f}")
    print(f"  Precision:   {metrics['precision']:.4f}")
    print(f"  MCC:         {metrics['mcc']:.4f}")
    print(f"  TP={metrics['TP']}, TN={metrics['TN']}, FP={metrics['FP']}, FN={metrics['FN']}")


class AdaptiveCNN(nn.Module):
    """
    CNN with automatic adaptation to input data size
    Supports binary classification
    """
    
    def __init__(self, input_shape, layers_config, model_type='binary'):
        super(AdaptiveCNN, self).__init__()
        self.input_shape = input_shape
        self.layers_config = layers_config
        self.model_type = model_type

        # 1. Dynamically create convolutional layers
        pre_dense_layers = []
        current_filters = input_shape[2]  # Start with number of input channels
        
        # Process all convolutional layers
        conv_layers = []
        dense_layers = []
        
        current_height, current_width = input_shape[0], input_shape[1]
        
        for i, layer_config in enumerate(layers_config):
            if 'filters' in layer_config:  # Convolutional layer
                filters = layer_config['filters']
                kernel_size = layer_config['kernel_size']
                dropout = layer_config['dropout']
                
                # Adapt kernel size for first layer
                if i == 0:
                    kernel_size = self._adapt_kernel_size(kernel_size, input_shape)
                
                pre_dense_layers.append(nn.Conv2d(current_filters, filters, kernel_size, padding='same'))
                pre_dense_layers.append(nn.ReLU())
                pre_dense_layers.append(nn.Dropout(dropout))
                
                if layer_config.get('maxpooling'):
                    pool_kernel = self._adapt_pool_kernel(
                        layer_config.get('maxpool_kernel', (2, 2)),
                        current_height,
                        current_width
                    )
                    pool_stride = layer_config.get('maxpool_stride')
                    if pool_stride is None:
                        pool_stride = pool_kernel
                    pool_stride = self._ensure_tuple2(pool_stride)
                    pool_stride = self._adapt_pool_stride(pool_stride, pool_kernel, current_height, current_width)
                    pre_dense_layers.append(nn.MaxPool2d(pool_kernel, stride=pool_stride))
                    current_height, current_width = self._compute_pool_output_size(
                        current_height, current_width, pool_kernel, pool_stride
                    )
                
                current_filters = filters
                    
            elif 'neurons' in layer_config:  # Dense layer
                dense_layers.append(layer_config)
        
        # 2. Flatten after all convolutional layers
        pre_dense_layers.append(nn.Flatten())

        # 3. Compute flatten size (input to dense layer)
        self.flatten_size = self._compute_flatten_size(pre_dense_layers, input_shape)

        # 4. Add dense layers
        layers = pre_dense_layers.copy()
        current_size = self.flatten_size
        
        for i, dense_config in enumerate(dense_layers):
            neurons = dense_config['neurons']
            dropout = dense_config['dropout']
            
            layers.append(nn.Linear(current_size, neurons))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            current_size = neurons
        
        # 5. Add output layer (binary classification only)
        layers.append(nn.Linear(current_size, 1))
        layers.append(nn.Sigmoid())
        
        self.features = nn.Sequential(*layers)
        
        # Initialize weights
        self._initialize_weights()
        
    def _initialize_weights(self):
        """Proper weight initialization"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def _adapt_kernel_size(self, kernel_orig, input_shape):
        """Adapt kernel size to input dimensions"""
        kernel_h = min(kernel_orig[0], input_shape[0])
        kernel_w = min(kernel_orig[1], input_shape[1])
        return (kernel_h, kernel_w)

    def _compute_flatten_size(self, pre_dense_layers, input_shape):
        """Compute output size after flatten"""
        with torch.no_grad():
            dummy = torch.zeros(1, *input_shape).permute(0, 3, 1, 2)  # (B, C, H, W)
            tmp_seq = nn.Sequential(*pre_dense_layers)
            flatten_size = tmp_seq(dummy).view(1, -1).shape[1]
        return flatten_size
    
    def _ensure_tuple2(self, value):
        if isinstance(value, tuple):
            return value
        return (value, value)
    
    def _adapt_pool_kernel(self, kernel, current_height, current_width):
        kernel = self._ensure_tuple2(kernel)
        kernel_h = min(kernel[0], current_height)
        kernel_w = min(kernel[1], current_width)
        return (max(kernel_h, 1), max(kernel_w, 1))
    
    def _adapt_pool_stride(self, stride, kernel, current_height, current_width):
        stride = self._ensure_tuple2(stride)
        stride_h = min(stride[0], max(kernel[0], 1), current_height)
        stride_w = min(stride[1], max(kernel[1], 1), current_width)
        return (max(stride_h, 1), max(stride_w, 1))
    
    def _compute_pool_output_size(self, height, width, kernel, stride):
        out_h = max(math.floor((height - kernel[0]) / stride[0]) + 1, 1)
        out_w = max(math.floor((width - kernel[1]) / stride[1]) + 1, 1)
        return out_h, out_w
    
    def forward(self, x):
        return self.features(x)


def load_data(file_path):
    """Load data from .npz file"""
    logging.info(f"📁 Loading file: {file_path}")
    
    loaded_data = np.load(file_path, allow_pickle=True)
    
    images = loaded_data['imgs'].astype(np.float32)
    values = loaded_data['values']
    metadata = loaded_data['metadata'].item()
    
    logging.info(f"📊 Images shape: {images.shape}")
    logging.info(f"📊 Values shape: {values.shape}")
    
    return images, values, metadata, None, None, None


def prepare_data(images, values, model_type, rav=2.0):
    """Prepare data for training"""
    
    # Binary classification only
    if model_type.startswith('A'):
        labels = (values >= rav).astype(np.float32)
        logging.info(f"📊 Binary classification, threshold: {rav}")
        unique_classes, class_counts = np.unique(labels, return_counts=True)
        total_samples = len(labels)
        logging.info(f"   Total samples: {total_samples}")
        for class_label, count in zip(unique_classes, class_counts):
            percentage = (count / total_samples) * 100
            logging.info(f"   Class {class_label}: {count} samples ({percentage:.2f}%)")
    else:
        raise ValueError('Only binary classification (model_type starting with A) is supported!')
    
    return images, labels


def train_model(model, train_loader, val_loader, device, epochs=50, max_train_val_gap=0.05):
    """Train the model
    
    Args:
        max_train_val_gap: Maximum gap between train and val loss (overfitting protection)
    
    Returns: (trained_model, train_metrics, val_metrics, epochs_completed)
    """
    
    global train_model_call_count
    train_model_call_count += 1
    
    # Clear GPU memory before first call and every 10th
    if train_model_call_count == 1 or train_model_call_count % 10 == 0:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.0001)
    
    # For early stopping
    best_val_loss = float('inf')
    patience = 3
    patience_counter = 0
    min_delta = 0.001
    
    logging.info(f"🚀 Starting training on {device} (call #{train_model_call_count})")
    logging.info(f"📊 Epochs: {epochs}, Batch size: {train_loader.batch_size}")
    logging.info(f"🛡️ Overfitting protection: max_train_val_gap={max_train_val_gap}")
    
    epochs_completed = 0
    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            
            optimizer.zero_grad()
            output = model(data)
            
            loss = criterion(output.squeeze(-1), target)
            predicted = (output.squeeze(-1) > 0.5).float()
            
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            train_correct += (predicted == target).sum().item()
            train_total += target.size(0)
        
        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                
                loss = criterion(output.squeeze(-1), target)
                predicted = (output.squeeze(-1) > 0.5).float()
                
                val_loss += loss.item()
                val_correct += (predicted == target).sum().item()
                val_total += target.size(0)
        
        # Metrics
        train_accuracy = 100. * train_correct / train_total
        val_accuracy = 100. * val_correct / val_total
        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        
        # Compute train/val gap for logging and checking
        train_val_gap = avg_train_loss - avg_val_loss
        
        logging.info(f"Epoch {epoch+1}/{epochs}")
        logging.info(f"  Train: Loss={avg_train_loss:.4f}, Acc={train_accuracy:.2f}%")
        logging.info(f"  Val:   Loss={avg_val_loss:.4f}, Acc={val_accuracy:.2f}%")
        logging.info(f"  Train/Val gap: {train_val_gap:.4f} (threshold: {max_train_val_gap})")
        
        # Check overfitting (main criterion) - only after 5 epochs
        if epoch >= 5:
            if train_val_gap > max_train_val_gap:
                logging.info(f"🛑 Early stopping: OVERFITTING! Train/Val gap = {train_val_gap:.4f} > {max_train_val_gap}")
                epochs_completed = epoch + 1
                break
        
        # Early stopping by validation error (additional criterion)
        if avg_val_loss < (best_val_loss - min_delta):
            best_val_loss = avg_val_loss
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logging.info(f"🛑 Early stopping at epoch {epoch+1} (patience={patience}, min_delta={min_delta})")
                epochs_completed = epoch + 1
                break

        epochs_completed = epoch + 1
    
    # Compute final training metrics
    model.eval()
    train_predictions = []
    train_targets = []
    
    with torch.no_grad():
        for data, target in train_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            predicted = (output.squeeze(-1) > 0.5).float()
            train_predictions.extend(predicted.cpu().numpy())
            train_targets.extend(target.cpu().numpy())
    
    train_predictions = np.array(train_predictions)
    train_targets = np.array(train_targets)
    train_metrics = calculate_metrics(train_targets, train_predictions)
    train_metrics['loss'] = avg_train_loss
    
    # Compute final validation metrics
    val_predictions = []
    val_targets = []
    
    with torch.no_grad():
        for data, target in val_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            predicted = (output.squeeze(-1) > 0.5).float()
            val_predictions.extend(predicted.cpu().numpy())
            val_targets.extend(target.cpu().numpy())
    
    val_predictions = np.array(val_predictions)
    val_targets = np.array(val_targets)
    val_metrics = calculate_metrics(val_targets, val_predictions)
    val_metrics['loss'] = avg_val_loss
    
    logging.info(f"📊 Final training metrics:")
    logging.info(f"  Loss: {train_metrics['loss']:.4f}")
    logging.info(f"  Accuracy: {train_metrics['accuracy']:.4f}")
    logging.info(f"  Sensitivity: {train_metrics['sensitivity']:.4f}")
    logging.info(f"  Specificity: {train_metrics['specificity']:.4f}")
    logging.info(f"  MCC: {train_metrics['mcc']:.4f}")
    
    logging.info(f"📊 Final validation metrics:")
    logging.info(f"  Loss: {val_metrics['loss']:.4f}")
    logging.info(f"  Accuracy: {val_metrics['accuracy']:.4f}")
    logging.info(f"  Sensitivity: {val_metrics['sensitivity']:.4f}")
    logging.info(f"  Specificity: {val_metrics['specificity']:.4f}")
    logging.info(f"  MCC: {val_metrics['mcc']:.4f}")
    
    return model, train_metrics, val_metrics, epochs_completed


def generate_parameter_combinations(params_config):
    """Generate all parameter combinations from JSON configuration"""
    combinations = []
    
    layers_config = params_config['layers']
    
    def generate_layer_combinations(layer_config, layer_index):
        """Generate combinations for one layer"""
        layer_combinations = []
        
        if 'filters' in layer_config:  # Convolutional layers
            filters_list = layer_config['filters'] if isinstance(layer_config['filters'], list) else [layer_config['filters']]
            kernel_sizes_list = layer_config['kernel_size'] if isinstance(layer_config['kernel_size'], list) else [layer_config['kernel_size']]
            dropout_list = layer_config['dropout'] if isinstance(layer_config['dropout'], list) else [layer_config['dropout']]
            maxpool_config = layer_config.get('maxpooling', False)
            maxpooling_list = maxpool_config if isinstance(maxpool_config, list) else [maxpool_config]
            maxpool_kernel = layer_config.get('maxpool_kernel')
            maxpool_stride = layer_config.get('maxpool_stride')
            
            for filters in filters_list:
                for kernel_size in kernel_sizes_list:
                    for dropout in dropout_list:
                        for maxpooling in maxpooling_list:
                            layer_def = {
                                'filters': filters,
                                'kernel_size': kernel_size,
                                'dropout': dropout
                            }
                            if 'maxpooling' in layer_config:
                                layer_def['maxpooling'] = maxpooling
                                if maxpooling:
                                    if maxpool_kernel is not None:
                                        layer_def['maxpool_kernel'] = maxpool_kernel
                                    if maxpool_stride is not None:
                                        layer_def['maxpool_stride'] = maxpool_stride
                            layer_combinations.append(layer_def)
        elif 'neurons' in layer_config:  # Dense layer
            neurons_list = layer_config['neurons'] if isinstance(layer_config['neurons'], list) else [layer_config['neurons']]
            dropout_list = layer_config['dropout'] if isinstance(layer_config['dropout'], list) else [layer_config['dropout']]
            
            for neurons in neurons_list:
                for dropout in dropout_list:
                    layer_combinations.append({
                        'neurons': neurons,
                        'dropout': dropout
                    })
        
        return layer_combinations
    
    layer_combinations_per_layer = [
        generate_layer_combinations(layer_config, idx)
        for idx, layer_config in enumerate(layers_config)
    ]
    
    max_train_val_gaps = params_config.get('max_train_val_gap', [0.05])
    if not isinstance(max_train_val_gaps, list):
        max_train_val_gaps = [max_train_val_gaps]
    
    for layer_combo in product(*layer_combinations_per_layer):
        for seed in params_config['seed']:
            for data_set in params_config['data']:
                for max_gap in max_train_val_gaps:
                    layer_descriptions = []
                    for idx, layer in enumerate(layer_combo):
                        if 'filters' in layer:
                            layer_desc = f"L{idx + 1}(f{layer['filters']},k{layer['kernel_size']},d{layer['dropout']})"
                            if layer.get('maxpooling'):
                                layer_desc += ",mp"
                        else:
                            layer_desc = f"L{idx + 1}(n{layer['neurons']},d{layer['dropout']})"
                        layer_descriptions.append(layer_desc)
                    description = "_".join(layer_descriptions + [f"s{seed}", f"gap{max_gap}", data_set['trainPath'].split('/')[-1].split('.')[0]])
                    
                    combination = {
                        'layers': list(layer_combo),
                        'seed': seed,
                        'data_set': data_set,
                        'max_train_val_gap': max_gap,
                        'description': description
                    }
                    combinations.append(combination)
    
    return combinations


def load_config(config_name):
    """Load configuration from JSON file
    
    Args:
        config_name: Config name (e.g., 'AH40N00' or 'AH40N00.json')
    
    Returns:
        dict: Parameter configuration
    """
    if not config_name.endswith('.json'):
        config_name = f"{config_name}.json"
    
    config_path = os.path.join(os.path.dirname(__file__), '..', 'configs', config_name)
    
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    logging.info(f"📂 Loading configuration: {config_path}")
    
    with open(config_path, 'r', encoding='utf-8') as f:
        config = json.load(f)
    
    # Convert relative paths to absolute (relative to config file location)
    config_dir = os.path.dirname(os.path.abspath(config_path))
    project_root = os.path.dirname(config_dir)
    
    for dataset in config.get('data', []):
        if 'trainPath' in dataset and not os.path.isabs(dataset['trainPath']):
            dataset['trainPath'] = os.path.normpath(os.path.join(project_root, dataset['trainPath']))
        if 'valPath' in dataset and not os.path.isabs(dataset['valPath']):
            dataset['valPath'] = os.path.normpath(os.path.join(project_root, dataset['valPath']))
        if 'testPaths' in dataset:
            dataset['testPaths'] = [
                os.path.normpath(os.path.join(project_root, p)) if not os.path.isabs(p) else p
                for p in dataset['testPaths']
            ]
    
    # Convert kernel_size and maxpool_kernel back to tuple (JSON stores only lists)
    for layer in config.get('layers', []):
        if 'kernel_size' in layer:
            layer['kernel_size'] = [tuple(k) if isinstance(k, list) else k for k in layer['kernel_size']]
        if 'maxpool_kernel' in layer and isinstance(layer['maxpool_kernel'], list):
            layer['maxpool_kernel'] = tuple(layer['maxpool_kernel'])
    
    logging.info(f"✅ Configuration loaded: {config.get('model_type', 'Unknown')}")
    return config


def save_results_to_file(results, output_dir='results'):
    """Save experiment results to JSON file"""
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = os.path.join(output_dir, f"results_{timestamp}.json")
    
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    logging.info(f"💾 Results saved to: {output_file}")
    return output_file


def main():
    """Main training function"""
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='PyTorch CNN Training for Influenza Antigen Prediction')
    parser.add_argument('--config', type=str, required=True,
                       help='Configuration file name (required)')
    args = parser.parse_args()
    
    # Check GPU
    if not torch.cuda.is_available():
        logging.error("❌ CUDA not available!")
        return
    
    device = torch.device('cuda:0')
    logging.info(f"🎮 Using GPU: {torch.cuda.get_device_name(0)}")
    
    # Global settings for determinism (set ONCE)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    logging.info(f"⚠️ WARNING: Deterministic mode activated for reproducibility")
    logging.info(f"   This may slow down training but guarantees identical results with same seed")
    
    # Load configuration from JSON file
    try:
        params_config = load_config(args.config)
    except FileNotFoundError as e:
        logging.error(f"❌ {e}")
        return
    except json.JSONDecodeError as e:
        logging.error(f"❌ JSON parsing error: {e}")
        return
    
    # Generate all parameter combinations from JSON configuration
    combinations = generate_parameter_combinations(params_config)
    total_combinations = len(combinations)
    logging.info(f"🔬 Total combinations to test: {total_combinations}")
    logging.info(f"📋 Layer configuration: {params_config['layers']}")
    
    # Results of all experiments
    all_results = []
    start_time = time.time()
    
    # Group combinations by data_set
    data_set_groups = {}
    for combination in combinations:
        data_set_key = combination['data_set']['trainPath']
        if data_set_key not in data_set_groups:
            data_set_groups[data_set_key] = []
        data_set_groups[data_set_key].append(combination)
    
    logging.info(f"📁 Found {len(data_set_groups)} unique datasets")
    
    # Process each dataset separately
    experiment_counter = 0
    for data_path, data_combinations in data_set_groups.items():
        logging.info(f"\n{'='*80}")
        logging.info(f"📂 Processing dataset: {data_path}")
        logging.info(f"🔬 Number of experiments for this dataset: {len(data_combinations)}")
        logging.info(f"{'='*80}")
        
        # Load data for current dataset
        try:
            logging.info(f"📂 Loading training data: {data_path}")
            images, values, metadata, _, _, _ = load_data(data_path)
            images, labels = prepare_data(images, values, params_config['model_type'], params_config['rav'])
            
            # Load validation data if valPath is specified
            val_images = None
            val_values = None
            val_metadata = None
            val_labels = None
            val_data_path = None
            if 'valPath' in data_combinations[0]['data_set'] and data_combinations[0]['data_set']['valPath']:
                val_path = data_combinations[0]['data_set']['valPath']
                logging.info(f"📂 Loading validation data: {val_path}")
                try:
                    val_images, val_values, val_metadata, _, _, _ = load_data(val_path)
                    val_images, val_labels = prepare_data(val_images, val_values, params_config['model_type'], params_config['rav'])
                    val_data_path = val_path
                    logging.info(f"✅ Validation data loaded: {val_images.shape[0]} samples")
                except FileNotFoundError as e:
                    logging.error(f"❌ Validation file not found: {val_path}")
                    logging.error(f"🔍 Error: {e}")
                    logging.info(f"⚠️ Will use automatic split")
                    val_images = None
                    val_values = None
                    val_metadata = None
                    val_labels = None
                    val_data_path = None
                except Exception as e:
                    logging.error(f"❌ Error loading validation data: {val_path}")
                    logging.error(f"🔍 Error: {e}")
                    logging.info(f"⚠️ Will use automatic split")
                    val_images = None
                    val_values = None
                    val_metadata = None
                    val_labels = None
                    val_data_path = None
            else:
                logging.info(f"⚠️ valPath not specified, will use automatic split")
        except FileNotFoundError as e:
            logging.error(f"❌ File not found: {data_path}")
            logging.error(f"🔍 Error: {e}")
            logging.info(f"⏭️ Skipping to next dataset")
            continue
        except Exception as e:
            logging.error(f"❌ Error loading data: {data_path}")
            logging.error(f"🔍 Error: {e}")
            logging.info(f"⏭️ Skipping to next dataset")
            continue
        
        # Auto-determine input_shape
        input_shape = images[0].shape
        logging.info(f"🔍 Input shape: {input_shape}")
        
        # Prepare data for PyTorch
        from torch.utils.data import DataLoader, TensorDataset
        
        # Check if we have validation data
        if val_images is not None and val_labels is not None:
            # Use separate validation data from file
            X_train = torch.from_numpy(images).permute(0, 3, 1, 2)
            X_val = torch.from_numpy(val_images).permute(0, 3, 1, 2)
            y_train = torch.from_numpy(labels)
            y_val = torch.from_numpy(val_labels)
            
            logging.info(f"✅ Using separate validation data from file")
            logging.info(f"📊 Training data size: {X_train.shape[0]}")
            logging.info(f"📊 Validation data size: {X_val.shape[0]}")
        else:
            # Fallback: use automatic split if validation data not found
            logging.info(f"⚠️ Validation data not found, using automatic split")
            
            from sklearn.model_selection import train_test_split
            X_train_split, X_val_split, y_train_split, y_val_split = train_test_split(
                images, labels, test_size=0.2, random_state=42, stratify=labels
            )
            
            X_train = torch.from_numpy(X_train_split).permute(0, 3, 1, 2)
            X_val = torch.from_numpy(X_val_split).permute(0, 3, 1, 2)
            y_train = torch.from_numpy(y_train_split)
            y_val = torch.from_numpy(y_val_split)
            val_data_path = data_path
        
        # Prepare datasets (once for all experiments)
        train_dataset = TensorDataset(X_train, y_train)
        val_dataset = TensorDataset(X_val, y_val)
        
        # Cache for test data of current dataset
        test_cache = {}
        
        # Run all experiments for current dataset
        for combination in data_combinations:
            experiment_counter += 1
            logging.info(f"\n{'='*60}")
            logging.info(f"🧪 Experiment {experiment_counter}/{total_combinations}: {combination['description']}")
            logging.info(f"{'='*60}")
            try:
                # Set seed for current experiment (full determinism)
                seed = combination['seed']
                torch.manual_seed(seed)
                torch.cuda.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
                np.random.seed(seed)
                import random
                random.seed(seed)
                
                logging.info(f"🎲 Seed set (deterministic mode): {seed}")
                
                # Create DataLoader for current experiment
                train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
                val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
                
                logging.info(f"🔍 Using data: {data_path}")
                logging.info(f"🔍 Input shape: {input_shape}")
                
                # Create model with current parameters
                model = AdaptiveCNN(
                    input_shape=input_shape,
                    layers_config=combination['layers'],
                    model_type='binary'
                ).to(device)
                
                logging.info(f"🏗️ Model created: {combination['description']}")
                logging.info(f"📊 Model parameters: {sum(p.numel() for p in model.parameters())}")
                
                # Train model
                trained_model, train_metrics, val_metrics, epochs_completed = train_model(
                    model, train_loader, val_loader, device, 
                    epochs=50, 
                    max_train_val_gap=combination['max_train_val_gap']
                )
                
                # Create unique experiment ID
                model_code = params_config['model_type']
                experiment_id = f"{model_code}_{get_current_datetime()}"
                
                # Prepare experiment result
                experiment_result = {
                    'experiment_id': experiment_id,
                    'experiment_number': experiment_counter,
                    'description': combination['description'],
                    'config': {
                        'model_type': params_config['model_type'],
                        'rav': params_config['rav'],
                        'seed': combination['seed'],
                        'max_train_val_gap': combination['max_train_val_gap'],
                        'layers': combination['layers'],
                        'data_path': data_path,
                        'val_data_path': val_data_path
                    },
                    'model_params': sum(p.numel() for p in model.parameters()),
                    'epochs_completed': epochs_completed,
                    'train_metrics': train_metrics,
                    'validation_metrics': val_metrics,
                    'test_metrics': [],
                    'metadata': {
                        'train': metadata,
                        'val': val_metadata if val_metadata is not None else metadata
                    },
                    'timestamp': datetime.now().isoformat()
                }
                
                # For each test set, compute metrics
                for test_path in combination['data_set'].get('testPaths', []):
                    # Get test data from cache or load
                    if test_path not in test_cache:
                        try:
                            logging.info(f"📂 Loading test data: {test_path}")
                            test_images, test_values, test_metadata, _, _, _ = load_data(test_path)
                            test_images, test_labels = prepare_data(test_images, test_values, params_config['model_type'], params_config['rav'])
                            X_test = torch.from_numpy(test_images).permute(0, 3, 1, 2)
                            y_test = torch.from_numpy(test_labels)
                            test_dataset = TensorDataset(X_test, y_test)
                            test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
                            # Cache test data
                            test_cache[test_path] = {
                                'test_loader': test_loader,
                                'metadata': test_metadata,
                                'X_test': X_test
                            }
                        except FileNotFoundError as e:
                            logging.error(f"❌ Test file not found: {test_path}")
                            logging.error(f"🔍 Error: {e}")
                            logging.info(f"⏭️ Skipping this test file")
                            continue
                        except Exception as e:
                            logging.error(f"❌ Error loading test data: {test_path}")
                            logging.error(f"🔍 Error: {e}")
                            logging.info(f"⏭️ Skipping this test file")
                            continue
                    else:
                        logging.info(f"🔍 Using cached test data: {test_path}")
                        cached_test_data = test_cache[test_path]
                        test_loader = cached_test_data['test_loader']
                        test_metadata = cached_test_data['metadata']
                        X_test = cached_test_data['X_test']
                    
                    # Get test metrics
                    model.eval()
                    test_predictions = []
                    test_targets = []
                    with torch.no_grad():
                        for data, target in test_loader:
                            data, target = data.to(device), target.to(device)
                            output = model(data)
                            predicted = (output.squeeze(-1) > 0.5).float()
                            test_predictions.extend(predicted.cpu().numpy())
                            test_targets.extend(target.cpu().numpy())
                    
                    test_predictions = np.array(test_predictions)
                    test_targets = np.array(test_targets)
                    test_metrics = calculate_metrics(test_targets, test_predictions)
                    test_metrics['loss'] = None
                    
                    test_result = {
                        'test_path': test_path,
                        'metrics': test_metrics,
                        'metadata': test_metadata,
                        'num_samples': len(X_test)
                    }
                    experiment_result['test_metrics'].append(test_result)
                    
                    # Print test metrics to console
                    print_metrics(test_metrics, f"Test Set ({test_path.split('/')[-1]})")
                
                all_results.append(experiment_result)
                
                logging.info(f"✅ Combination {experiment_counter}/{total_combinations} completed")
                
            except Exception as e:
                logging.error(f"❌ Error in experiment {experiment_counter}: {e}")
                import traceback
                logging.error(traceback.format_exc())
        
        # Clear memory after processing all experiments for current dataset
        logging.info(f"🧹 Clearing memory after dataset: {data_path}")
        del images, values, metadata, val_images, val_values, val_metadata, val_labels, X_train, X_val, y_train, y_val, train_loader, val_loader
        del test_cache
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    # Save all results to file
    results_file = save_results_to_file(all_results)
    
    total_time = time.time() - start_time
    logging.info(f"\n{'='*80}")
    logging.info(f"🎉 Training session completed!")
    logging.info(f"📊 Tested {len(all_results)}/{total_combinations} combinations")
    logging.info(f"⏱️  Total time: {total_time:.2f} seconds ({total_time/60:.2f} minutes)")
    logging.info(f"💾 Results saved to: {results_file}")
    logging.info(f"📝 Log saved to: {log_path}")
    logging.info(f"{'='*80}")


if __name__ == "__main__":
    main()
