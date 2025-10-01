# CIFAR-10 Image Classification with PyTorch

A deep learning project for classifying images from the CIFAR-10 dataset using a custom Convolutional Neural Network (CNN) architecture implemented in PyTorch. This project demonstrates advanced computer vision techniques including data augmentation, separable convolutions, and efficient network design.

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Model Architecture](#model-architecture)
- [Data Augmentation](#data-augmentation)
- [Training Results](#training-results)
- [Dependencies](#dependencies)
- [Contributing](#contributing)
- [License](#license)

## 🎯 Overview

This project implements a sophisticated CNN for CIFAR-10 image classification, achieving high accuracy through:
- Custom network architecture with separable convolutions
- Advanced data augmentation using Albumentations
- Efficient training pipeline with GPU acceleration
- Comprehensive visualization and analysis tools

The CIFAR-10 dataset consists of 60,000 32x32 color images in 10 classes: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, and truck.

## ✨ Features

- **Custom CNN Architecture**: Implements a novel network design with separable convolutions and dilated convolutions
- **Advanced Data Augmentation**: Uses Albumentations library for sophisticated image transformations
- **GPU Acceleration**: Automatic CUDA detection and optimization
- **Comprehensive Training Pipeline**: Complete training and testing framework with progress tracking
- **Visualization Tools**: Built-in functions for displaying images and training progress
- **Modular Design**: Clean, well-documented code with separate modules for different functionalities

## 📁 Project Structure

```
S7/
├── README.md                 # This file
├── Notebook.ipynb           # Main Jupyter notebook for experimentation
├── model.py                 # CNN model architecture definition
├── data_loader.py           # Data loading and preprocessing utilities
├── data_augmentation.py     # Data augmentation pipeline using Albumentations
└── utils.py                 # Utility functions for training, testing, and visualization
```

## 🏗️ Model Architecture

The `CIFAR10_Network` implements a custom CNN with the following key components:

### Architecture Highlights

1. **Input Block**: Initial convolution with batch normalization and dropout
2. **Convolutional Blocks**: Multiple conv blocks with increasing channel depth
3. **Transition Blocks**: 1x1 convolutions for channel reduction
4. **Dilated Convolutions**: Expanded receptive field without increasing parameters
5. **Separable Convolutions**: Depthwise separable convolutions for efficiency
6. **Global Average Pooling**: Final classification layer

### Key Features

- **Separable Convolutions**: Reduces computational complexity while maintaining performance
- **Dilated Convolutions**: Increases receptive field without adding parameters
- **Batch Normalization**: Stabilizes training and improves convergence
- **Dropout**: Prevents overfitting with configurable dropout rates
- **Residual-like Connections**: Skip connections for better gradient flow

### Model Summary

```
Total Parameters: ~84,000
Input Size: 3x32x32 (RGB images)
Output: 10 classes (CIFAR-10 categories)
```

## 🔄 Data Augmentation

The project uses Albumentations for sophisticated data augmentation:

### Training Augmentations

- **Horizontal Flip**: Random horizontal flipping (50% probability)
- **Shift Scale Rotate**: Random geometric transformations
- **Coarse Dropout**: Random rectangular region masking
- **Normalization**: Channel-wise normalization using CIFAR-10 statistics

### Benefits

- **Improved Generalization**: Reduces overfitting through data diversity
- **Better Performance**: Increases effective dataset size
- **Robustness**: Model learns to handle various image variations

## 📊 Training Results

The model achieves competitive performance on CIFAR-10:

- **Training Accuracy**: ~75%+ after 25 epochs
- **Test Accuracy**: ~75%+ (comparable to training, indicating good generalization)
- **Convergence**: Stable training with learning rate scheduling

### Training Configuration

- **Optimizer**: SGD with momentum (0.9)
- **Learning Rate**: 0.1 with step decay (gamma=0.1, step_size=24)
- **Batch Size**: 128
- **Epochs**: 25
- **Dropout**: 0.05

## 📦 Dependencies

### Core Dependencies

- **PyTorch**: Deep learning framework
- **Torchvision**: Computer vision utilities
- **Albumentations**: Advanced data augmentation
- **OpenCV**: Image processing
- **Matplotlib**: Visualization
- **NumPy**: Numerical computing
- **tqdm**: Progress bars

### Optional Dependencies

- **CUDA**: GPU acceleration
- **Jupyter**: Interactive development
- **torchsummary**: Model architecture visualization

## 🔧 Configuration

### Data Configuration

```python
# CIFAR-10 normalization values
means = (0.4914, 0.4822, 0.4465)
stdevs = (0.2023, 0.1994, 0.2010)

# Class labels
CIFAR10_CLASS_LABELS = ("airplane", "automobile", "bird", "cat", "deer", 
                       "dog", "frog", "horse", "ship", "truck")
```

### Model Configuration

```python
# Model parameters
dropout_value = 0.05
batch_size = 128
learning_rate = 0.1
momentum = 0.9
```

## 🎨 Visualization

The project includes comprehensive visualization tools:

- **Image Display**: Denormalize and display CIFAR-10 images
- **Training Progress**: Real-time accuracy and loss tracking
- **Model Architecture**: Detailed layer-by-layer summary
- **Sample Predictions**: Visualize model predictions on test data

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request. For major changes, please open an issue first to discuss what you would like to change.

### Development Guidelines

1. Follow PEP 8 style guidelines
2. Add docstrings to new functions
3. Include type hints where appropriate
4. Test your changes thoroughly

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

## 🙏 Acknowledgments

- CIFAR-10 dataset creators
- PyTorch team for the excellent framework
- Albumentations team for advanced augmentation tools
- The deep learning community for inspiration and best practices

## 📞 Contact

For questions or suggestions, please open an issue in the repository.

---

**Happy Learning! 🚀**
