# 🧠 Convolutional Neural Networks and Modern Computer Vision

## 📋 Overview

This section covers Convolutional Neural Networks (CNNs) and modern deep learning approaches to computer vision. We'll explore CNN architectures, training techniques, and applications in image classification, object detection, and segmentation.

## 🎯 Learning Objectives

- **Understand** CNN architecture and convolution operations
- **Master** building and training CNNs from scratch
- **Explore** famous CNN architectures (LeNet, AlexNet, VGG, ResNet)
- **Learn** transfer learning and fine-tuning techniques
- **Apply** CNNs to real computer vision problems

## 🔄 Understanding Convolution Operations

### Mathematical Foundation of Convolution

```python
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

class ConvolutionOperations:
    """Understanding convolution operations for CNNs"""
    
    def __init__(self):
        pass
    
    def convolution_2d(self, image, kernel, padding=0, stride=1):
        """Implement 2D convolution operation"""
        
        # Add padding if specified
        if padding > 0:
            image = np.pad(image, padding, mode='constant', constant_values=0)
        
        # Get dimensions
        img_h, img_w = image.shape
        ker_h, ker_w = kernel.shape
        
        # Calculate output dimensions
        out_h = (img_h - ker_h) // stride + 1
        out_w = (img_w - ker_w) // stride + 1
        
        # Initialize output
        output = np.zeros((out_h, out_w))
        
        # Perform convolution
        for i in range(0, out_h):
            for j in range(0, out_w):
                # Extract region
                region = image[i*stride:i*stride+ker_h, j*stride:j*stride+ker_w]
                # Element-wise multiplication and sum
                output[i, j] = np.sum(region * kernel)
        
        return output
    
    def demonstrate_convolution_concepts(self):
        """Demonstrate key convolution concepts"""
        
        print("🔄 Convolution Operations Demonstration")
        print("=" * 45)
        
        # Create sample image
        image = np.array([
            [1, 2, 3, 0, 1],
            [0, 1, 2, 3, 1],
            [3, 0, 1, 2, 0],
            [2, 3, 0, 1, 2],
            [1, 0, 3, 2, 1]
        ], dtype=np.float32)
        
        # Define different kernels
        kernels = {
            'Identity': np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]]),
            'Edge Detection': np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]]),
            'Gaussian Blur': np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]]) / 16,
            'Sharpen': np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]]),
        }
        
        # Apply convolutions
        results = {}
        results['Original'] = image
        
        for kernel_name, kernel in kernels.items():
            results[kernel_name] = self.convolution_2d(image, kernel)
        
        # Visualize results
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.ravel()
        
        for idx, (name, result) in enumerate(list(results.items())[:6]):
            im = axes[idx].imshow(result, cmap='gray', interpolation='nearest')
            axes[idx].set_title(name)
            axes[idx].axis('off')
            plt.colorbar(im, ax=axes[idx], fraction=0.046)
        
        plt.suptitle('Convolution with Different Kernels', fontsize=16)
        plt.tight_layout()
        plt.show()
        
        # Demonstrate padding and stride effects
        print("\n📏 Padding and Stride Effects:")
        
        test_kernel = np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]])
        
        configs = [
            {'padding': 0, 'stride': 1, 'name': 'No Padding, Stride=1'},
            {'padding': 1, 'stride': 1, 'name': 'Padding=1, Stride=1'},
            {'padding': 0, 'stride': 2, 'name': 'No Padding, Stride=2'},
        ]
        
        fig, axes = plt.subplots(1, 4, figsize=(16, 4))
        
        # Original image
        axes[0].imshow(image, cmap='gray')
        axes[0].set_title('Original (5x5)')
        axes[0].axis('off')
        
        for idx, config in enumerate(configs):
            result = self.convolution_2d(image, test_kernel, 
                                       padding=config['padding'], 
                                       stride=config['stride'])
            
            axes[idx+1].imshow(result, cmap='gray')
            axes[idx+1].set_title(f"{config['name']}\nOutput: {result.shape}")
            axes[idx+1].axis('off')
        
        plt.tight_layout()
        plt.show()
        
        return results

# Demonstrate convolution operations
conv_ops = ConvolutionOperations()
conv_results = conv_ops.demonstrate_convolution_concepts()
```

## 🏗️ Building CNN Architecture

### Simple CNN Implementation

```python
class SimpleCNN:
    """Simple Convolutional Neural Network implementation"""
    
    def __init__(self):
        # Network parameters
        self.layers = []
        self.activations = []
        self.gradients = []
        
    def relu(self, x):
        """ReLU activation function"""
        return np.maximum(0, x)
    
    def relu_derivative(self, x):
        """Derivative of ReLU"""
        return (x > 0).astype(float)
    
    def softmax(self, x):
        """Softmax activation function"""
        exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=-1, keepdims=True)
    
    def conv_layer(self, input_data, filters, bias, stride=1, padding=0):
        """Convolutional layer implementation"""
        
        # Get dimensions
        batch_size, in_height, in_width, in_channels = input_data.shape
        num_filters, filter_height, filter_width, filter_channels = filters.shape
        
        # Add padding
        if padding > 0:
            input_data = np.pad(input_data, 
                              ((0, 0), (padding, padding), (padding, padding), (0, 0)),
                              mode='constant')
        
        # Calculate output dimensions
        out_height = (input_data.shape[1] - filter_height) // stride + 1
        out_width = (input_data.shape[2] - filter_width) // stride + 1
        
        # Initialize output
        output = np.zeros((batch_size, out_height, out_width, num_filters))
        
        # Perform convolution
        for b in range(batch_size):
            for f in range(num_filters):
                for i in range(out_height):
                    for j in range(out_width):
                        # Extract region
                        h_start = i * stride
                        h_end = h_start + filter_height
                        w_start = j * stride
                        w_end = w_start + filter_width
                        
                        region = input_data[b, h_start:h_end, w_start:w_end, :]
                        
                        # Convolution operation
                        conv_result = np.sum(region * filters[f]) + bias[f]
                        output[b, i, j, f] = conv_result
        
        return output
    
    def max_pool(self, input_data, pool_size=2, stride=2):
        """Max pooling layer implementation"""
        
        batch_size, in_height, in_width, in_channels = input_data.shape
        
        # Calculate output dimensions
        out_height = (in_height - pool_size) // stride + 1
        out_width = (in_width - pool_size) // stride + 1
        
        # Initialize output
        output = np.zeros((batch_size, out_height, out_width, in_channels))
        
        # Perform max pooling
        for b in range(batch_size):
            for c in range(in_channels):
                for i in range(out_height):
                    for j in range(out_width):
                        # Extract region
                        h_start = i * stride
                        h_end = h_start + pool_size
                        w_start = j * stride
                        w_end = w_start + pool_size
                        
                        region = input_data[b, h_start:h_end, w_start:w_end, c]
                        output[b, i, j, c] = np.max(region)
        
        return output
    
    def dense_layer(self, input_data, weights, bias):
        """Dense (fully connected) layer"""
        return np.dot(input_data, weights) + bias
    
    def forward_pass(self, X):
        """Forward pass through the network"""
        
        # Reshape input for CNN (add channel dimension if needed)
        if len(X.shape) == 3:
            X = X.reshape(X.shape[0], X.shape[1], X.shape[2], 1)
        
        current_input = X
        
        # Convolutional layers
        # Layer 1: Conv + ReLU + MaxPool
        filters1 = np.random.randn(8, 3, 3, 1) * 0.1  # 8 filters, 3x3, 1 input channel
        bias1 = np.zeros(8)
        
        conv1 = self.conv_layer(current_input, filters1, bias1, padding=1)
        relu1 = self.relu(conv1)
        pool1 = self.max_pool(relu1)
        
        # Layer 2: Conv + ReLU + MaxPool
        filters2 = np.random.randn(16, 3, 3, 8) * 0.1  # 16 filters, 3x3, 8 input channels
        bias2 = np.zeros(16)
        
        conv2 = self.conv_layer(pool1, filters2, bias2, padding=1)
        relu2 = self.relu(conv2)
        pool2 = self.max_pool(relu2)
        
        # Flatten for dense layers
        flattened = pool2.reshape(pool2.shape[0], -1)
        
        # Dense layers
        dense1_weights = np.random.randn(flattened.shape[1], 64) * 0.1
        dense1_bias = np.zeros(64)
        dense1 = self.dense_layer(flattened, dense1_weights, dense1_bias)
        relu3 = self.relu(dense1)
        
        # Output layer
        output_weights = np.random.randn(64, 10) * 0.1  # 10 classes
        output_bias = np.zeros(10)
        output = self.dense_layer(relu3, output_weights, output_bias)
        
        predictions = self.softmax(output)
        
        return predictions, {
            'conv1': conv1, 'relu1': relu1, 'pool1': pool1,
            'conv2': conv2, 'relu2': relu2, 'pool2': pool2,
            'flattened': flattened, 'dense1': dense1, 'relu3': relu3,
            'output': output
        }
    
    def demonstrate_cnn_architecture(self):
        """Demonstrate CNN architecture and forward pass"""
        
        print("\n🏗️ CNN Architecture Demonstration")
        print("=" * 40)
        
        # Create sample input (batch of 28x28 images)
        batch_size = 4
        sample_input = np.random.randn(batch_size, 28, 28, 1)
        
        print(f"Input shape: {sample_input.shape}")
        
        # Forward pass
        predictions, activations = self.forward_pass(sample_input)
        
        print(f"\nLayer outputs:")
        print(f"Conv1 output: {activations['conv1'].shape}")
        print(f"Pool1 output: {activations['pool1'].shape}")
        print(f"Conv2 output: {activations['conv2'].shape}")
        print(f"Pool2 output: {activations['pool2'].shape}")
        print(f"Flattened: {activations['flattened'].shape}")
        print(f"Dense1 output: {activations['dense1'].shape}")
        print(f"Final predictions: {predictions.shape}")
        
        # Visualize feature maps
        self.visualize_feature_maps(activations)
        
        return predictions, activations
    
    def visualize_feature_maps(self, activations):
        """Visualize feature maps from different layers"""
        
        # Visualize first sample's feature maps
        conv1_maps = activations['conv1'][0]  # First sample
        conv2_maps = activations['conv2'][0]  # First sample
        
        # Conv1 feature maps (8 filters)
        fig, axes = plt.subplots(2, 4, figsize=(12, 6))
        axes = axes.ravel()
        
        for i in range(min(8, conv1_maps.shape[-1])):
            axes[i].imshow(conv1_maps[:, :, i], cmap='gray')
            axes[i].set_title(f'Conv1 Filter {i+1}')
            axes[i].axis('off')
        
        plt.suptitle('First Convolutional Layer Feature Maps', fontsize=14)
        plt.tight_layout()
        plt.show()
        
        # Conv2 feature maps (first 8 of 16 filters)
        fig, axes = plt.subplots(2, 4, figsize=(12, 6))
        axes = axes.ravel()
        
        for i in range(min(8, conv2_maps.shape[-1])):
            axes[i].imshow(conv2_maps[:, :, i], cmap='gray')
            axes[i].set_title(f'Conv2 Filter {i+1}')
            axes[i].axis('off')
        
        plt.suptitle('Second Convolutional Layer Feature Maps (First 8)', fontsize=14)
        plt.tight_layout()
        plt.show()

# Demonstrate CNN architecture
simple_cnn = SimpleCNN()
cnn_predictions, cnn_activations = simple_cnn.demonstrate_cnn_architecture()
```

## 🏛️ Famous CNN Architectures

### Implementing Classic Architectures

```python
class CNNArchitectures:
    """Implementation of famous CNN architectures"""
    
    def __init__(self):
        pass
    
    def leNet_architecture(self):
        """LeNet-5 architecture specification"""
        architecture = {
            'name': 'LeNet-5',
            'year': 1998,
            'layers': [
                {'type': 'Conv2D', 'filters': 6, 'kernel_size': 5, 'activation': 'tanh'},
                {'type': 'AvgPool2D', 'pool_size': 2},
                {'type': 'Conv2D', 'filters': 16, 'kernel_size': 5, 'activation': 'tanh'},
                {'type': 'AvgPool2D', 'pool_size': 2},
                {'type': 'Flatten'},
                {'type': 'Dense', 'units': 120, 'activation': 'tanh'},
                {'type': 'Dense', 'units': 84, 'activation': 'tanh'},
                {'type': 'Dense', 'units': 10, 'activation': 'softmax'}
            ],
            'input_shape': (32, 32, 1),
            'parameters': 60000
        }
        return architecture
    
    def alexNet_architecture(self):
        """AlexNet architecture specification"""
        architecture = {
            'name': 'AlexNet',
            'year': 2012,
            'layers': [
                {'type': 'Conv2D', 'filters': 96, 'kernel_size': 11, 'stride': 4, 'activation': 'relu'},
                {'type': 'MaxPool2D', 'pool_size': 3, 'stride': 2},
                {'type': 'Conv2D', 'filters': 256, 'kernel_size': 5, 'padding': 2, 'activation': 'relu'},
                {'type': 'MaxPool2D', 'pool_size': 3, 'stride': 2},
                {'type': 'Conv2D', 'filters': 384, 'kernel_size': 3, 'padding': 1, 'activation': 'relu'},
                {'type': 'Conv2D', 'filters': 384, 'kernel_size': 3, 'padding': 1, 'activation': 'relu'},
                {'type': 'Conv2D', 'filters': 256, 'kernel_size': 3, 'padding': 1, 'activation': 'relu'},
                {'type': 'MaxPool2D', 'pool_size': 3, 'stride': 2},
                {'type': 'Flatten'},
                {'type': 'Dense', 'units': 4096, 'activation': 'relu', 'dropout': 0.5},
                {'type': 'Dense', 'units': 4096, 'activation': 'relu', 'dropout': 0.5},
                {'type': 'Dense', 'units': 1000, 'activation': 'softmax'}
            ],
            'input_shape': (224, 224, 3),
            'parameters': 60000000
        }
        return architecture
    
    def vgg16_architecture(self):
        """VGG-16 architecture specification"""
        architecture = {
            'name': 'VGG-16',
            'year': 2014,
            'layers': [
                # Block 1
                {'type': 'Conv2D', 'filters': 64, 'kernel_size': 3, 'padding': 1, 'activation': 'relu'},
                {'type': 'Conv2D', 'filters': 64, 'kernel_size': 3, 'padding': 1, 'activation': 'relu'},
                {'type': 'MaxPool2D', 'pool_size': 2},
                
                # Block 2
                {'type': 'Conv2D', 'filters': 128, 'kernel_size': 3, 'padding': 1, 'activation': 'relu'},
                {'type': 'Conv2D', 'filters': 128, 'kernel_size': 3, 'padding': 1, 'activation': 'relu'},
                {'type': 'MaxPool2D', 'pool_size': 2},
                
                # Block 3
                {'type': 'Conv2D', 'filters': 256, 'kernel_size': 3, 'padding': 1, 'activation': 'relu'},
                {'type': 'Conv2D', 'filters': 256, 'kernel_size': 3, 'padding': 1, 'activation': 'relu'},
                {'type': 'Conv2D', 'filters': 256, 'kernel_size': 3, 'padding': 1, 'activation': 'relu'},
                {'type': 'MaxPool2D', 'pool_size': 2},
                
                # Block 4
                {'type': 'Conv2D', 'filters': 512, 'kernel_size': 3, 'padding': 1, 'activation': 'relu'},
                {'type': 'Conv2D', 'filters': 512, 'kernel_size': 3, 'padding': 1, 'activation': 'relu'},
                {'type': 'Conv2D', 'filters': 512, 'kernel_size': 3, 'padding': 1, 'activation': 'relu'},
                {'type': 'MaxPool2D', 'pool_size': 2},
                
                # Block 5
                {'type': 'Conv2D', 'filters': 512, 'kernel_size': 3, 'padding': 1, 'activation': 'relu'},
                {'type': 'Conv2D', 'filters': 512, 'kernel_size': 3, 'padding': 1, 'activation': 'relu'},
                {'type': 'Conv2D', 'filters': 512, 'kernel_size': 3, 'padding': 1, 'activation': 'relu'},
                {'type': 'MaxPool2D', 'pool_size': 2},
                
                # Classifier
                {'type': 'Flatten'},
                {'type': 'Dense', 'units': 4096, 'activation': 'relu'},
                {'type': 'Dense', 'units': 4096, 'activation': 'relu'},
                {'type': 'Dense', 'units': 1000, 'activation': 'softmax'}
            ],
            'input_shape': (224, 224, 3),
            'parameters': 138000000
        }
        return architecture
    
    def resnet_block(self, filters, stride=1):
        """ResNet residual block specification"""
        return {
            'type': 'ResidualBlock',
            'layers': [
                {'type': 'Conv2D', 'filters': filters, 'kernel_size': 3, 'stride': stride, 'padding': 1},
                {'type': 'BatchNorm'},
                {'type': 'ReLU'},
                {'type': 'Conv2D', 'filters': filters, 'kernel_size': 3, 'stride': 1, 'padding': 1},
                {'type': 'BatchNorm'},
            ],
            'shortcut': True
        }
    
    def resnet50_architecture(self):
        """ResNet-50 architecture specification (simplified)"""
        architecture = {
            'name': 'ResNet-50',
            'year': 2015,
            'key_innovation': 'Residual connections to solve vanishing gradient problem',
            'layers': [
                {'type': 'Conv2D', 'filters': 64, 'kernel_size': 7, 'stride': 2, 'padding': 3},
                {'type': 'BatchNorm'},
                {'type': 'ReLU'},
                {'type': 'MaxPool2D', 'pool_size': 3, 'stride': 2, 'padding': 1},
                
                # Residual blocks would go here
                {'type': 'ResidualBlocks', 'count': 16, 'filters': [64, 128, 256, 512]},
                
                {'type': 'GlobalAvgPool2D'},
                {'type': 'Dense', 'units': 1000, 'activation': 'softmax'}
            ],
            'input_shape': (224, 224, 3),
            'parameters': 25600000
        }
        return architecture
    
    def compare_architectures(self):
        """Compare different CNN architectures"""
        
        print("\n🏛️ Famous CNN Architectures Comparison")
        print("=" * 50)
        
        architectures = [
            self.leNet_architecture(),
            self.alexNet_architecture(),
            self.vgg16_architecture(),
            self.resnet50_architecture()
        ]
        
        # Create comparison table
        comparison_data = []
        for arch in architectures:
            comparison_data.append({
                'Architecture': arch['name'],
                'Year': arch['year'],
                'Input Shape': f"{arch['input_shape'][0]}×{arch['input_shape'][1]}×{arch['input_shape'][2]}",
                'Parameters (M)': f"{arch['parameters'] / 1000000:.1f}M",
                'Layers': len([l for l in arch['layers'] if l['type'] in ['Conv2D', 'Dense']])
            })
        
        # Display comparison
        for data in comparison_data:
            print(f"\n{data['Architecture']} ({data['Year']}):")
            print(f"  Input Shape: {data['Input Shape']}")
            print(f"  Parameters: {data['Parameters (M)']}")
            print(f"  Main Layers: {data['Layers']}")
        
        # Visualize architecture evolution
        years = [arch['year'] for arch in architectures]
        params = [arch['parameters'] / 1000000 for arch in architectures]
        names = [arch['name'] for arch in architectures]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Parameters over time
        ax1.plot(years, params, 'o-', linewidth=2, markersize=8)
        for i, name in enumerate(names):
            ax1.annotate(name, (years[i], params[i]), xytext=(5, 5), 
                        textcoords='offset points', fontsize=10)
        
        ax1.set_xlabel('Year')
        ax1.set_ylabel('Parameters (Millions)')
        ax1.set_title('CNN Architecture Evolution: Model Size')
        ax1.grid(True, alpha=0.3)
        ax1.set_yscale('log')
        
        # Architecture timeline
        colors = ['blue', 'red', 'green', 'orange']
        bars = ax2.bar(names, params, color=colors, alpha=0.7)
        ax2.set_ylabel('Parameters (Millions)')
        ax2.set_title('Model Complexity Comparison')
        ax2.set_yscale('log')
        
        # Add value labels on bars
        for bar, param in zip(bars, params):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{param:.1f}M', ha='center', va='bottom')
        
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()
        
        return architectures

# Compare CNN architectures
cnn_architectures = CNNArchitectures()
architecture_comparison = cnn_architectures.compare_architectures()
```

## 🎯 Transfer Learning and Applications

### Transfer Learning Implementation

```python
class TransferLearning:
    """Transfer learning techniques for computer vision"""
    
    def __init__(self):
        self.feature_extractor = None
        self.classifier = None
    
    def simulate_pretrained_features(self, images, model_type='vgg'):
        """Simulate extracting features from pretrained model"""
        
        # Simulate different pretrained models
        if model_type == 'vgg':
            # VGG-like features: deep but narrow
            features = self.extract_vgg_features(images)
        elif model_type == 'resnet':
            # ResNet-like features: skip connections
            features = self.extract_resnet_features(images)
        else:
            # Generic CNN features
            features = self.extract_generic_features(images)
        
        return features
    
    def extract_vgg_features(self, images):
        """Simulate VGG feature extraction"""
        batch_size = images.shape[0]
        
        # Simulate multiple conv blocks with pooling
        features = images.copy()
        
        # Block 1: 64 filters
        features = self.simulate_conv_block(features, 64)
        features = self.simulate_pooling(features)
        
        # Block 2: 128 filters  
        features = self.simulate_conv_block(features, 128)
        features = self.simulate_pooling(features)
        
        # Block 3: 256 filters
        features = self.simulate_conv_block(features, 256)
        features = self.simulate_pooling(features)
        
        # Global average pooling
        features = np.mean(features, axis=(1, 2))
        
        return features
    
    def extract_resnet_features(self, images):
        """Simulate ResNet feature extraction with residual connections"""
        batch_size = images.shape[0]
        features = images.copy()
        
        # Simulate residual blocks
        for block in range(4):
            # Main path
            main_path = self.simulate_conv_block(features, 64 * (2**block))
            
            # Residual connection (skip connection)
            if features.shape == main_path.shape:
                features = main_path + features  # Residual connection
            else:
                features = main_path
            
            # Pooling between blocks
            if block < 3:
                features = self.simulate_pooling(features)
        
        # Global average pooling
        features = np.mean(features, axis=(1, 2))
        
        return features
    
    def extract_generic_features(self, images):
        """Extract generic CNN features"""
        # Simple feature extraction: flatten and reduce
        features = images.reshape(images.shape[0], -1)
        
        # Simulate feature reduction
        np.random.seed(42)
        reduction_matrix = np.random.randn(features.shape[1], 512) * 0.1
        features = np.dot(features, reduction_matrix)
        features = np.maximum(0, features)  # ReLU
        
        return features
    
    def simulate_conv_block(self, input_data, filters):
        """Simulate a convolution block"""
        # Simple simulation: random linear transformation
        batch_size, height, width = input_data.shape[:3]
        
        # Simulate convolution effect
        np.random.seed(42)
        output = np.random.randn(batch_size, height, width, filters) * 0.1
        
        # Add some structure based on input
        if len(input_data.shape) == 3:
            input_mean = np.mean(input_data, axis=(1, 2), keepdims=True)
            output = output + input_mean.reshape(batch_size, 1, 1, 1)
        
        return output
    
    def simulate_pooling(self, input_data, pool_size=2):
        """Simulate max pooling"""
        batch_size, height, width = input_data.shape[:3]
        
        new_height = height // pool_size
        new_width = width // pool_size
        
        if len(input_data.shape) == 4:
            channels = input_data.shape[3]
            output = np.zeros((batch_size, new_height, new_width, channels))
        else:
            output = np.zeros((batch_size, new_height, new_width))
        
        # Simple downsampling
        for i in range(new_height):
            for j in range(new_width):
                if len(input_data.shape) == 4:
                    output[:, i, j, :] = np.mean(
                        input_data[:, i*pool_size:(i+1)*pool_size, 
                                  j*pool_size:(j+1)*pool_size, :], 
                        axis=(1, 2)
                    )
                else:
                    output[:, i, j] = np.mean(
                        input_data[:, i*pool_size:(i+1)*pool_size, 
                                  j*pool_size:(j+1)*pool_size], 
                        axis=(1, 2)
                    )
        
        return output
    
    def fine_tuning_strategies(self):
        """Demonstrate different fine-tuning strategies"""
        
        strategies = {
            'Feature Extraction': {
                'description': 'Freeze pretrained weights, train only classifier',
                'pros': ['Fast training', 'Less data needed', 'Prevents overfitting'],
                'cons': ['Limited adaptation', 'May not capture domain-specific features'],
                'use_case': 'Small dataset, similar domain'
            },
            
            'Fine-tuning All Layers': {
                'description': 'Train all layers with low learning rate',
                'pros': ['Full adaptation', 'Best performance potential'],
                'cons': ['Requires more data', 'Risk of overfitting', 'Slower training'],
                'use_case': 'Large dataset, different domain'
            },
            
            'Gradual Unfreezing': {
                'description': 'Progressively unfreeze layers during training',
                'pros': ['Balanced approach', 'Stable training', 'Good performance'],
                'cons': ['More complex training schedule', 'Requires tuning'],
                'use_case': 'Medium dataset, moderately different domain'
            },
            
            'Layer-wise Learning Rates': {
                'description': 'Different learning rates for different layers',
                'pros': ['Precise control', 'Preserves low-level features'],
                'cons': ['Complex hyperparameter tuning', 'Implementation complexity'],
                'use_case': 'When you know which layers to adapt'
            }
        }
        
        return strategies
    
    def demonstrate_transfer_learning(self):
        """Demonstrate transfer learning concepts"""
        
        print("\n🎯 Transfer Learning Demonstration")
        print("=" * 40)
        
        # Create sample data
        np.random.seed(42)
        num_samples = 100
        sample_images = np.random.randn(num_samples, 32, 32)
        sample_labels = np.random.randint(0, 5, num_samples)  # 5 classes
        
        print(f"Sample dataset: {sample_images.shape}")
        print(f"Number of classes: {len(np.unique(sample_labels))}")
        
        # Extract features using different pretrained models
        models = ['vgg', 'resnet', 'generic']
        features_dict = {}
        
        for model in models:
            features = self.simulate_pretrained_features(sample_images, model)
            features_dict[model] = features
            print(f"\n{model.upper()} features shape: {features.shape}")
        
        # Visualize feature distributions
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        for idx, (model, features) in enumerate(features_dict.items()):
            # Plot feature distribution for first few dimensions
            for dim in range(min(5, features.shape[1])):
                axes[idx].hist(features[:, dim], alpha=0.6, bins=20, 
                              label=f'Dim {dim+1}')
            
            axes[idx].set_title(f'{model.upper()} Feature Distribution')
            axes[idx].set_xlabel('Feature Value')
            axes[idx].set_ylabel('Frequency')
            axes[idx].legend()
        
        plt.tight_layout()
        plt.show()
        
        # Fine-tuning strategies
        strategies = self.fine_tuning_strategies()
        
        print("\n📋 Fine-tuning Strategies:")
        for strategy_name, strategy_info in strategies.items():
            print(f"\n{strategy_name}:")
            print(f"  Description: {strategy_info['description']}")
            print(f"  Pros: {', '.join(strategy_info['pros'])}")
            print(f"  Cons: {', '.join(strategy_info['cons'])}")
            print(f"  Best for: {strategy_info['use_case']}")
        
        return features_dict, strategies

# Demonstrate transfer learning
transfer_learning = TransferLearning()
tl_features, tl_strategies = transfer_learning.demonstrate_transfer_learning()
```

## 🎯 Modern Computer Vision Applications

### Object Detection and Segmentation Concepts

```python
class ModernCVApplications:
    """Modern computer vision applications"""
    
    def __init__(self):
        pass
    
    def object_detection_concepts(self):
        """Explain object detection concepts"""
        
        concepts = {
            'Classification vs Detection vs Segmentation': {
                'Classification': 'What is in the image? (single label)',
                'Object Detection': 'What and where? (bounding boxes)',
                'Instance Segmentation': 'What, where, and exact shape? (pixel masks)',
                'Semantic Segmentation': 'Label every pixel by class'
            },
            
            'Object Detection Approaches': {
                'Two-Stage Detectors': {
                    'examples': ['R-CNN', 'Fast R-CNN', 'Faster R-CNN'],
                    'process': 'Generate proposals → Classify proposals',
                    'pros': 'High accuracy',
                    'cons': 'Slower inference'
                },
                'One-Stage Detectors': {
                    'examples': ['YOLO', 'SSD', 'RetinaNet'],
                    'process': 'Direct prediction from feature maps',
                    'pros': 'Fast inference',
                    'cons': 'Potentially lower accuracy'
                }
            },
            
            'Key Components': {
                'Anchor Boxes': 'Predefined boxes of different scales and ratios',
                'IoU (Intersection over Union)': 'Overlap metric for bounding boxes',
                'Non-Maximum Suppression': 'Remove duplicate detections',
                'Feature Pyramid Networks': 'Multi-scale feature extraction'
            }
        }
        
        return concepts
    
    def simulate_object_detection(self, image_size=(224, 224)):
        """Simulate object detection pipeline"""
        
        # Create synthetic image with objects
        image = np.zeros(image_size)
        
        # Add some "objects" (rectangles)
        objects = [
            {'bbox': [50, 50, 100, 80], 'class': 'car', 'confidence': 0.95},
            {'bbox': [150, 120, 200, 180], 'class': 'person', 'confidence': 0.87},
            {'bbox': [80, 160, 120, 200], 'class': 'bike', 'confidence': 0.73}
        ]
        
        # Draw objects on image
        for obj in objects:
            x1, y1, x2, y2 = obj['bbox']
            image[y1:y2, x1:x2] = np.random.random() * 0.8 + 0.2
        
        return image, objects
    
    def calculate_iou(self, box1, box2):
        """Calculate Intersection over Union"""
        x1_1, y1_1, x2_1, y2_1 = box1
        x1_2, y1_2, x2_2, y2_2 = box2
        
        # Calculate intersection
        x1_int = max(x1_1, x1_2)
        y1_int = max(y1_1, y1_2)
        x2_int = min(x2_1, x2_2)
        y2_int = min(y2_1, y2_2)
        
        if x2_int <= x1_int or y2_int <= y1_int:
            return 0.0
        
        intersection = (x2_int - x1_int) * (y2_int - y1_int)
        
        # Calculate union
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0
    
    def non_max_suppression(self, detections, iou_threshold=0.5):
        """Apply Non-Maximum Suppression"""
        
        if len(detections) == 0:
            return []
        
        # Sort by confidence
        detections = sorted(detections, key=lambda x: x['confidence'], reverse=True)
        
        keep = []
        
        while detections:
            # Keep the highest confidence detection
            current = detections.pop(0)
            keep.append(current)
            
            # Remove detections with high IoU
            detections = [
                det for det in detections 
                if self.calculate_iou(current['bbox'], det['bbox']) < iou_threshold
            ]
        
        return keep
    
    def demonstrate_cv_applications(self):
        """Demonstrate modern CV applications"""
        
        print("\n🎯 Modern Computer Vision Applications")
        print("=" * 45)
        
        # Object detection concepts
        concepts = self.object_detection_concepts()
        
        print("Object Detection Overview:")
        for category, info in concepts.items():
            print(f"\n{category}:")
            if isinstance(info, dict):
                for key, value in info.items():
                    if isinstance(value, dict):
                        print(f"  {key}:")
                        for sub_key, sub_value in value.items():
                            print(f"    {sub_key}: {sub_value}")
                    else:
                        print(f"  {key}: {value}")
        
        # Simulate object detection
        image, true_objects = self.simulate_object_detection()
        
        # Simulate some predictions (with noise)
        predicted_objects = []
        for obj in true_objects:
            # Add some noise to simulate prediction uncertainty
            noisy_bbox = [
                obj['bbox'][0] + np.random.randint(-5, 6),
                obj['bbox'][1] + np.random.randint(-5, 6),
                obj['bbox'][2] + np.random.randint(-5, 6),
                obj['bbox'][3] + np.random.randint(-5, 6)
            ]
            
            predicted_objects.append({
                'bbox': noisy_bbox,
                'class': obj['class'],
                'confidence': obj['confidence'] + np.random.normal(0, 0.05)
            })
        
        # Add some false positives
        predicted_objects.append({
            'bbox': [30, 30, 60, 60],
            'class': 'dog',
            'confidence': 0.45
        })
        
        # Apply NMS
        nms_objects = self.non_max_suppression(predicted_objects, iou_threshold=0.3)
        
        # Visualize results
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Original image with true objects
        axes[0].imshow(image, cmap='gray')
        for obj in true_objects:
            x1, y1, x2, y2 = obj['bbox']
            rect = plt.Rectangle((x1, y1), x2-x1, y2-y1, 
                               fill=False, color='green', linewidth=2)
            axes[0].add_patch(rect)
            axes[0].text(x1, y1-5, f"{obj['class']}", color='green', fontsize=10)
        axes[0].set_title('Ground Truth')
        axes[0].axis('off')
        
        # Predictions before NMS
        axes[1].imshow(image, cmap='gray')
        for obj in predicted_objects:
            x1, y1, x2, y2 = obj['bbox']
            rect = plt.Rectangle((x1, y1), x2-x1, y2-y1, 
                               fill=False, color='red', linewidth=2)
            axes[1].add_patch(rect)
            axes[1].text(x1, y1-5, f"{obj['class']} {obj['confidence']:.2f}", 
                        color='red', fontsize=8)
        axes[1].set_title('Before NMS')
        axes[1].axis('off')
        
        # Predictions after NMS
        axes[2].imshow(image, cmap='gray')
        for obj in nms_objects:
            x1, y1, x2, y2 = obj['bbox']
            rect = plt.Rectangle((x1, y1), x2-x1, y2-y1, 
                               fill=False, color='blue', linewidth=2)
            axes[2].add_patch(rect)
            axes[2].text(x1, y1-5, f"{obj['class']} {obj['confidence']:.2f}", 
                        color='blue', fontsize=8)
        axes[2].set_title('After NMS')
        axes[2].axis('off')
        
        plt.tight_layout()
        plt.show()
        
        # Calculate IoU examples
        print("\n📊 IoU Examples:")
        for i, true_obj in enumerate(true_objects):
            for pred_obj in predicted_objects:
                if true_obj['class'] == pred_obj['class']:
                    iou = self.calculate_iou(true_obj['bbox'], pred_obj['bbox'])
                    print(f"  {true_obj['class']}: IoU = {iou:.3f}")
                    break
        
        return concepts, true_objects, predicted_objects, nms_objects

# Demonstrate modern CV applications
modern_cv = ModernCVApplications()
cv_concepts, true_objs, pred_objs, nms_objs = modern_cv.demonstrate_cv_applications()
```

## 📚 Summary

We've explored Convolutional Neural Networks and modern computer vision:

### Key Concepts Mastered

1. **CNN Fundamentals**: Convolution operations, padding, stride, and pooling
2. **CNN Architecture**: Building networks from scratch and understanding layer functions
3. **Famous Architectures**: LeNet, AlexNet, VGG, ResNet and their innovations
4. **Transfer Learning**: Feature extraction, fine-tuning strategies, and applications
5. **Modern Applications**: Object detection, segmentation concepts, and evaluation metrics

### Technical Skills Developed

- Implementing convolution operations and CNN layers from scratch
- Understanding different CNN architectures and their trade-offs
- Applying transfer learning techniques effectively
- Working with object detection pipelines and evaluation metrics
- Analyzing feature maps and understanding what CNNs learn

### Modern Computer Vision Landscape

This foundation prepares you for:

- Advanced architectures (Transformers in Vision, EfficientNet)
- State-of-the-art object detection (YOLO v8, DETR)
- Instance and semantic segmentation
- Generative models for computer vision
- Multi-modal vision-language models

---

**Ready to see the world through neural networks? Let's build intelligent vision systems! 🧠**