"""
🔧 CNN from Scratch - Understanding Convolution

This project implements a Convolutional Neural Network using only NumPy to deeply 
understand how convolution and pooling operations work. You'll implement forward 
and backward passes manually, gaining intuition about gradients in CNNs.

Author: Deep Learning Course
Dataset: MNIST (subset for testing)
Goal: Build CNN from scratch and achieve >80% accuracy
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage
import time
from sklearn.datasets import fetch_openml
from sklearn.preprocessing import LabelEncoder
import seaborn as sns

class ConvolutionLayer:
    def __init__(self, num_filters, filter_size, stride=1, padding=0):
        """
        Convolutional layer implementation from scratch
        
        Args:
            num_filters: Number of filters/kernels
            filter_size: Size of each filter (assumes square)
            stride: Stride for convolution
            padding: Zero padding around input
        """
        self.num_filters = num_filters
        self.filter_size = filter_size
        self.stride = stride
        self.padding = padding
        
        # Initialize filters with Xavier initialization
        self.filters = np.random.randn(num_filters, filter_size, filter_size) * np.sqrt(2.0 / (filter_size * filter_size))
        self.biases = np.zeros(num_filters)
        
        # For backpropagation
        self.last_input = None
        
    def add_padding(self, X):
        """Add zero padding to input"""
        if self.padding == 0:
            return X
        
        if X.ndim == 3:  # Single image
            return np.pad(X, ((0, 0), (self.padding, self.padding), (self.padding, self.padding)), mode='constant')
        else:  # Batch of images
            return np.pad(X, ((0, 0), (0, 0), (self.padding, self.padding), (self.padding, self.padding)), mode='constant')
    
    def forward(self, X):
        """
        Forward pass of convolution
        
        Args:
            X: Input tensor of shape (batch_size, channels, height, width) or (channels, height, width)
        
        Returns:
            Output tensor after convolution
        """
        self.last_input = X.copy()
        
        # Handle single image vs batch
        if X.ndim == 3:
            X = X[np.newaxis, :]  # Add batch dimension
            single_image = True
        else:
            single_image = False
        
        # Add padding
        X_padded = self.add_padding(X)
        
        batch_size, channels, height, width = X_padded.shape
        
        # Calculate output dimensions
        out_height = (height - self.filter_size) // self.stride + 1
        out_width = (width - self.filter_size) // self.stride + 1
        
        # Initialize output
        output = np.zeros((batch_size, self.num_filters, out_height, out_width))
        
        # Perform convolution
        for n in range(batch_size):  # For each image in batch
            for f in range(self.num_filters):  # For each filter
                for i in range(out_height):  # For each output row
                    for j in range(out_width):  # For each output column
                        # Define the region of input
                        h_start = i * self.stride
                        h_end = h_start + self.filter_size
                        w_start = j * self.stride
                        w_end = w_start + self.filter_size
                        
                        # Extract the region
                        region = X_padded[n, :, h_start:h_end, w_start:w_end]
                        
                        # Compute convolution (element-wise multiply and sum)
                        # For multiple input channels, sum across all channels
                        conv_sum = 0
                        for c in range(channels):
                            conv_sum += np.sum(region[c] * self.filters[f])
                        
                        output[n, f, i, j] = conv_sum + self.biases[f]
        
        if single_image:
            output = output.squeeze(0)  # Remove batch dimension
        
        return output
    
    def backward(self, dL_dout, learning_rate=0.01):
        """
        Backward pass of convolution
        
        Args:
            dL_dout: Gradient of loss w.r.t. output
            learning_rate: Learning rate for parameter updates
        
        Returns:
            dL_din: Gradient of loss w.r.t. input
        """
        X = self.last_input
        
        # Handle single image vs batch
        if X.ndim == 3:
            X = X[np.newaxis, :]
            dL_dout = dL_dout[np.newaxis, :]
            single_image = True
        else:
            single_image = False
        
        X_padded = self.add_padding(X)
        batch_size, channels, height, width = X_padded.shape
        
        # Initialize gradients
        dL_dfilters = np.zeros_like(self.filters)
        dL_dbiases = np.zeros_like(self.biases)
        dL_din = np.zeros_like(X_padded)
        
        _, _, out_height, out_width = dL_dout.shape
        
        # Compute gradients
        for n in range(batch_size):
            for f in range(self.num_filters):
                for i in range(out_height):
                    for j in range(out_width):
                        h_start = i * self.stride
                        h_end = h_start + self.filter_size
                        w_start = j * self.stride
                        w_end = w_start + self.filter_size
                        
                        # Gradient w.r.t. filters
                        for c in range(channels):
                            dL_dfilters[f] += dL_dout[n, f, i, j] * X_padded[n, c, h_start:h_end, w_start:w_end]
                        
                        # Gradient w.r.t. input
                        for c in range(channels):
                            dL_din[n, c, h_start:h_end, w_start:w_end] += dL_dout[n, f, i, j] * self.filters[f]
                
                # Gradient w.r.t. biases
                dL_dbiases[f] += np.sum(dL_dout[:, f, :, :])
        
        # Update parameters
        self.filters -= learning_rate * dL_dfilters / batch_size
        self.biases -= learning_rate * dL_dbiases / batch_size
        
        # Remove padding from input gradient
        if self.padding > 0:
            dL_din = dL_din[:, :, self.padding:-self.padding, self.padding:-self.padding]
        
        if single_image:
            dL_din = dL_din.squeeze(0)
        
        return dL_din

class MaxPoolingLayer:
    def __init__(self, pool_size=2, stride=2):
        """
        Max pooling layer implementation from scratch
        
        Args:
            pool_size: Size of pooling window
            stride: Stride for pooling
        """
        self.pool_size = pool_size
        self.stride = stride
        self.last_input = None
        self.max_positions = None
    
    def forward(self, X):
        """Forward pass of max pooling"""
        self.last_input = X.copy()
        
        # Handle single image vs batch
        if X.ndim == 3:
            X = X[np.newaxis, :]
            single_image = True
        else:
            single_image = False
        
        batch_size, channels, height, width = X.shape
        
        # Calculate output dimensions
        out_height = (height - self.pool_size) // self.stride + 1
        out_width = (width - self.pool_size) // self.stride + 1
        
        # Initialize output and position tracking
        output = np.zeros((batch_size, channels, out_height, out_width))
        self.max_positions = np.zeros((batch_size, channels, out_height, out_width, 2), dtype=int)
        
        # Perform max pooling
        for n in range(batch_size):
            for c in range(channels):
                for i in range(out_height):
                    for j in range(out_width):
                        h_start = i * self.stride
                        h_end = h_start + self.pool_size
                        w_start = j * self.stride
                        w_end = w_start + self.pool_size
                        
                        # Extract region and find max
                        region = X[n, c, h_start:h_end, w_start:w_end]
                        max_val = np.max(region)
                        max_pos = np.unravel_index(np.argmax(region), region.shape)
                        
                        output[n, c, i, j] = max_val
                        self.max_positions[n, c, i, j] = [h_start + max_pos[0], w_start + max_pos[1]]
        
        if single_image:
            output = output.squeeze(0)
        
        return output
    
    def backward(self, dL_dout):
        """Backward pass of max pooling"""
        X = self.last_input
        
        # Handle single image vs batch
        if X.ndim == 3:
            X = X[np.newaxis, :]
            dL_dout = dL_dout[np.newaxis, :]
            single_image = True
        else:
            single_image = False
        
        batch_size, channels, height, width = X.shape
        dL_din = np.zeros_like(X)
        
        out_height, out_width = dL_dout.shape[-2:]
        
        # Distribute gradients to max positions
        for n in range(batch_size):
            for c in range(channels):
                for i in range(out_height):
                    for j in range(out_width):
                        max_h, max_w = self.max_positions[n, c, i, j]
                        dL_din[n, c, max_h, max_w] += dL_dout[n, c, i, j]
        
        if single_image:
            dL_din = dL_din.squeeze(0)
        
        return dL_din

class ReLULayer:
    def __init__(self):
        """ReLU activation layer"""
        self.last_input = None
    
    def forward(self, X):
        """Forward pass of ReLU"""
        self.last_input = X.copy()
        return np.maximum(0, X)
    
    def backward(self, dL_dout):
        """Backward pass of ReLU"""
        dL_din = dL_dout.copy()
        dL_din[self.last_input <= 0] = 0
        return dL_din

class FlattenLayer:
    def __init__(self):
        """Flatten layer to convert from conv to dense"""
        self.last_shape = None
    
    def forward(self, X):
        """Forward pass of flatten"""
        self.last_shape = X.shape
        if X.ndim == 4:  # Batch
            return X.reshape(X.shape[0], -1)
        else:  # Single image
            return X.reshape(-1)
    
    def backward(self, dL_dout):
        """Backward pass of flatten"""
        return dL_dout.reshape(self.last_shape)

class DenseLayer:
    def __init__(self, input_size, output_size):
        """Fully connected layer"""
        self.weights = np.random.randn(input_size, output_size) * np.sqrt(2.0 / input_size)
        self.biases = np.zeros(output_size)
        self.last_input = None
    
    def forward(self, X):
        """Forward pass of dense layer"""
        self.last_input = X.copy()
        return np.dot(X, self.weights) + self.biases
    
    def backward(self, dL_dout, learning_rate=0.01):
        """Backward pass of dense layer"""
        X = self.last_input
        
        # Gradients
        dL_dweights = np.dot(X.T, dL_dout)
        dL_dbiases = np.sum(dL_dout, axis=0)
        dL_din = np.dot(dL_dout, self.weights.T)
        
        # Update parameters
        batch_size = X.shape[0] if X.ndim > 1 else 1
        self.weights -= learning_rate * dL_dweights / batch_size
        self.biases -= learning_rate * dL_dbiases / batch_size
        
        return dL_din

class SimpleCNNFromScratch:
    def __init__(self, input_shape=(1, 28, 28), num_classes=10):
        """
        Simple CNN implemented from scratch
        
        Architecture:
        Conv(1->8, 5x5) -> ReLU -> MaxPool(2x2) -> 
        Conv(8->16, 5x5) -> ReLU -> MaxPool(2x2) -> 
        Flatten -> Dense(64) -> ReLU -> Dense(10)
        """
        self.input_shape = input_shape
        self.num_classes = num_classes
        
        # Build layers
        self.conv1 = ConvolutionLayer(num_filters=8, filter_size=5, padding=2)
        self.relu1 = ReLULayer()
        self.pool1 = MaxPoolingLayer(pool_size=2, stride=2)
        
        self.conv2 = ConvolutionLayer(num_filters=16, filter_size=5, padding=2)
        self.relu2 = ReLULayer()
        self.pool2 = MaxPoolingLayer(pool_size=2, stride=2)
        
        self.flatten = FlattenLayer()
        
        # Calculate dense layer input size
        # After 2 pooling operations: 28 -> 14 -> 7
        dense_input_size = 16 * 7 * 7  # 784
        self.dense1 = DenseLayer(dense_input_size, 64)
        self.relu3 = ReLULayer()
        self.dense2 = DenseLayer(64, num_classes)
        
        self.layers = [
            self.conv1, self.relu1, self.pool1,
            self.conv2, self.relu2, self.pool2,
            self.flatten, self.dense1, self.relu3, self.dense2
        ]
    
    def forward(self, X):
        """Forward pass through the network"""
        output = X
        for layer in self.layers:
            output = layer.forward(output)
        return output
    
    def backward(self, dL_dout, learning_rate=0.01):
        """Backward pass through the network"""
        gradient = dL_dout
        
        # Iterate through layers in reverse order
        for layer in reversed(self.layers):
            if hasattr(layer, 'backward'):
                if isinstance(layer, (ConvolutionLayer, DenseLayer)):
                    gradient = layer.backward(gradient, learning_rate)
                else:
                    gradient = layer.backward(gradient)
    
    def predict(self, X):
        """Make predictions"""
        logits = self.forward(X)
        if logits.ndim == 1:
            return np.argmax(logits)
        else:
            return np.argmax(logits, axis=1)

def softmax(x):
    """Stable softmax implementation"""
    if x.ndim == 1:
        exp_x = np.exp(x - np.max(x))
        return exp_x / np.sum(exp_x)
    else:
        exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=1, keepdims=True)

def cross_entropy_loss(predictions, targets):
    """Cross entropy loss with gradient"""
    if predictions.ndim == 1:
        predictions = predictions[np.newaxis, :]
        targets = np.array([targets])
        single_sample = True
    else:
        single_sample = False
    
    batch_size = predictions.shape[0]
    
    # Apply softmax
    probs = softmax(predictions)
    
    # Compute loss
    loss = 0
    for i in range(batch_size):
        loss -= np.log(probs[i, targets[i]] + 1e-15)  # Add small epsilon for numerical stability
    loss /= batch_size
    
    # Compute gradient
    dL_dpreds = probs.copy()
    for i in range(batch_size):
        dL_dpreds[i, targets[i]] -= 1
    dL_dpreds /= batch_size
    
    if single_sample:
        dL_dpreds = dL_dpreds.squeeze(0)
    
    return loss, dL_dpreds

def load_mnist_subset(num_samples=1000):
    """Load a subset of MNIST for testing"""
    print("Loading MNIST dataset...")
    
    # Load MNIST
    mnist = fetch_openml('mnist_784', version=1, as_frame=False)
    X, y = mnist.data, mnist.target
    
    # Convert to proper format
    X = X.astype(np.float32) / 255.0  # Normalize to [0, 1]
    y = LabelEncoder().fit_transform(y).astype(np.int32)
    
    # Reshape to image format
    X = X.reshape(-1, 1, 28, 28)
    
    # Take subset
    indices = np.random.choice(len(X), num_samples, replace=False)
    X_subset = X[indices]
    y_subset = y[indices]
    
    # Split into train/test
    split_idx = int(0.8 * num_samples)
    X_train, X_test = X_subset[:split_idx], X_subset[split_idx:]
    y_train, y_test = y_subset[:split_idx], y_subset[split_idx:]
    
    return X_train, y_train, X_test, y_test

def train_cnn_from_scratch(model, X_train, y_train, X_test, y_test, 
                          epochs=10, learning_rate=0.01, batch_size=32):
    """Train the CNN from scratch"""
    
    n_samples = len(X_train)
    n_batches = n_samples // batch_size
    
    train_losses = []
    train_accuracies = []
    test_accuracies = []
    
    print(f"Training CNN from scratch...")
    print(f"Samples: {n_samples}, Batches: {n_batches}, Epochs: {epochs}")
    print("=" * 60)
    
    for epoch in range(epochs):
        start_time = time.time()
        epoch_loss = 0
        correct_predictions = 0
        
        # Shuffle training data
        indices = np.random.permutation(n_samples)
        X_train_shuffled = X_train[indices]
        y_train_shuffled = y_train[indices]
        
        # Mini-batch training
        for batch in range(n_batches):
            start_idx = batch * batch_size
            end_idx = start_idx + batch_size
            
            X_batch = X_train_shuffled[start_idx:end_idx]
            y_batch = y_train_shuffled[start_idx:end_idx]
            
            # Forward pass
            predictions = model.forward(X_batch)
            
            # Compute loss and gradients
            loss, dL_dpreds = cross_entropy_loss(predictions, y_batch)
            epoch_loss += loss
            
            # Backward pass
            model.backward(dL_dpreds, learning_rate)
            
            # Calculate accuracy
            predicted_labels = np.argmax(predictions, axis=1)
            correct_predictions += np.sum(predicted_labels == y_batch)
            
            # Print progress
            if batch % 10 == 0:
                print(f"Epoch {epoch+1}/{epochs}, Batch {batch}/{n_batches}, Loss: {loss:.4f}")
        
        # Calculate metrics
        avg_loss = epoch_loss / n_batches
        train_accuracy = 100.0 * correct_predictions / (n_batches * batch_size)
        
        # Test accuracy
        test_accuracy = evaluate_model(model, X_test, y_test)
        
        # Store metrics
        train_losses.append(avg_loss)
        train_accuracies.append(train_accuracy)
        test_accuracies.append(test_accuracy)
        
        # Print epoch results
        epoch_time = time.time() - start_time
        print(f"Epoch {epoch+1}/{epochs} ({epoch_time:.1f}s):")
        print(f"  Train Loss: {avg_loss:.4f}, Train Acc: {train_accuracy:.2f}%")
        print(f"  Test Acc: {test_accuracy:.2f}%")
        print("-" * 60)
    
    return {
        'train_losses': train_losses,
        'train_accuracies': train_accuracies,
        'test_accuracies': test_accuracies
    }

def evaluate_model(model, X_test, y_test, batch_size=32):
    """Evaluate model accuracy"""
    correct = 0
    total = len(X_test)
    
    n_batches = (total + batch_size - 1) // batch_size
    
    for batch in range(n_batches):
        start_idx = batch * batch_size
        end_idx = min(start_idx + batch_size, total)
        
        X_batch = X_test[start_idx:end_idx]
        y_batch = y_test[start_idx:end_idx]
        
        predictions = model.forward(X_batch)
        predicted_labels = np.argmax(predictions, axis=1)
        correct += np.sum(predicted_labels == y_batch)
    
    return 100.0 * correct / total

def visualize_filters(model, layer_name='conv1'):
    """Visualize learned filters"""
    if layer_name == 'conv1':
        filters = model.conv1.filters
        title = "First Convolutional Layer Filters"
    elif layer_name == 'conv2':
        filters = model.conv2.filters
        title = "Second Convolutional Layer Filters"
    else:
        print(f"Unknown layer: {layer_name}")
        return
    
    num_filters = filters.shape[0]
    cols = min(8, num_filters)
    rows = (num_filters + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(12, 3*rows))
    fig.suptitle(title, fontsize=16)
    
    if rows == 1:
        axes = axes.reshape(1, -1)
    
    for i in range(num_filters):
        row = i // cols
        col = i % cols
        
        if row < rows and col < cols:
            axes[row, col].imshow(filters[i], cmap='gray')
            axes[row, col].set_title(f'Filter {i+1}')
            axes[row, col].axis('off')
    
    # Hide unused subplots
    for i in range(num_filters, rows * cols):
        row = i // cols
        col = i % cols
        axes[row, col].axis('off')
    
    plt.tight_layout()
    plt.show()

def test_convolution_operation():
    """Test convolution implementation with known inputs"""
    print("Testing convolution operation...")
    
    # Create simple test input
    X = np.array([[[
        [1, 2, 3, 4],
        [5, 6, 7, 8],
        [9, 10, 11, 12],
        [13, 14, 15, 16]
    ]]]).astype(np.float32)
    
    # Create simple filter (edge detector)
    conv_layer = ConvolutionLayer(num_filters=2, filter_size=3, padding=1)
    conv_layer.filters[0] = np.array([
        [-1, -1, -1],
        [0, 0, 0],
        [1, 1, 1]
    ])  # Horizontal edge detector
    
    conv_layer.filters[1] = np.array([
        [-1, 0, 1],
        [-1, 0, 1],
        [-1, 0, 1]
    ])  # Vertical edge detector
    
    conv_layer.biases = np.array([0, 0])
    
    # Forward pass
    output = conv_layer.forward(X)
    
    print(f"Input shape: {X.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Filter 1 (horizontal edges):\n{output[0, 0]}")
    print(f"Filter 2 (vertical edges):\n{output[0, 1]}")

def compare_with_pytorch():
    """Compare our implementation with PyTorch"""
    print("\nComparing with PyTorch implementation...")
    
    try:
        import torch
        import torch.nn as nn
        
        # Create PyTorch model
        pytorch_model = nn.Sequential(
            nn.Conv2d(1, 8, 5, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(8, 16, 5, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(16*7*7, 64),
            nn.ReLU(),
            nn.Linear(64, 10)
        )
        
        # Count parameters
        pytorch_params = sum(p.numel() for p in pytorch_model.parameters())
        
        # Our model parameters (approximate)
        our_params = (
            8 * 5 * 5 + 8 +  # Conv1
            16 * 8 * 5 * 5 + 16 +  # Conv2
            784 * 64 + 64 +  # Dense1
            64 * 10 + 10  # Dense2
        )
        
        print(f"PyTorch model parameters: {pytorch_params:,}")
        print(f"Our model parameters: {our_params:,}")
        print(f"Difference: {abs(pytorch_params - our_params):,}")
        
    except ImportError:
        print("PyTorch not available for comparison")

def plot_training_history(history):
    """Plot training history"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    epochs = range(1, len(history['train_losses']) + 1)
    
    # Plot loss
    ax1.plot(epochs, history['train_losses'], 'b-', label='Training Loss')
    ax1.set_title('Training Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Cross Entropy Loss')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # Plot accuracy
    ax2.plot(epochs, history['train_accuracies'], 'g-', label='Training Accuracy')
    ax2.plot(epochs, history['test_accuracies'], 'r-', label='Test Accuracy')
    ax2.set_title('Model Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    plt.tight_layout()
    plt.show()

def main():
    """Main function to run CNN from scratch project"""
    
    print("🔧 CNN from Scratch - Deep Understanding")
    print("=" * 60)
    
    # Test convolution operation
    test_convolution_operation()
    
    # Load data
    print("\n📊 Loading MNIST subset...")
    X_train, y_train, X_test, y_test = load_mnist_subset(num_samples=2000)
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    
    # Create model
    print("\n🏗️ Creating CNN from scratch...")
    model = SimpleCNNFromScratch(input_shape=(1, 28, 28), num_classes=10)
    
    # Count parameters manually
    total_params = (
        model.conv1.filters.size + model.conv1.biases.size +
        model.conv2.filters.size + model.conv2.biases.size +
        model.dense1.weights.size + model.dense1.biases.size +
        model.dense2.weights.size + model.dense2.biases.size
    )
    print(f"Total parameters: {total_params:,}")
    
    # Train model
    print("\n🎯 Training the model...")
    history = train_cnn_from_scratch(
        model, X_train, y_train, X_test, y_test,
        epochs=15, learning_rate=0.001, batch_size=16
    )
    
    # Plot training history
    print("\n📈 Plotting training history...")
    plot_training_history(history)
    
    # Final evaluation
    print("\n🔍 Final evaluation...")
    final_accuracy = evaluate_model(model, X_test, y_test)
    print(f"Final Test Accuracy: {final_accuracy:.2f}%")
    
    # Visualize learned filters
    print("\n🎨 Visualizing learned filters...")
    visualize_filters(model, 'conv1')
    visualize_filters(model, 'conv2')
    
    # Compare with PyTorch
    compare_with_pytorch()
    
    print("\n✅ CNN from scratch implementation complete!")
    print("\nKey insights:")
    print("- Convolution applies filters to detect features")
    print("- Pooling reduces spatial dimensions")
    print("- Backpropagation updates filters to minimize loss")
    print("- Manual implementation helps understand the math")

if __name__ == "__main__":
    main()