#!/usr/bin/env python3
"""
Simple Neural Network Implementation from Scratch
=================================================

A complete neural network implementation using only NumPy to understand
the fundamental concepts of forward propagation, backpropagation, and
gradient descent.

Author: AI Learning Project
Date: 2025
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification, make_circles, make_moons
from sklearn.preprocessing import StandardScaler
import seaborn as sns

# Set random seed for reproducibility
np.random.seed(42)

class SimpleNeuralNetwork:
    def __init__(self, input_size, hidden_sizes, output_size, activation='relu'):
        """
        Initialize a simple neural network
        
        Args:
            input_size: Number of input features
            hidden_sizes: List of hidden layer sizes
            output_size: Number of output neurons
            activation: Activation function ('relu', 'tanh', 'sigmoid')
        """
        self.input_size = input_size
        self.hidden_sizes = hidden_sizes
        self.output_size = output_size
        self.activation = activation
        
        # Initialize network architecture
        layer_sizes = [input_size] + hidden_sizes + [output_size]
        self.layer_sizes = layer_sizes
        
        # Initialize weights and biases
        self.weights = []
        self.biases = []
        
        for i in range(len(layer_sizes) - 1):
            # Xavier/Glorot initialization
            weight = np.random.randn(layer_sizes[i], layer_sizes[i + 1]) * np.sqrt(2.0 / layer_sizes[i])
            bias = np.zeros((1, layer_sizes[i + 1]))
            
            self.weights.append(weight)
            self.biases.append(bias)
        
        # Store activations and gradients for training
        self.activations = []
        self.z_values = []
    
    def activation_function(self, z, derivative=False):
        """Apply activation function"""
        if self.activation == 'relu':
            if derivative:
                return (z > 0).astype(float)
            return np.maximum(0, z)
        
        elif self.activation == 'tanh':
            if derivative:
                return 1 - np.tanh(z) ** 2
            return np.tanh(z)
        
        elif self.activation == 'sigmoid':
            sigmoid = 1 / (1 + np.exp(-np.clip(z, -500, 500)))  # Clip for numerical stability
            if derivative:
                return sigmoid * (1 - sigmoid)
            return sigmoid
        
        else:
            raise ValueError(f"Unknown activation function: {self.activation}")
    
    def forward_propagation(self, X):
        """
        Forward propagation through the network
        
        Args:
            X: Input data (batch_size, input_size)
        
        Returns:
            Output of the network
        """
        self.activations = [X]
        self.z_values = []
        
        current_input = X
        
        # Forward through hidden layers
        for i in range(len(self.weights) - 1):
            z = np.dot(current_input, self.weights[i]) + self.biases[i]
            activation = self.activation_function(z)
            
            self.z_values.append(z)
            self.activations.append(activation)
            current_input = activation
        
        # Output layer (no activation for regression, or you can add softmax for classification)
        z_output = np.dot(current_input, self.weights[-1]) + self.biases[-1]
        output = z_output  # Linear output
        
        self.z_values.append(z_output)
        self.activations.append(output)
        
        return output
    
    def backward_propagation(self, X, y, learning_rate=0.01):
        """
        Backward propagation and parameter updates
        
        Args:
            X: Input data
            y: True labels
            learning_rate: Learning rate for gradient descent
        """
        m = X.shape[0]  # Number of samples
        
        # Calculate output layer error (assuming MSE loss)
        output_error = self.activations[-1] - y
        
        # Initialize gradients
        weight_gradients = []
        bias_gradients = []
        
        # Backpropagate through the network
        error = output_error
        
        for i in range(len(self.weights) - 1, -1, -1):
            # Calculate gradients
            weight_grad = np.dot(self.activations[i].T, error) / m
            bias_grad = np.mean(error, axis=0, keepdims=True)
            
            weight_gradients.insert(0, weight_grad)
            bias_gradients.insert(0, bias_grad)
            
            # Calculate error for previous layer (if not input layer)
            if i > 0:
                error = np.dot(error, self.weights[i].T)
                error *= self.activation_function(self.z_values[i-1], derivative=True)
        
        # Update weights and biases
        for i in range(len(self.weights)):
            self.weights[i] -= learning_rate * weight_gradients[i]
            self.biases[i] -= learning_rate * bias_gradients[i]
    
    def train(self, X, y, epochs=1000, learning_rate=0.01, verbose=True):
        """
        Train the neural network
        
        Args:
            X: Training data
            y: Training labels
            epochs: Number of training epochs
            learning_rate: Learning rate
            verbose: Whether to print progress
        
        Returns:
            Dictionary with training history
        """
        history = {
            'loss': [],
            'accuracy': []
        }
        
        for epoch in range(epochs):
            # Forward propagation
            predictions = self.forward_propagation(X)
            
            # Calculate loss (MSE)
            loss = np.mean((predictions - y) ** 2)
            history['loss'].append(loss)
            
            # Calculate accuracy (for classification)
            if y.shape[1] == 1:  # Binary classification
                pred_labels = (predictions > 0.5).astype(int)
            else:  # Multi-class classification
                pred_labels = np.argmax(predictions, axis=1)
                y_labels = np.argmax(y, axis=1)
            
            # Backward propagation
            self.backward_propagation(X, y, learning_rate)
            
            # Print progress
            if verbose and epoch % 100 == 0:
                print(f"Epoch {epoch}, Loss: {loss:.4f}")
        
        return history
    
    def predict(self, X):
        """Make predictions on new data"""
        return self.forward_propagation(X)

def generate_datasets():
    """Generate different types of datasets for testing"""
    datasets = {}
    
    # 1. Linear dataset
    X_linear, y_linear = make_classification(
        n_samples=1000, n_features=2, n_redundant=0, n_informative=2,
        n_clusters_per_class=1, random_state=42
    )
    datasets['linear'] = (X_linear, y_linear.reshape(-1, 1))
    
    # 2. Circular dataset
    X_circles, y_circles = make_circles(n_samples=1000, noise=0.1, factor=0.3, random_state=42)
    datasets['circles'] = (X_circles, y_circles.reshape(-1, 1))
    
    # 3. Moons dataset
    X_moons, y_moons = make_moons(n_samples=1000, noise=0.1, random_state=42)
    datasets['moons'] = (X_moons, y_moons.reshape(-1, 1))
    
    # 4. XOR-like dataset
    X_xor = np.random.randn(1000, 2)
    y_xor = ((X_xor[:, 0] > 0) ^ (X_xor[:, 1] > 0)).astype(int)
    datasets['xor'] = (X_xor, y_xor.reshape(-1, 1))
    
    return datasets

def plot_dataset(X, y, title="Dataset"):
    """Plot 2D dataset"""
    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(X[:, 0], X[:, 1], c=y.ravel(), cmap='viridis', alpha=0.7)
    plt.colorbar(scatter)
    plt.title(title)
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.grid(True, alpha=0.3)
    plt.show()

def plot_decision_boundary(model, X, y, title="Decision Boundary"):
    """Plot decision boundary for 2D classification"""
    plt.figure(figsize=(10, 8))
    
    # Create a mesh
    h = 0.02
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))
    
    # Make predictions on the mesh
    mesh_points = np.c_[xx.ravel(), yy.ravel()]
    Z = model.predict(mesh_points)
    Z = Z.reshape(xx.shape)
    
    # Plot decision boundary
    plt.contourf(xx, yy, Z, levels=50, alpha=0.8, cmap='RdYlBu')
    
    # Plot data points
    scatter = plt.scatter(X[:, 0], X[:, 1], c=y.ravel(), cmap='RdYlBu', edgecolors='black')
    plt.colorbar(scatter)
    plt.title(title)
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.show()

def plot_training_history(history, title="Training History"):
    """Plot training loss over epochs"""
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(history['loss'])
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Mean Squared Error')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.plot(np.log10(history['loss']))
    plt.title('Training Loss (Log Scale)')
    plt.xlabel('Epoch')
    plt.ylabel('Log10(MSE)')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def compare_activations(X, y, dataset_name):
    """Compare different activation functions"""
    activations = ['relu', 'tanh', 'sigmoid']
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle(f'Activation Function Comparison - {dataset_name.title()} Dataset', fontsize=16)
    
    for i, activation in enumerate(activations):
        # Train model
        model = SimpleNeuralNetwork(
            input_size=2,
            hidden_sizes=[10, 10],
            output_size=1,
            activation=activation
        )
        
        history = model.train(X, y, epochs=500, learning_rate=0.1, verbose=False)
        
        # Plot training loss
        axes[0, i].plot(history['loss'])
        axes[0, i].set_title(f'{activation.upper()} - Training Loss')
        axes[0, i].set_xlabel('Epoch')
        axes[0, i].set_ylabel('Loss')
        axes[0, i].grid(True, alpha=0.3)
        
        # Plot decision boundary
        h = 0.02
        x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
        y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
        xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                             np.arange(y_min, y_max, h))
        
        mesh_points = np.c_[xx.ravel(), yy.ravel()]
        Z = model.predict(mesh_points)
        Z = Z.reshape(xx.shape)
        
        axes[1, i].contourf(xx, yy, Z, levels=50, alpha=0.8, cmap='RdYlBu')
        scatter = axes[1, i].scatter(X[:, 0], X[:, 1], c=y.ravel(), cmap='RdYlBu', edgecolors='black')
        axes[1, i].set_title(f'{activation.upper()} - Decision Boundary')
        axes[1, i].set_xlabel('Feature 1')
        axes[1, i].set_ylabel('Feature 2')
    
    plt.tight_layout()
    plt.show()

def experiment_with_architecture(X, y, dataset_name):
    """Experiment with different network architectures"""
    architectures = [
        [5],           # Single hidden layer
        [10],          # Wider single layer
        [5, 5],        # Two hidden layers
        [10, 5],       # Decreasing size
        [5, 10, 5]     # Deeper network
    ]
    
    results = []
    
    print(f"\nArchitecture Comparison - {dataset_name.title()} Dataset")
    print("=" * 50)
    
    for arch in architectures:
        model = SimpleNeuralNetwork(
            input_size=2,
            hidden_sizes=arch,
            output_size=1,
            activation='relu'
        )
        
        history = model.train(X, y, epochs=500, learning_rate=0.1, verbose=False)
        final_loss = history['loss'][-1]
        
        # Count parameters
        total_params = sum(w.size for w in model.weights) + sum(b.size for b in model.biases)
        
        results.append({
            'architecture': arch,
            'final_loss': final_loss,
            'parameters': total_params
        })
        
        print(f"Architecture {arch}: Loss = {final_loss:.4f}, Parameters = {total_params}")
    
    return results

def main():
    """Main function to demonstrate neural network capabilities"""
    print("🧠 Simple Neural Network from Scratch")
    print("=" * 40)
    
    # Generate datasets
    print("\n📊 Generating datasets...")
    datasets = generate_datasets()
    
    # Demonstrate on each dataset
    for name, (X, y) in datasets.items():
        print(f"\n🔍 Working with {name.title()} dataset...")
        
        # Standardize features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Plot original dataset
        plot_dataset(X_scaled, y, f"{name.title()} Dataset")
        
        # Create and train neural network
        model = SimpleNeuralNetwork(
            input_size=2,
            hidden_sizes=[10, 10],
            output_size=1,
            activation='relu'
        )
        
        print(f"Training neural network...")
        history = model.train(X_scaled, y, epochs=1000, learning_rate=0.1, verbose=True)
        
        # Plot results
        plot_training_history(history, f"{name.title()} - Training History")
        plot_decision_boundary(model, X_scaled, y, f"{name.title()} - Decision Boundary")
        
        # Compare activation functions
        print(f"Comparing activation functions...")
        compare_activations(X_scaled, y, name)
        
        # Experiment with architectures
        print(f"Experimenting with architectures...")
        arch_results = experiment_with_architecture(X_scaled, y, name)
        
        print(f"\nCompleted experiments for {name} dataset!")
        print("-" * 40)

if __name__ == "__main__":
    main()