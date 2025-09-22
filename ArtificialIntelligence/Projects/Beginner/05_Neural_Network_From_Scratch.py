#!/usr/bin/env python3
"""
Neural Network from Scratch - Beginner AI Project

This project implements a multi-layer neural network from scratch using only NumPy,
demonstrating fundamental deep learning concepts including forward propagation,
backpropagation, and gradient descent optimization.

Author: AI Learning Assistant
Project: Beginner AI Projects Series
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import make_classification, make_circles, make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# Set style for better plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class ActivationFunctions:
    """
    Collection of activation functions and their derivatives
    """
    
    @staticmethod
    def sigmoid(x):
        """Sigmoid activation function"""
        # Clip x to prevent overflow
        x = np.clip(x, -500, 500)
        return 1 / (1 + np.exp(-x))
    
    @staticmethod
    def sigmoid_derivative(x):
        """Derivative of sigmoid function"""
        s = ActivationFunctions.sigmoid(x)
        return s * (1 - s)
    
    @staticmethod
    def relu(x):
        """ReLU activation function"""
        return np.maximum(0, x)
    
    @staticmethod
    def relu_derivative(x):
        """Derivative of ReLU function"""
        return (x > 0).astype(float)
    
    @staticmethod
    def tanh(x):
        """Tanh activation function"""
        return np.tanh(x)
    
    @staticmethod
    def tanh_derivative(x):
        """Derivative of tanh function"""
        return 1 - np.tanh(x)**2
    
    @staticmethod
    def softmax(x):
        """Softmax activation function for multi-class classification"""
        # Subtract max for numerical stability
        exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=1, keepdims=True)
    
    @staticmethod
    def linear(x):
        """Linear activation function (identity)"""
        return x
    
    @staticmethod
    def linear_derivative(x):
        """Derivative of linear function"""
        return np.ones_like(x)

class LossFunctions:
    """
    Collection of loss functions and their derivatives
    """
    
    @staticmethod
    def mean_squared_error(y_true, y_pred):
        """Mean squared error loss"""
        return np.mean((y_true - y_pred)**2)
    
    @staticmethod
    def mse_derivative(y_true, y_pred):
        """Derivative of MSE loss"""
        return 2 * (y_pred - y_true) / y_true.shape[0]
    
    @staticmethod
    def cross_entropy(y_true, y_pred):
        """Cross-entropy loss for classification"""
        # Add small epsilon to prevent log(0)
        epsilon = 1e-15
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        return -np.mean(y_true * np.log(y_pred))
    
    @staticmethod
    def cross_entropy_derivative(y_true, y_pred):
        """Derivative of cross-entropy loss"""
        return (y_pred - y_true) / y_true.shape[0]

class NeuralNetwork:
    """
    Multi-layer Neural Network implemented from scratch
    
    This class provides a complete implementation of a feedforward neural network
    with configurable architecture, activation functions, and training algorithms.
    """
    
    def __init__(self, layers, activations=None, learning_rate=0.01, 
                 regularization=None, reg_lambda=0.01, random_state=42):
        """
        Initialize neural network
        
        Parameters:
        -----------
        layers : list
            List of layer sizes [input_size, hidden1, hidden2, ..., output_size]
        activations : list
            List of activation functions for each layer
        learning_rate : float
            Learning rate for gradient descent
        regularization : str
            Type of regularization ('l1', 'l2', or None)
        reg_lambda : float
            Regularization strength
        random_state : int
            Random seed for reproducibility
        """
        
        self.layers = layers
        self.n_layers = len(layers) - 1
        self.learning_rate = learning_rate
        self.regularization = regularization
        self.reg_lambda = reg_lambda
        
        # Set random seed
        np.random.seed(random_state)
        
        # Set default activations
        if activations is None:
            activations = ['relu'] * (self.n_layers - 1) + ['sigmoid']
        self.activations = activations
        
        # Initialize weights and biases
        self.weights = {}
        self.biases = {}
        self._initialize_parameters()
        
        # Training history
        self.history = {
            'train_loss': [],
            'train_accuracy': [],
            'val_loss': [],
            'val_accuracy': []
        }
        
        # Activation function mapping
        self.activation_functions = {
            'sigmoid': (ActivationFunctions.sigmoid, ActivationFunctions.sigmoid_derivative),
            'relu': (ActivationFunctions.relu, ActivationFunctions.relu_derivative),
            'tanh': (ActivationFunctions.tanh, ActivationFunctions.tanh_derivative),
            'softmax': (ActivationFunctions.softmax, None),
            'linear': (ActivationFunctions.linear, ActivationFunctions.linear_derivative)
        }
    
    def _initialize_parameters(self):
        """Initialize weights and biases using Xavier initialization"""
        
        for i in range(self.n_layers):
            layer_idx = i + 1
            
            # Xavier/Glorot initialization
            fan_in = self.layers[i]
            fan_out = self.layers[i + 1]
            
            # Different initialization strategies
            if self.activations[i] == 'relu':
                # He initialization for ReLU
                std = np.sqrt(2.0 / fan_in)
            else:
                # Xavier initialization for sigmoid/tanh
                std = np.sqrt(2.0 / (fan_in + fan_out))
            
            self.weights[f'W{layer_idx}'] = np.random.normal(0, std, (fan_in, fan_out))
            self.biases[f'b{layer_idx}'] = np.zeros((1, fan_out))
    
    def _forward_propagation(self, X):
        """
        Perform forward propagation through the network
        
        Returns:
        --------
        cache : dict
            Dictionary containing intermediate values for backpropagation
        """
        
        cache = {'A0': X}
        A = X
        
        for i in range(self.n_layers):
            layer_idx = i + 1
            A_prev = A
            
            # Linear transformation
            Z = np.dot(A_prev, self.weights[f'W{layer_idx}']) + self.biases[f'b{layer_idx}']
            
            # Activation function
            activation_name = self.activations[i]
            activation_func, _ = self.activation_functions[activation_name]
            A = activation_func(Z)
            
            # Store values for backpropagation
            cache[f'Z{layer_idx}'] = Z
            cache[f'A{layer_idx}'] = A
        
        return cache
    
    def _backward_propagation(self, cache, y_true):
        """
        Perform backward propagation to compute gradients
        
        Parameters:
        -----------
        cache : dict
            Forward propagation cache
        y_true : ndarray
            True labels
        
        Returns:
        --------
        gradients : dict
            Dictionary containing gradients for weights and biases
        """
        
        gradients = {}
        m = y_true.shape[0]
        
        # Output layer error
        A_final = cache[f'A{self.n_layers}']
        
        # For softmax + cross-entropy, derivative simplifies
        if self.activations[-1] == 'softmax':
            dZ = A_final - y_true
        else:
            # General case
            loss_derivative = LossFunctions.cross_entropy_derivative
            if self.activations[-1] == 'sigmoid':
                dZ = loss_derivative(y_true, A_final)
            else:
                activation_func, activation_derivative = self.activation_functions[self.activations[-1]]
                dZ = loss_derivative(y_true, A_final) * activation_derivative(cache[f'Z{self.n_layers}'])
        
        # Backpropagate through all layers
        for i in reversed(range(self.n_layers)):
            layer_idx = i + 1
            
            # Current layer gradients
            A_prev = cache[f'A{i}']
            
            # Weight gradients
            gradients[f'dW{layer_idx}'] = np.dot(A_prev.T, dZ) / m
            
            # Add regularization
            if self.regularization == 'l2':
                gradients[f'dW{layer_idx}'] += self.reg_lambda * self.weights[f'W{layer_idx}']
            elif self.regularization == 'l1':
                gradients[f'dW{layer_idx}'] += self.reg_lambda * np.sign(self.weights[f'W{layer_idx}'])
            
            # Bias gradients
            gradients[f'db{layer_idx}'] = np.sum(dZ, axis=0, keepdims=True) / m
            
            # Prepare for next layer (if not the first layer)
            if i > 0:
                # Compute dA for previous layer
                dA_prev = np.dot(dZ, self.weights[f'W{layer_idx}'].T)
                
                # Apply activation derivative
                activation_name = self.activations[i-1]
                _, activation_derivative = self.activation_functions[activation_name]
                
                if activation_derivative is not None:
                    dZ = dA_prev * activation_derivative(cache[f'Z{i}'])
                else:
                    dZ = dA_prev
        
        return gradients
    
    def _update_parameters(self, gradients):
        """Update network parameters using gradients"""
        
        for i in range(self.n_layers):
            layer_idx = i + 1
            
            self.weights[f'W{layer_idx}'] -= self.learning_rate * gradients[f'dW{layer_idx}']
            self.biases[f'b{layer_idx}'] -= self.learning_rate * gradients[f'db{layer_idx}']
    
    def _compute_loss(self, y_true, y_pred):
        """Compute loss with regularization"""
        
        # Base loss
        if self.activations[-1] == 'softmax':
            loss = LossFunctions.cross_entropy(y_true, y_pred)
        else:
            loss = LossFunctions.mean_squared_error(y_true, y_pred)
        
        # Add regularization
        if self.regularization == 'l2':
            l2_penalty = 0
            for i in range(self.n_layers):
                l2_penalty += np.sum(self.weights[f'W{i+1}']**2)
            loss += self.reg_lambda * l2_penalty / (2 * y_true.shape[0])
        
        elif self.regularization == 'l1':
            l1_penalty = 0
            for i in range(self.n_layers):
                l1_penalty += np.sum(np.abs(self.weights[f'W{i+1}']))
            loss += self.reg_lambda * l1_penalty / y_true.shape[0]
        
        return loss
    
    def predict_proba(self, X):
        """Predict class probabilities"""
        cache = self._forward_propagation(X)
        return cache[f'A{self.n_layers}']
    
    def predict(self, X):
        """Make predictions"""
        probabilities = self.predict_proba(X)
        
        if probabilities.shape[1] == 1:
            # Binary classification
            return (probabilities > 0.5).astype(int).flatten()
        else:
            # Multi-class classification
            return np.argmax(probabilities, axis=1)
    
    def fit(self, X, y, validation_data=None, epochs=100, batch_size=32, verbose=True):
        """
        Train the neural network
        
        Parameters:
        -----------
        X : ndarray
            Training features
        y : ndarray
            Training labels
        validation_data : tuple
            (X_val, y_val) for validation
        epochs : int
            Number of training epochs
        batch_size : int
            Size of mini-batches
        verbose : bool
            Whether to print training progress
        
        Returns:
        --------
        history : dict
            Training history with losses and accuracies
        """
        
        # Prepare labels
        y_train = self._prepare_labels(y)
        if validation_data:
            X_val, y_val = validation_data
            y_val = self._prepare_labels(y_val)
        
        n_samples = X.shape[0]
        n_batches = n_samples // batch_size
        
        if verbose:
            print("🤖 Training Neural Network")
            print("=" * 30)
            print(f"Architecture: {' -> '.join(map(str, self.layers))}")
            print(f"Activations: {' -> '.join(self.activations)}")
            print(f"Learning Rate: {self.learning_rate}")
            print(f"Regularization: {self.regularization}")
            print(f"Epochs: {epochs}")
            print(f"Batch Size: {batch_size}")
            print()
        
        for epoch in range(epochs):
            # Shuffle data
            indices = np.random.permutation(n_samples)
            X_shuffled = X[indices]
            y_shuffled = y_train[indices]
            
            epoch_loss = 0
            
            # Mini-batch training
            for batch in range(n_batches):
                start_idx = batch * batch_size
                end_idx = start_idx + batch_size
                
                X_batch = X_shuffled[start_idx:end_idx]
                y_batch = y_shuffled[start_idx:end_idx]
                
                # Forward propagation
                cache = self._forward_propagation(X_batch)
                y_pred = cache[f'A{self.n_layers}']
                
                # Compute loss
                batch_loss = self._compute_loss(y_batch, y_pred)
                epoch_loss += batch_loss
                
                # Backward propagation
                gradients = self._backward_propagation(cache, y_batch)
                
                # Update parameters
                self._update_parameters(gradients)
            
            # Compute training metrics
            train_predictions = self.predict_proba(X)
            train_loss = self._compute_loss(y_train, train_predictions)
            train_accuracy = self._compute_accuracy(y, self.predict(X))
            
            self.history['train_loss'].append(train_loss)
            self.history['train_accuracy'].append(train_accuracy)
            
            # Compute validation metrics
            if validation_data:
                val_predictions = self.predict_proba(X_val)
                val_loss = self._compute_loss(y_val, val_predictions)
                val_accuracy = self._compute_accuracy(y_val.argmax(axis=1) if y_val.shape[1] > 1 else y_val, 
                                                    self.predict(X_val))
                
                self.history['val_loss'].append(val_loss)
                self.history['val_accuracy'].append(val_accuracy)
            
            # Print progress
            if verbose and (epoch + 1) % (epochs // 10) == 0:
                print(f"Epoch {epoch + 1:3d}/{epochs}: "
                      f"Loss = {train_loss:.4f}, "
                      f"Acc = {train_accuracy:.3f}", end="")
                
                if validation_data:
                    print(f", Val Loss = {val_loss:.4f}, "
                          f"Val Acc = {val_accuracy:.3f}")
                else:
                    print()
        
        if verbose:
            print("\n✅ Training Complete!")
        
        return self.history
    
    def _prepare_labels(self, y):
        """Prepare labels for training (one-hot encoding if necessary)"""
        
        if len(y.shape) == 1:
            # Check if multi-class
            n_classes = len(np.unique(y))
            
            if n_classes > 2:
                # One-hot encode for multi-class
                y_encoded = np.zeros((len(y), n_classes))
                y_encoded[np.arange(len(y)), y] = 1
                return y_encoded
            else:
                # Binary classification
                return y.reshape(-1, 1)
        
        return y
    
    def _compute_accuracy(self, y_true, y_pred):
        """Compute accuracy score"""
        return np.mean(y_true == y_pred)
    
    def evaluate(self, X, y):
        """Evaluate model performance"""
        
        predictions = self.predict(X)
        probabilities = self.predict_proba(X)
        
        accuracy = accuracy_score(y, predictions)
        
        # Prepare labels for loss computation
        y_prepared = self._prepare_labels(y)
        loss = self._compute_loss(y_prepared, probabilities)
        
        return {
            'accuracy': accuracy,
            'loss': loss,
            'predictions': predictions,
            'probabilities': probabilities
        }

class NeuralNetworkVisualizer:
    """
    Visualization utilities for neural network analysis
    """
    
    @staticmethod
    def plot_learning_curves(history, title="Learning Curves"):
        """Plot training and validation learning curves"""
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        epochs = range(1, len(history['train_loss']) + 1)
        
        # Loss curves
        ax1.plot(epochs, history['train_loss'], 'b-', label='Training Loss', linewidth=2)
        if history['val_loss']:
            ax1.plot(epochs, history['val_loss'], 'r-', label='Validation Loss', linewidth=2)
        
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('Training and Validation Loss')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Accuracy curves
        ax2.plot(epochs, history['train_accuracy'], 'b-', label='Training Accuracy', linewidth=2)
        if history['val_accuracy']:
            ax2.plot(epochs, history['val_accuracy'], 'r-', label='Validation Accuracy', linewidth=2)
        
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy')
        ax2.set_title('Training and Validation Accuracy')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.suptitle(title)
        plt.tight_layout()
        plt.show()
    
    @staticmethod
    def plot_decision_boundary(network, X, y, title="Decision Boundary", resolution=100):
        """Plot decision boundary for 2D data"""
        
        if X.shape[1] != 2:
            print("Decision boundary visualization only available for 2D data")
            return
        
        # Create mesh
        x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
        y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
        
        xx, yy = np.meshgrid(np.linspace(x_min, x_max, resolution),
                           np.linspace(y_min, y_max, resolution))
        
        # Make predictions on mesh
        mesh_points = np.c_[xx.ravel(), yy.ravel()]
        Z = network.predict(mesh_points)
        Z = Z.reshape(xx.shape)
        
        # Plot
        plt.figure(figsize=(10, 8))
        plt.contourf(xx, yy, Z, alpha=0.4, cmap='RdYlBu')
        
        # Plot data points
        scatter = plt.scatter(X[:, 0], X[:, 1], c=y, cmap='RdYlBu', edgecolors='black')
        plt.colorbar(scatter)
        
        plt.xlabel('Feature 1')
        plt.ylabel('Feature 2')
        plt.title(title)
        plt.grid(True, alpha=0.3)
        plt.show()
    
    @staticmethod
    def visualize_network_weights(network, title="Network Weights"):
        """Visualize network weight matrices"""
        
        n_layers = network.n_layers
        fig, axes = plt.subplots(1, n_layers, figsize=(4 * n_layers, 4))
        
        if n_layers == 1:
            axes = [axes]
        
        for i in range(n_layers):
            layer_idx = i + 1
            weights = network.weights[f'W{layer_idx}']
            
            im = axes[i].imshow(weights, cmap='RdBu', aspect='auto')
            axes[i].set_title(f'Layer {layer_idx} Weights\n{weights.shape}')
            axes[i].set_xlabel('Output Neurons')
            axes[i].set_ylabel('Input Neurons')
            
            plt.colorbar(im, ax=axes[i])
        
        plt.suptitle(title)
        plt.tight_layout()
        plt.show()
    
    @staticmethod
    def plot_activation_functions():
        """Plot different activation functions"""
        
        x = np.linspace(-5, 5, 100)
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # Sigmoid
        y_sigmoid = ActivationFunctions.sigmoid(x)
        axes[0, 0].plot(x, y_sigmoid, 'b-', linewidth=2)
        axes[0, 0].set_title('Sigmoid')
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].set_ylabel('Output')
        
        # ReLU
        y_relu = ActivationFunctions.relu(x)
        axes[0, 1].plot(x, y_relu, 'r-', linewidth=2)
        axes[0, 1].set_title('ReLU')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Tanh
        y_tanh = ActivationFunctions.tanh(x)
        axes[1, 0].plot(x, y_tanh, 'g-', linewidth=2)
        axes[1, 0].set_title('Tanh')
        axes[1, 0].grid(True, alpha=0.3)
        axes[1, 0].set_xlabel('Input')
        axes[1, 0].set_ylabel('Output')
        
        # Linear
        y_linear = ActivationFunctions.linear(x)
        axes[1, 1].plot(x, y_linear, 'm-', linewidth=2)
        axes[1, 1].set_title('Linear')
        axes[1, 1].grid(True, alpha=0.3)
        axes[1, 1].set_xlabel('Input')
        
        plt.suptitle('Activation Functions')
        plt.tight_layout()
        plt.show()

def generate_datasets():
    """Generate various datasets for testing"""
    
    datasets = {}
    
    # 1. Linearly separable data
    X1, y1 = make_classification(n_samples=1000, n_features=2, n_redundant=0, 
                                n_informative=2, n_clusters_per_class=1, 
                                random_state=42)
    datasets['linear'] = (X1, y1)
    
    # 2. Circles dataset
    X2, y2 = make_circles(n_samples=1000, noise=0.1, factor=0.5, random_state=42)
    datasets['circles'] = (X2, y2)
    
    # 3. Moons dataset
    X3, y3 = make_moons(n_samples=1000, noise=0.1, random_state=42)
    datasets['moons'] = (X3, y3)
    
    # 4. Multi-class spiral
    X4, y4 = generate_spiral_data(n_samples=300, n_classes=3)
    datasets['spiral'] = (X4, y4)
    
    return datasets

def generate_spiral_data(n_samples=300, n_classes=3):
    """Generate spiral dataset"""
    
    X = np.zeros((n_samples * n_classes, 2))
    y = np.zeros(n_samples * n_classes, dtype='uint8')
    
    for class_idx in range(n_classes):
        ix = range(n_samples * class_idx, n_samples * (class_idx + 1))
        r = np.linspace(0.0, 1, n_samples)
        t = np.linspace(class_idx * 4, (class_idx + 1) * 4, n_samples) + np.random.randn(n_samples) * 0.2
        
        X[ix] = np.c_[r * np.sin(t), r * np.cos(t)]
        y[ix] = class_idx
    
    return X, y

def compare_architectures():
    """Compare different network architectures"""
    
    print("🔬 Architecture Comparison Experiment")
    print("=" * 40)
    
    # Generate test data
    X, y = make_moons(n_samples=1000, noise=0.1, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Different architectures to test
    architectures = {
        'Shallow': [2, 10, 1],
        'Medium': [2, 20, 10, 1],
        'Deep': [2, 30, 20, 10, 1],
        'Wide': [2, 50, 1]
    }
    
    results = {}
    
    for name, layers in architectures.items():
        print(f"\nTesting {name} Network: {' -> '.join(map(str, layers))}")
        
        # Create and train network
        network = NeuralNetwork(
            layers=layers,
            activations=['relu'] * (len(layers) - 2) + ['sigmoid'],
            learning_rate=0.01,
            regularization='l2',
            reg_lambda=0.001
        )
        
        # Train
        history = network.fit(X_train_scaled, y_train, 
                            validation_data=(X_test_scaled, y_test),
                            epochs=100, batch_size=32, verbose=False)
        
        # Evaluate
        eval_results = network.evaluate(X_test_scaled, y_test)
        results[name] = {
            'accuracy': eval_results['accuracy'],
            'final_loss': history['train_loss'][-1],
            'network': network,
            'history': history
        }
        
        print(f"Final Accuracy: {eval_results['accuracy']:.3f}")
    
    # Plot comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Accuracy comparison
    names = list(results.keys())
    accuracies = [results[name]['accuracy'] for name in names]
    
    bars1 = ax1.bar(names, accuracies, color=['blue', 'green', 'red', 'orange'], alpha=0.7)
    ax1.set_ylabel('Test Accuracy')
    ax1.set_title('Architecture Comparison - Test Accuracy')
    ax1.set_ylim(0, 1)
    
    # Add value labels
    for bar, acc in zip(bars1, accuracies):
        ax1.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                f'{acc:.3f}', ha='center', va='bottom')
    
    # Loss comparison
    losses = [results[name]['final_loss'] for name in names]
    bars2 = ax2.bar(names, losses, color=['blue', 'green', 'red', 'orange'], alpha=0.7)
    ax2.set_ylabel('Final Training Loss')
    ax2.set_title('Architecture Comparison - Final Loss')
    
    # Add value labels
    for bar, loss in zip(bars2, losses):
        ax2.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.001,
                f'{loss:.3f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.show()
    
    return results

def main():
    """Main function to run the Neural Network project"""
    
    print("🚀 Neural Network from Scratch Project")
    print("Beginner Deep Learning Implementation")
    print("=" * 45)
    
    # Show activation functions
    print("\n📊 Visualizing Activation Functions")
    NeuralNetworkVisualizer.plot_activation_functions()
    
    # Generate datasets
    print("\n📋 Generating Test Datasets...")
    datasets = generate_datasets()
    
    print(f"✅ Generated {len(datasets)} datasets:")
    for name, (X, y) in datasets.items():
        print(f"   {name}: {X.shape[0]} samples, {X.shape[1]} features, {len(np.unique(y))} classes")
    
    # Visualize datasets
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.ravel()
    
    for i, (name, (X, y)) in enumerate(datasets.items()):
        scatter = axes[i].scatter(X[:, 0], X[:, 1], c=y, cmap='RdYlBu', alpha=0.7)
        axes[i].set_title(f'{name.title()} Dataset')
        axes[i].set_xlabel('Feature 1')
        axes[i].set_ylabel('Feature 2')
        plt.colorbar(scatter, ax=axes[i])
    
    plt.suptitle('Generated Datasets for Neural Network Training')
    plt.tight_layout()
    plt.show()
    
    # Train on moons dataset
    print("\n🤖 Training Neural Network on Moons Dataset")
    print("=" * 45)
    
    X, y = datasets['moons']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"Training set: {X_train_scaled.shape}")
    print(f"Test set: {X_test_scaled.shape}")
    
    # Create neural network
    network = NeuralNetwork(
        layers=[2, 20, 10, 1],
        activations=['relu', 'relu', 'sigmoid'],
        learning_rate=0.01,
        regularization='l2',
        reg_lambda=0.001,
        random_state=42
    )
    
    print(f"\n🏗️ Network Architecture:")
    print(f"   Layers: {' -> '.join(map(str, network.layers))}")
    print(f"   Activations: {' -> '.join(network.activations)}")
    print(f"   Total parameters: {sum(w.size for w in network.weights.values()) + sum(b.size for b in network.biases.values())}")
    
    # Train the network
    history = network.fit(
        X_train_scaled, y_train,
        validation_data=(X_test_scaled, y_test),
        epochs=200,
        batch_size=32,
        verbose=True
    )
    
    # Visualize training progress
    NeuralNetworkVisualizer.plot_learning_curves(history, "Moons Dataset Training")
    
    # Evaluate performance
    print("\n📊 Final Evaluation")
    print("=" * 20)
    
    train_results = network.evaluate(X_train_scaled, y_train)
    test_results = network.evaluate(X_test_scaled, y_test)
    
    print(f"Training Accuracy: {train_results['accuracy']:.3f}")
    print(f"Test Accuracy: {test_results['accuracy']:.3f}")
    print(f"Training Loss: {train_results['loss']:.4f}")
    print(f"Test Loss: {test_results['loss']:.4f}")
    
    # Visualize decision boundary
    NeuralNetworkVisualizer.plot_decision_boundary(
        network, X_test_scaled, y_test, 
        "Neural Network Decision Boundary - Moons Dataset"
    )
    
    # Visualize network weights
    NeuralNetworkVisualizer.visualize_network_weights(network, "Trained Network Weights")
    
    # Classification report
    y_pred = network.predict(X_test_scaled)
    print(f"\n📋 Detailed Classification Report:")
    print(classification_report(y_test, y_pred))
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.show()
    
    # Architecture comparison
    arch_results = compare_architectures()
    
    # Multi-class classification example
    print("\n🎯 Multi-Class Classification Example")
    print("=" * 40)
    
    X_spiral, y_spiral = datasets['spiral']
    X_train_s, X_test_s, y_train_s, y_test_s = train_test_split(X_spiral, y_spiral, test_size=0.2, random_state=42)
    
    # Standardize
    scaler_s = StandardScaler()
    X_train_s_scaled = scaler_s.fit_transform(X_train_s)
    X_test_s_scaled = scaler_s.transform(X_test_s)
    
    # Create multi-class network
    network_mc = NeuralNetwork(
        layers=[2, 30, 20, 3],
        activations=['relu', 'relu', 'softmax'],
        learning_rate=0.01,
        regularization='l2',
        reg_lambda=0.001
    )
    
    # Train
    history_mc = network_mc.fit(
        X_train_s_scaled, y_train_s,
        validation_data=(X_test_s_scaled, y_test_s),
        epochs=150,
        batch_size=32,
        verbose=False
    )
    
    # Evaluate
    test_results_mc = network_mc.evaluate(X_test_s_scaled, y_test_s)
    print(f"Multi-class Test Accuracy: {test_results_mc['accuracy']:.3f}")
    
    # Visualize decision boundary
    NeuralNetworkVisualizer.plot_decision_boundary(
        network_mc, X_test_s_scaled, y_test_s,
        "Multi-Class Neural Network - Spiral Dataset"
    )
    
    print(f"\n🎓 Project Summary:")
    print(f"   ✅ Implemented neural network from scratch using only NumPy")
    print(f"   ✅ Built forward and backward propagation algorithms")
    print(f"   ✅ Implemented multiple activation functions and loss functions")
    print(f"   ✅ Added regularization techniques (L1, L2)")
    print(f"   ✅ Trained on multiple datasets with different complexities")
    print(f"   ✅ Achieved test accuracy: {test_results['accuracy']:.1%} (binary), {test_results_mc['accuracy']:.1%} (multi-class)")
    print(f"   ✅ Visualized learning curves, decision boundaries, and network weights")
    print(f"   ✅ Compared different network architectures")
    
    return {
        'binary_network': network,
        'multiclass_network': network_mc,
        'datasets': datasets,
        'training_history': history,
        'test_results': test_results,
        'architecture_comparison': arch_results
    }

if __name__ == "__main__":
    results = main()