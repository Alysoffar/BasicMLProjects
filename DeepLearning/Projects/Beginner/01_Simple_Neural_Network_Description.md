# 🔰 Simple Neural Network from Scratch

## 📋 Project Overview

**Difficulty:** Beginner  
**Time:** 3-4 hours  
**Goal:** Build and understand a basic neural network using only NumPy  
**Files:** `01_simple_neural_network.py`

This project implements a complete neural network from scratch using only NumPy. You'll learn the fundamental concepts of forward propagation, backpropagation, and gradient descent without relying on deep learning frameworks.

## 🎯 Learning Objectives

- Understand the mathematical foundations of neural networks
- Implement forward and backward propagation manually
- Learn about different activation functions and their properties
- Explore how network architecture affects learning
- Visualize decision boundaries and training dynamics

## 📊 Datasets

We'll work with several 2D datasets to visualize learning:

- **Linear separable data**: Basic classification
- **Circular data**: Non-linear boundaries
- **Moon-shaped data**: Complex decision boundaries
- **XOR problem**: Classic non-linear problem

## 🚀 How to Run

```bash
# Navigate to the project directory
cd DeepLearning/Projects/Beginner

# Run the neural network implementation
python 01_simple_neural_network.py
```

## 📁 Project Structure

```
01_simple_neural_network.py    # Main implementation
01_Simple_Neural_Network.md    # This documentation
```

## 🔑 Key Concepts Explained

### 1. **Forward Propagation**

The process of computing predictions:

```math
z^{(1)} = W^{(1)}x + b^{(1)}
a^{(1)} = σ(z^{(1)})
z^{(2)} = W^{(2)}a^{(1)} + b^{(2)}
ŷ = a^{(2)} = σ(z^{(2)})
```

### 2. **Backpropagation**

Computing gradients for parameter updates:

```math
\frac{∂L}{∂W^{(2)}} = \frac{∂L}{∂a^{(2)}} \cdot \frac{∂a^{(2)}}{∂z^{(2)}} \cdot \frac{∂z^{(2)}}{∂W^{(2)}}
```

### 3. **Activation Functions**

- **ReLU**: `f(x) = max(0, x)` - Most commonly used
- **Sigmoid**: `f(x) = 1/(1 + e^(-x))` - Smooth, bounded
- **Tanh**: `f(x) = tanh(x)` - Zero-centered

### 4. **Loss Function**

Mean Squared Error for regression:

```math
L = \frac{1}{n} \sum_{i=1}^{n} (y_i - ŷ_i)^2
```

## 📊 What You'll See

When you run the project, you'll get:

1. **Dataset Visualizations**: 2D scatter plots of different data types
2. **Training Progress**: Loss curves showing learning over time
3. **Decision Boundaries**: How the network separates different classes
4. **Activation Comparisons**: Performance of ReLU vs Sigmoid vs Tanh
5. **Architecture Analysis**: Effect of different network sizes

## 🔬 Experiments in the Code

### 1. **Activation Function Comparison**
The code trains identical networks with different activations and compares:
- Training speed (convergence rate)
- Final accuracy
- Decision boundary shape

### 2. **Architecture Exploration**
Tests different network architectures:
- `[5]` - Single hidden layer with 5 neurons
- `[10]` - Wider single layer
- `[5, 5]` - Two hidden layers
- `[10, 5]` - Decreasing layer sizes
- `[5, 10, 5]` - Deeper network

### 3. **Dataset Challenges**
Four different datasets test various capabilities:
- **Linear**: Should be easy for any architecture
- **Circles**: Tests non-linear learning
- **Moons**: Complex curved boundaries
- **XOR**: Classic non-linear problem

## 📈 Expected Results

- **Linear Dataset**: ~95%+ accuracy, simple boundary
- **Circles Dataset**: ~90%+ accuracy, circular boundary
- **Moons Dataset**: ~85%+ accuracy, curved boundary
- **XOR Dataset**: ~80%+ accuracy, complex regions

## 🎓 What You'll Learn

1. **Mathematical Intuition**: How neural networks transform data through layers
2. **Implementation Details**: The exact steps in forward and backward passes
3. **Hyperparameter Effects**: How learning rate, architecture affect performance
4. **Activation Functions**: Why different functions work better for different problems
5. **Visualization Skills**: How to debug networks by visualizing their behavior

## 🚀 Next Steps

After mastering this project:

1. **Add more activation functions** (Leaky ReLU, Swish, etc.)
2. **Implement different optimizers** (Adam, RMSprop)
3. **Try regularization techniques** (L1, L2, dropout)
4. **Experiment with initialization** (Xavier, He, etc.)
5. **Move to frameworks** (PyTorch, TensorFlow)

## 🔧 Troubleshooting

### Common Issues:

1. **Exploding Gradients**: Reduce learning rate if loss becomes NaN
2. **Vanishing Gradients**: Try different initialization or activation functions
3. **Poor Convergence**: Increase network size or training epochs
4. **Overfitting**: Add regularization or reduce network complexity

### Performance Tips:

1. **Standardize Data**: Always normalize input features
2. **Monitor Loss**: Stop training if loss stops decreasing
3. **Try Different Seeds**: Some random initializations work better
4. **Visualize Often**: Use plots to understand what's happening

## 📝 Code Highlights

### Class Structure
```python
class SimpleNeuralNetwork:
    def __init__(self, input_size, hidden_sizes, output_size, activation='relu')
    def forward_propagation(self, X)
    def backward_propagation(self, X, y, learning_rate)
    def train(self, X, y, epochs, learning_rate, verbose)
    def predict(self, X)
```

### Key Functions
- `generate_datasets()` - Creates various 2D datasets
- `plot_decision_boundary()` - Visualizes learned boundaries
- `compare_activations()` - Tests different activation functions
- `experiment_with_architecture()` - Tries different network sizes

---

**🎯 Success Criteria**: Understand how each line of code contributes to learning and achieve >80% accuracy on all datasets!