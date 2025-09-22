# Key Concepts: Neurons, Layers, and Propagation

## 🧪 The Artificial Neuron

### Biological Inspiration

The artificial neuron is inspired by biological neurons in the brain:

- **Dendrites** → **Inputs**: Receive signals from other neurons
- **Cell Body** → **Processing Unit**: Sums and processes inputs
- **Axon** → **Output**: Sends signal to other neurons
- **Synapses** → **Weights**: Control signal strength

### Mathematical Model

An artificial neuron performs three main operations:

1. **Weighted Sum**: Combines inputs with their weights
2. **Add Bias**: Adds a bias term for flexibility
3. **Apply Activation**: Uses an activation function for non-linearity

**Formula:**
$$y = f\left(\sum_{i=1}^{n} w_i x_i + b\right)$$

**Components:**
- $x_i$: Input values
- $w_i$: Weights (learned parameters)
- $b$: Bias term
- $f$: Activation function
- $y$: Output

### Python Implementation

```python
import numpy as np

class Neuron:
    def __init__(self, num_inputs):
        # Initialize weights randomly
        self.weights = np.random.randn(num_inputs) * 0.1
        self.bias = 0.0
    
    def forward(self, inputs):
        # Weighted sum + bias
        z = np.dot(self.weights, inputs) + self.bias
        # Apply activation function (sigmoid)
        output = 1 / (1 + np.exp(-z))
        return output
    
    def __repr__(self):
        return f"Neuron(weights={self.weights}, bias={self.bias})"

# Example usage
neuron = Neuron(3)
inputs = [0.5, -0.2, 0.8]
output = neuron.forward(inputs)
print(f"Input: {inputs}")
print(f"Output: {output:.4f}")
```

## 🏗️ Neural Network Layers

### Layer Types

#### 1. Input Layer
- Receives raw data
- No computation performed
- Size determined by input features

#### 2. Hidden Layers
- Perform transformations
- Learn feature representations
- Can have multiple hidden layers (hence "deep")

#### 3. Output Layer
- Produces final predictions
- Size determined by the task:
  - Binary classification: 1 neuron
  - Multi-class: Number of classes
  - Regression: 1 neuron (continuous output)

### Dense (Fully Connected) Layers

In a dense layer, every neuron connects to every neuron in the previous layer.

**Mathematical Representation:**
$$\mathbf{y} = f(\mathbf{W}\mathbf{x} + \mathbf{b})$$

Where:
- $\mathbf{x}$: Input vector
- $\mathbf{W}$: Weight matrix
- $\mathbf{b}$: Bias vector
- $\mathbf{y}$: Output vector
- $f$: Activation function (applied element-wise)

### Layer Implementation

```python
class DenseLayer:
    def __init__(self, input_size, output_size):
        # Xavier initialization
        self.weights = np.random.randn(input_size, output_size) * np.sqrt(2.0 / input_size)
        self.biases = np.zeros(output_size)
    
    def forward(self, inputs):
        # Matrix multiplication + bias
        self.inputs = inputs  # Store for backprop
        self.z = np.dot(inputs, self.weights) + self.biases
        return self.z
    
    def backward(self, dL_dy):
        # Gradients for backpropagation
        dL_dW = np.dot(self.inputs.T, dL_dy)
        dL_db = np.sum(dL_dy, axis=0)
        dL_dx = np.dot(dL_dy, self.weights.T)
        return dL_dx, dL_dW, dL_db
```

## ➡️ Forward Propagation

Forward propagation is the process of computing the output of a neural network given an input.

### Step-by-Step Process

1. **Input Layer**: Receive input data
2. **Hidden Layers**: For each layer:
   - Compute weighted sum: $z = Wx + b$
   - Apply activation function: $a = f(z)$
   - Pass output to next layer
3. **Output Layer**: Produce final prediction

### Mathematical Flow

For a 3-layer network:

**Layer 1 (Hidden):**
$$\mathbf{z}^{(1)} = \mathbf{W}^{(1)}\mathbf{x} + \mathbf{b}^{(1)}$$
$$\mathbf{a}^{(1)} = f(\mathbf{z}^{(1)})$$

**Layer 2 (Hidden):**
$$\mathbf{z}^{(2)} = \mathbf{W}^{(2)}\mathbf{a}^{(1)} + \mathbf{b}^{(2)}$$
$$\mathbf{a}^{(2)} = f(\mathbf{z}^{(2)})$$

**Output Layer:**
$$\mathbf{z}^{(3)} = \mathbf{W}^{(3)}\mathbf{a}^{(2)} + \mathbf{b}^{(3)}$$
$$\hat{\mathbf{y}} = f(\mathbf{z}^{(3)})$$

### Implementation Example

```python
class NeuralNetwork:
    def __init__(self, layers):
        self.layers = layers
    
    def forward(self, X):
        # Forward pass through all layers
        activation = X
        self.activations = [X]  # Store for backprop
        
        for layer in self.layers:
            z = layer.forward(activation)
            activation = self.relu(z)  # Apply activation
            self.activations.append(activation)
        
        return activation
    
    def relu(self, z):
        return np.maximum(0, z)

# Example: 3-layer network
layers = [
    DenseLayer(784, 128),  # Input: 784 pixels, Hidden: 128 neurons
    DenseLayer(128, 64),   # Hidden: 64 neurons
    DenseLayer(64, 10)     # Output: 10 classes
]

nn = NeuralNetwork(layers)
```

## ⬅️ Backward Propagation (Backpropagation)

Backpropagation is the algorithm used to train neural networks by computing gradients and updating weights.

### The Chain Rule

Backpropagation uses the chain rule of calculus to compute gradients:

$$\frac{\partial L}{\partial w} = \frac{\partial L}{\partial y} \times \frac{\partial y}{\partial z} \times \frac{\partial z}{\partial w}$$

### Step-by-Step Process

1. **Forward Pass**: Compute predictions and store intermediate values
2. **Compute Loss**: Calculate error between prediction and true value
3. **Backward Pass**: 
   - Start from output layer
   - Compute gradients for each layer
   - Propagate gradients backward through network
4. **Update Weights**: Use gradients to update parameters

### Mathematical Derivation

For a simple network with one hidden layer:

**Output Layer Gradients:**
$$\frac{\partial L}{\partial W^{(2)}} = \frac{\partial L}{\partial y} \times \frac{\partial y}{\partial z^{(2)}} \times \frac{\partial z^{(2)}}{\partial W^{(2)}}$$

**Hidden Layer Gradients:**
$$\frac{\partial L}{\partial W^{(1)}} = \frac{\partial L}{\partial y} \times \frac{\partial y}{\partial z^{(2)}} \times \frac{\partial z^{(2)}}{\partial a^{(1)}} \times \frac{\partial a^{(1)}}{\partial z^{(1)}} \times \frac{\partial z^{(1)}}{\partial W^{(1)}}$$

### Implementation

```python
def backpropagation(self, X, y, learning_rate=0.01):
    m = X.shape[0]  # Number of samples
    
    # Forward pass
    predictions = self.forward(X)
    
    # Compute loss gradients
    dL_dy = predictions - y  # For mean squared error
    
    # Backward pass
    delta = dL_dy
    
    for i in reversed(range(len(self.layers))):
        layer = self.layers[i]
        
        # Compute gradients
        dL_dx, dL_dW, dL_db = layer.backward(delta)
        
        # Update weights and biases
        layer.weights -= learning_rate * dL_dW / m
        layer.biases -= learning_rate * dL_db / m
        
        # Prepare delta for next layer
        if i > 0:
            # Apply derivative of activation function
            delta = dL_dx * self.relu_derivative(self.activations[i])
    
    def relu_derivative(self, z):
        return (z > 0).astype(float)
```

## 🎯 Training Process

### Complete Training Loop

```python
def train(self, X_train, y_train, epochs=100, learning_rate=0.01):
    history = {'loss': []}
    
    for epoch in range(epochs):
        # Forward pass
        predictions = self.forward(X_train)
        
        # Compute loss
        loss = np.mean((predictions - y_train) ** 2)
        history['loss'].append(loss)
        
        # Backward pass
        self.backpropagation(X_train, y_train, learning_rate)
        
        if epoch % 10 == 0:
            print(f"Epoch {epoch}, Loss: {loss:.4f}")
    
    return history
```

## 🔍 Key Insights

### Why Multiple Layers?

1. **Feature Hierarchy**: Each layer learns increasingly complex features
2. **Non-linear Transformations**: Multiple layers can approximate any function
3. **Representation Learning**: Deep networks learn useful representations automatically

### Universal Approximation Theorem

A neural network with:
- At least one hidden layer
- Sufficient number of neurons
- Non-linear activation functions

Can approximate any continuous function to arbitrary accuracy.

### Gradient Flow

- **Vanishing Gradients**: Gradients become very small in deep networks
- **Exploding Gradients**: Gradients become very large
- **Solutions**: Proper initialization, activation functions, normalization

---

*Next: Explore Deep Learning Libraries to see how these concepts are implemented in practice.*