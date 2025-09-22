# Activation Functions

## 🔥 Introduction

Activation functions introduce non-linearity into neural networks, enabling them to learn complex patterns and approximate any continuous function. Without activation functions, neural networks would be limited to linear transformations.

## 🎯 Purpose and Properties

### Why Non-linearity?

Without activation functions, a deep neural network reduces to:
$$y = W_n \cdot W_{n-1} \cdots W_2 \cdot W_1 \cdot x + b$$

This is equivalent to a single linear transformation, regardless of depth!

### Desirable Properties

1. **Non-linearity**: Enable complex function approximation
2. **Differentiability**: Support gradient-based optimization
3. **Computational Efficiency**: Fast to compute
4. **Gradient Flow**: Avoid vanishing/exploding gradients
5. **Output Range**: Appropriate for the task

## 📊 Common Activation Functions

### 1. Sigmoid

**Function:**
$$\sigma(x) = \frac{1}{1 + e^{-x}}$$

**Derivative:**
$$\sigma'(x) = \sigma(x)(1 - \sigma(x))$$

**Properties:**
- Range: (0, 1)
- S-shaped curve
- Smooth and differentiable
- Saturates at extremes

**Problems:**
- Vanishing gradient problem
- Not zero-centered
- Computationally expensive (exponential)

### 2. Hyperbolic Tangent (Tanh)

**Function:**
$$\tanh(x) = \frac{e^x - e^{-x}}{e^x + e^{-x}} = \frac{e^{2x} - 1}{e^{2x} + 1}$$

**Derivative:**
$$\tanh'(x) = 1 - \tanh^2(x)$$

**Properties:**
- Range: (-1, 1)
- Zero-centered
- Steeper gradients than sigmoid

**Problems:**
- Still suffers from vanishing gradients
- Computationally expensive

### 3. ReLU (Rectified Linear Unit)

**Function:**
$$\text{ReLU}(x) = \max(0, x) = \begin{cases} x & \text{if } x > 0 \\ 0 & \text{if } x \leq 0 \end{cases}$$

**Derivative:**
$$\text{ReLU}'(x) = \begin{cases} 1 & \text{if } x > 0 \\ 0 & \text{if } x \leq 0 \end{cases}$$

**Advantages:**
- Computationally efficient
- No vanishing gradient for positive inputs
- Sparse activation (many zeros)
- Biologically plausible

**Problems:**
- Dying ReLU problem (neurons can "die")
- Not zero-centered
- Not differentiable at x = 0

### 4. Leaky ReLU

**Function:**
$$\text{LeakyReLU}(x) = \begin{cases} x & \text{if } x > 0 \\ \alpha x & \text{if } x \leq 0 \end{cases}$$

Where $\alpha$ is a small positive constant (typically 0.01).

**Advantages:**
- Fixes dying ReLU problem
- Allows small negative gradients

### 5. ELU (Exponential Linear Unit)

**Function:**
$$\text{ELU}(x) = \begin{cases} x & \text{if } x > 0 \\ \alpha(e^x - 1) & \text{if } x \leq 0 \end{cases}$$

**Properties:**
- Smooth everywhere
- Negative saturation helps with robustness
- Zero-centered activations

### 6. Swish/SiLU

**Function:**
$$\text{Swish}(x) = x \cdot \sigma(x) = \frac{x}{1 + e^{-x}}$$

**Properties:**
- Self-gated activation
- Smooth and non-monotonic
- Often outperforms ReLU

### 7. GELU (Gaussian Error Linear Unit)

**Function:**
$$\text{GELU}(x) = x \cdot \Phi(x)$$

Where $\Phi(x)$ is the CDF of the standard normal distribution.

**Approximation:**
$$\text{GELU}(x) \approx 0.5x\left(1 + \tanh\left(\sqrt{\frac{2}{\pi}}\left(x + 0.044715x^3\right)\right)\right)$$

## 💻 Python Implementation

```python
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

class ActivationFunctions:
    @staticmethod
    def sigmoid(x):
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))  # Clip to avoid overflow
    
    @staticmethod
    def sigmoid_derivative(x):
        s = ActivationFunctions.sigmoid(x)
        return s * (1 - s)
    
    @staticmethod
    def tanh(x):
        return np.tanh(x)
    
    @staticmethod
    def tanh_derivative(x):
        return 1 - np.tanh(x)**2
    
    @staticmethod
    def relu(x):
        return np.maximum(0, x)
    
    @staticmethod
    def relu_derivative(x):
        return (x > 0).astype(float)
    
    @staticmethod
    def leaky_relu(x, alpha=0.01):
        return np.where(x > 0, x, alpha * x)
    
    @staticmethod
    def leaky_relu_derivative(x, alpha=0.01):
        return np.where(x > 0, 1, alpha)
    
    @staticmethod
    def elu(x, alpha=1.0):
        return np.where(x > 0, x, alpha * (np.exp(x) - 1))
    
    @staticmethod
    def swish(x):
        return x * ActivationFunctions.sigmoid(x)
    
    @staticmethod
    def gelu_approx(x):
        return 0.5 * x * (1 + np.tanh(np.sqrt(2/np.pi) * (x + 0.044715 * x**3)))

# Visualization
def plot_activation_functions():
    x = np.linspace(-5, 5, 1000)
    
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    fig.suptitle('Activation Functions and Their Derivatives', fontsize=16)
    
    activations = [
        ('Sigmoid', ActivationFunctions.sigmoid, ActivationFunctions.sigmoid_derivative),
        ('Tanh', ActivationFunctions.tanh, ActivationFunctions.tanh_derivative),
        ('ReLU', ActivationFunctions.relu, ActivationFunctions.relu_derivative),
        ('Leaky ReLU', ActivationFunctions.leaky_relu, ActivationFunctions.leaky_relu_derivative),
        ('ELU', ActivationFunctions.elu, lambda x: np.where(x > 0, 1, ActivationFunctions.elu(x) + 1)),
        ('Swish', ActivationFunctions.swish, lambda x: ActivationFunctions.swish(x) + ActivationFunctions.sigmoid(x) * (1 - ActivationFunctions.swish(x))),
        ('GELU', ActivationFunctions.gelu_approx, lambda x: np.gradient(ActivationFunctions.gelu_approx(x), x[1]-x[0])),
    ]
    
    for i, (name, func, deriv) in enumerate(activations[:7]):
        row = i // 4
        col = i % 4
        
        if i < 7:  # We have 7 activation functions
            y = func(x)
            dy = deriv(x)
            
            axes[row, col].plot(x, y, 'b-', linewidth=2, label=f'{name}(x)')
            axes[row, col].plot(x, dy, 'r--', linewidth=2, label=f"{name}'(x)")
            axes[row, col].set_title(name)
            axes[row, col].grid(True, alpha=0.3)
            axes[row, col].legend()
            axes[row, col].set_xlim(-5, 5)
    
    # Remove empty subplot
    axes[1, 3].remove()
    
    plt.tight_layout()
    plt.show()

plot_activation_functions()
```

## 🧠 PyTorch Implementation

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

# Built-in PyTorch activations
def pytorch_activations_demo():
    x = torch.linspace(-3, 3, 100)
    
    activations = {
        'ReLU': F.relu(x),
        'Sigmoid': torch.sigmoid(x),
        'Tanh': torch.tanh(x),
        'Leaky ReLU': F.leaky_relu(x, 0.01),
        'ELU': F.elu(x),
        'GELU': F.gelu(x),
        'Swish/SiLU': F.silu(x),
        'Softplus': F.softplus(x),
    }
    
    plt.figure(figsize=(12, 8))
    for i, (name, y) in enumerate(activations.items()):
        plt.subplot(2, 4, i+1)
        plt.plot(x.numpy(), y.numpy(), linewidth=2)
        plt.title(name)
        plt.grid(True, alpha=0.3)
        plt.xlabel('x')
        plt.ylabel('f(x)')
    
    plt.tight_layout()
    plt.show()

pytorch_activations_demo()

# Custom activation function
class Mish(nn.Module):
    def forward(self, x):
        return x * torch.tanh(F.softplus(x))

# Using in a model
class SimpleNetwork(nn.Module):
    def __init__(self, activation='relu'):
        super().__init__()
        self.fc1 = nn.Linear(784, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 10)
        
        # Choose activation function
        if activation == 'relu':
            self.activation = nn.ReLU()
        elif activation == 'gelu':
            self.activation = nn.GELU()
        elif activation == 'swish':
            self.activation = nn.SiLU()  # Swish is called SiLU in PyTorch
        elif activation == 'mish':
            self.activation = Mish()
        else:
            self.activation = nn.ReLU()  # Default
    
    def forward(self, x):
        x = self.activation(self.fc1(x))
        x = self.activation(self.fc2(x))
        x = self.fc3(x)  # No activation on output layer
        return x

# Example usage
model = SimpleNetwork(activation='gelu')
print(model)
```

## 🎯 Choosing Activation Functions

### For Hidden Layers

**Default Choice: ReLU**
- Fast computation
- Good gradient flow
- Works well in most cases

**For Better Performance: GELU or Swish**
- Often outperforms ReLU
- Smooth and differentiable
- Used in modern architectures (BERT, GPT)

**For Avoiding Dying Neurons: Leaky ReLU or ELU**
- Prevents neurons from dying
- ELU provides zero-mean activations

### For Output Layers

**Binary Classification: Sigmoid**
- Outputs probabilities between 0 and 1

**Multi-class Classification: Softmax**
$$\text{Softmax}(x_i) = \frac{e^{x_i}}{\sum_{j=1}^{K} e^{x_j}}$$

**Regression: Linear (no activation)**
- Allows any real-valued output

**Multi-label Classification: Sigmoid**
- Independent probability for each class

## 🔬 Advanced Activation Functions

### Softmax

Used in the output layer for multi-class classification:

```python
def softmax(x):
    """Numerically stable softmax"""
    exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)

# Temperature scaling
def softmax_with_temperature(x, temperature=1.0):
    """Softmax with temperature scaling"""
    return softmax(x / temperature)

# Example
logits = np.array([[2.0, 1.0, 0.1], [1.0, 3.0, 0.2]])
print("Logits:", logits)
print("Softmax:", softmax(logits))
print("Softmax (T=0.5):", softmax_with_temperature(logits, 0.5))  # Sharper
print("Softmax (T=2.0):", softmax_with_temperature(logits, 2.0))  # Smoother
```

### Parametric ReLU (PReLU)

Learnable leak parameter:
$$\text{PReLU}(x) = \begin{cases} x & \text{if } x > 0 \\ \alpha x & \text{if } x \leq 0 \end{cases}$$

Where $\alpha$ is learned during training.

```python
class PReLU(nn.Module):
    def __init__(self, num_parameters=1, init=0.25):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(num_parameters) * init)
    
    def forward(self, x):
        return torch.where(x > 0, x, self.alpha * x)
```

### Maxout

Generalizes ReLU by taking the maximum over linear functions:
$$\text{Maxout}(x) = \max_{i \in [1,k]} (W_i^T x + b_i)$$

## 📊 Empirical Comparisons

### Gradient Flow Analysis

```python
def gradient_flow_analysis():
    """Analyze gradient flow through different activations"""
    
    x = torch.linspace(-5, 5, 1000, requires_grad=True)
    
    activations = {
        'Sigmoid': torch.sigmoid(x),
        'Tanh': torch.tanh(x),
        'ReLU': F.relu(x),
        'GELU': F.gelu(x),
        'Swish': F.silu(x)
    }
    
    gradients = {}
    for name, output in activations.items():
        # Compute gradient
        loss = output.sum()
        loss.backward(retain_graph=True)
        gradients[name] = x.grad.clone()
        x.grad.zero_()
    
    # Plot gradients
    plt.figure(figsize=(12, 8))
    x_np = x.detach().numpy()
    
    for i, (name, grad) in enumerate(gradients.items()):
        plt.subplot(2, 3, i+1)
        plt.plot(x_np, grad.numpy(), linewidth=2)
        plt.title(f'{name} Gradient')
        plt.grid(True, alpha=0.3)
        plt.xlabel('x')
        plt.ylabel("f'(x)")
    
    plt.tight_layout()
    plt.show()

gradient_flow_analysis()
```

### Saturation Analysis

```python
def saturation_analysis():
    """Analyze saturation properties of activation functions"""
    
    x = np.linspace(-10, 10, 1000)
    
    functions = {
        'Sigmoid': ActivationFunctions.sigmoid,
        'Tanh': ActivationFunctions.tanh,
        'ReLU': ActivationFunctions.relu,
        'GELU': ActivationFunctions.gelu_approx
    }
    
    derivatives = {
        'Sigmoid': ActivationFunctions.sigmoid_derivative,
        'Tanh': ActivationFunctions.tanh_derivative,
        'ReLU': ActivationFunctions.relu_derivative,
        'GELU': lambda x: np.gradient(ActivationFunctions.gelu_approx(x), x[1]-x[0])
    }
    
    plt.figure(figsize=(15, 10))
    
    for i, name in enumerate(functions.keys()):
        # Function plot
        plt.subplot(2, 4, i+1)
        y = functions[name](x)
        plt.plot(x, y, linewidth=2)
        plt.title(f'{name}')
        plt.grid(True, alpha=0.3)
        plt.xlabel('x')
        plt.ylabel('f(x)')
        
        # Derivative plot
        plt.subplot(2, 4, i+5)
        dy = derivatives[name](x)
        plt.plot(x, dy, linewidth=2, color='red')
        plt.title(f"{name} Derivative")
        plt.grid(True, alpha=0.3)
        plt.xlabel('x')
        plt.ylabel("f'(x)")
        
        # Highlight saturation regions
        saturation_threshold = 0.01
        saturated = np.abs(dy) < saturation_threshold
        if np.any(saturated):
            plt.axhspan(0, saturation_threshold, alpha=0.3, color='yellow', label='Saturation')
            plt.legend()
    
    plt.tight_layout()
    plt.show()

saturation_analysis()
```

## 🏆 Best Practices

### Choosing Activation Functions

1. **Start with ReLU**: Good default choice for hidden layers
2. **Try GELU or Swish**: For potential performance improvements
3. **Use appropriate output activations**: Sigmoid for binary, Softmax for multi-class
4. **Consider problem-specific needs**: ELU for zero-mean, Leaky ReLU for avoiding dead neurons

### Initialization Considerations

Different activations require different initialization strategies:

```python
def kaiming_init(tensor, activation='relu'):
    """Kaiming initialization for different activations"""
    fan_in = tensor.size(1)
    
    if activation == 'relu':
        # He initialization
        std = np.sqrt(2.0 / fan_in)
    elif activation in ['sigmoid', 'tanh']:
        # Xavier initialization
        std = np.sqrt(1.0 / fan_in)
    elif activation == 'leaky_relu':
        # Modified He initialization
        std = np.sqrt(2.0 / (1 + 0.01**2) / fan_in)
    else:
        std = np.sqrt(1.0 / fan_in)
    
    tensor.normal_(0, std)
    return tensor

# Example usage
def init_weights(m):
    if isinstance(m, nn.Linear):
        kaiming_init(m.weight, 'relu')
        m.bias.data.fill_(0.01)

model = SimpleNetwork()
model.apply(init_weights)
```

### Debugging Dead Neurons

```python
def analyze_dead_neurons(model, dataloader):
    """Analyze dead neurons in ReLU networks"""
    
    dead_neurons = {}
    
    def hook_fn(name):
        def hook(module, input, output):
            # Count neurons that are always zero
            if name not in dead_neurons:
                dead_neurons[name] = (output <= 0).all(dim=0).float().mean()
            else:
                dead_neurons[name] += (output <= 0).all(dim=0).float().mean()
        return hook
    
    # Register hooks
    hooks = []
    for name, module in model.named_modules():
        if isinstance(module, nn.ReLU):
            hooks.append(module.register_forward_hook(hook_fn(name)))
    
    # Run through data
    model.eval()
    with torch.no_grad():
        for batch in dataloader:
            _ = model(batch[0])
    
    # Remove hooks
    for hook in hooks:
        hook.remove()
    
    # Report dead neurons
    for name, dead_ratio in dead_neurons.items():
        print(f"Layer {name}: {dead_ratio:.2%} dead neurons")
```

## 🎪 Modern Developments

### Attention-Based Activations

Some modern architectures use attention mechanisms as activation functions.

### Learned Activations

Recent research explores learning activation functions:
- Neural Architecture Search (NAS) for activations
- Learnable activation functions
- Activation ensembles

### Hardware Considerations

Different activations have different computational costs:
- ReLU: Very fast (simple comparison)
- Sigmoid/Tanh: Expensive (exponential functions)
- GELU: Moderate (approximation needed)
- Swish: Moderate (sigmoid computation)

---

*Next: Explore Optimization Algorithms to understand how neural networks learn.*