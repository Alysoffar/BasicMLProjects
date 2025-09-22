# Calculus for Deep Learning

## 📈 Introduction

Calculus is essential for understanding how neural networks learn. The learning process relies on computing gradients (derivatives) to optimize the network's parameters and minimize error.

## 🔍 Derivatives

### Definition
The derivative of a function measures how the function changes as its input changes.

**Mathematical Definition:**
$$f'(x) = \lim_{h \to 0} \frac{f(x+h) - f(x)}{h}$$

**Geometric Interpretation**: The slope of the tangent line at a point.

### Basic Derivative Rules

**Power Rule:**
$$\frac{d}{dx}x^n = nx^{n-1}$$

**Product Rule:**
$$\frac{d}{dx}[f(x)g(x)] = f'(x)g(x) + f(x)g'(x)$$

**Chain Rule:**
$$\frac{d}{dx}f(g(x)) = f'(g(x)) \cdot g'(x)$$

**Common Derivatives:**
- $\frac{d}{dx}e^x = e^x$
- $\frac{d}{dx}\ln(x) = \frac{1}{x}$
- $\frac{d}{dx}\sin(x) = \cos(x)$
- $\frac{d}{dx}\cos(x) = -\sin(x)$

### Python Implementation

```python
import numpy as np
import matplotlib.pyplot as plt

def numerical_derivative(f, x, h=1e-8):
    """Compute numerical derivative using finite differences"""
    return (f(x + h) - f(x)) / h

def f(x):
    return x**2 + 2*x + 1

def f_prime(x):
    return 2*x + 2  # Analytical derivative

# Test numerical vs analytical
x = 3.0
numerical = numerical_derivative(f, x)
analytical = f_prime(x)

print(f"Numerical derivative at x={x}: {numerical:.6f}")
print(f"Analytical derivative at x={x}: {analytical:.6f}")
print(f"Error: {abs(numerical - analytical):.10f}")

# Visualize function and its derivative
x_vals = np.linspace(-5, 5, 100)
y_vals = f(x_vals)
y_prime_vals = f_prime(x_vals)

plt.figure(figsize=(10, 6))
plt.subplot(1, 2, 1)
plt.plot(x_vals, y_vals, 'b-', label='f(x) = x² + 2x + 1')
plt.plot(x_vals, y_prime_vals, 'r--', label="f'(x) = 2x + 2")
plt.legend()
plt.grid(True)
plt.title('Function and its Derivative')
```

## 🎯 Partial Derivatives

### Definition
For functions of multiple variables, partial derivatives measure the rate of change with respect to one variable while keeping others constant.

**Notation:**
$$\frac{\partial f}{\partial x}, \quad \frac{\partial f}{\partial y}$$

**Example:**
For $f(x, y) = x^2 + 3xy + y^2$:
- $\frac{\partial f}{\partial x} = 2x + 3y$
- $\frac{\partial f}{\partial y} = 3x + 2y$

### Gradient Vector

The gradient is a vector of all partial derivatives:
$$\nabla f = \begin{bmatrix} \frac{\partial f}{\partial x_1} \\ \frac{\partial f}{\partial x_2} \\ \vdots \\ \frac{\partial f}{\partial x_n} \end{bmatrix}$$

**Properties:**
- Points in the direction of steepest increase
- Magnitude indicates the rate of increase
- Perpendicular to level curves/surfaces

### Python Implementation

```python
import numpy as np

def gradient_numerical(f, x, h=1e-8):
    """Compute gradient numerically"""
    grad = np.zeros_like(x)
    for i in range(len(x)):
        x_plus = x.copy()
        x_minus = x.copy()
        x_plus[i] += h
        x_minus[i] -= h
        grad[i] = (f(x_plus) - f(x_minus)) / (2 * h)
    return grad

def f_multi(x):
    """Example function: f(x,y) = x² + 3xy + y²"""
    return x[0]**2 + 3*x[0]*x[1] + x[1]**2

def grad_f_analytical(x):
    """Analytical gradient"""
    return np.array([2*x[0] + 3*x[1], 3*x[0] + 2*x[1]])

# Test point
x = np.array([2.0, 1.0])

numerical_grad = gradient_numerical(f_multi, x)
analytical_grad = grad_f_analytical(x)

print(f"Point: {x}")
print(f"Numerical gradient: {numerical_grad}")
print(f"Analytical gradient: {analytical_grad}")
print(f"Error: {np.linalg.norm(numerical_grad - analytical_grad):.10f}")
```

## ⛓️ Chain Rule (The Heart of Backpropagation)

### Single Variable Chain Rule
$$\frac{d}{dx}f(g(x)) = f'(g(x)) \cdot g'(x)$$

### Multivariable Chain Rule
For a composite function $z = f(g(x, y), h(x, y))$:

$$\frac{\partial z}{\partial x} = \frac{\partial f}{\partial g}\frac{\partial g}{\partial x} + \frac{\partial f}{\partial h}\frac{\partial h}{\partial x}$$

### Neural Network Example

Consider a simple 2-layer network:
$$y = f_2(f_1(x))$$

Where:
- $z_1 = W_1x + b_1$ (linear transformation)
- $a_1 = \sigma(z_1)$ (activation function)
- $z_2 = W_2a_1 + b_2$ (linear transformation)
- $y = \sigma(z_2)$ (final activation)

**Chain Rule Application:**
$$\frac{\partial y}{\partial W_1} = \frac{\partial y}{\partial z_2} \frac{\partial z_2}{\partial a_1} \frac{\partial a_1}{\partial z_1} \frac{\partial z_1}{\partial W_1}$$

### Computational Graph Implementation

```python
class ComputationNode:
    def __init__(self):
        self.value = None
        self.gradient = None
    
    def forward(self, *args):
        raise NotImplementedError
    
    def backward(self, grad_output):
        raise NotImplementedError

class MultiplyNode(ComputationNode):
    def forward(self, x, y):
        self.x = x
        self.y = y
        self.value = x * y
        return self.value
    
    def backward(self, grad_output):
        # ∂(xy)/∂x = y, ∂(xy)/∂y = x
        grad_x = grad_output * self.y
        grad_y = grad_output * self.x
        return grad_x, grad_y

class AddNode(ComputationNode):
    def forward(self, x, y):
        self.value = x + y
        return self.value
    
    def backward(self, grad_output):
        # ∂(x+y)/∂x = 1, ∂(x+y)/∂y = 1
        return grad_output, grad_output

# Example: f(x, y) = (x + y) * x
x, y = 3.0, 4.0

# Forward pass
add_node = AddNode()
mult_node = MultiplyNode()

# Compute (x + y)
sum_result = add_node.forward(x, y)  # 7.0

# Compute (x + y) * x
final_result = mult_node.forward(sum_result, x)  # 21.0

print(f"f({x}, {y}) = {final_result}")

# Backward pass
grad_output = 1.0  # df/df = 1

# Backprop through multiplication
grad_sum, grad_x2 = mult_node.backward(grad_output)
print(f"∂f/∂(x+y) = {grad_sum}, ∂f/∂x (from mult) = {grad_x2}")

# Backprop through addition
grad_x1, grad_y = add_node.backward(grad_sum)
print(f"∂f/∂x (from add) = {grad_x1}, ∂f/∂y = {grad_y}")

# Total gradient w.r.t. x
total_grad_x = grad_x1 + grad_x2
print(f"Total ∂f/∂x = {total_grad_x}")

# Verify analytically: f(x,y) = (x+y)*x = x² + xy
# ∂f/∂x = 2x + y = 2(3) + 4 = 10
# ∂f/∂y = x = 3
print(f"Analytical: ∂f/∂x = {2*x + y}, ∂f/∂y = {x}")
```

## 🎢 Optimization and Gradient Descent

### The Optimization Problem

In deep learning, we want to minimize a loss function:
$$\min_{\theta} L(\theta)$$

Where $\theta$ represents all model parameters (weights and biases).

### Gradient Descent Algorithm

**Basic Update Rule:**
$$\theta_{t+1} = \theta_t - \alpha \nabla L(\theta_t)$$

Where:
- $\alpha$ is the learning rate
- $\nabla L(\theta_t)$ is the gradient of the loss function

### Types of Gradient Descent

#### 1. Batch Gradient Descent
Uses the entire dataset to compute gradients:
$$\nabla L(\theta) = \frac{1}{m} \sum_{i=1}^{m} \nabla L_i(\theta)$$

#### 2. Stochastic Gradient Descent (SGD)
Uses one sample at a time:
$$\theta_{t+1} = \theta_t - \alpha \nabla L_i(\theta_t)$$

#### 3. Mini-batch Gradient Descent
Uses a small batch of samples:
$$\nabla L(\theta) = \frac{1}{|B|} \sum_{i \in B} \nabla L_i(\theta)$$

### Implementation Example

```python
import numpy as np
import matplotlib.pyplot as plt

def gradient_descent_1d():
    """Gradient descent on a simple 1D function"""
    
    def f(x):
        return x**2 + 4*x + 4  # (x+2)², minimum at x=-2
    
    def df_dx(x):
        return 2*x + 4
    
    # Parameters
    x = 5.0  # Starting point
    learning_rate = 0.1
    num_iterations = 20
    
    # Track history
    history_x = [x]
    history_f = [f(x)]
    
    print(f"Initial: x = {x:.3f}, f(x) = {f(x):.3f}")
    
    for i in range(num_iterations):
        # Compute gradient
        grad = df_dx(x)
        
        # Update parameter
        x = x - learning_rate * grad
        
        # Record history
        history_x.append(x)
        history_f.append(f(x))
        
        if i % 5 == 0:
            print(f"Iteration {i:2d}: x = {x:.3f}, f(x) = {f(x):.3f}, grad = {grad:.3f}")
    
    print(f"Final: x = {x:.3f}, f(x) = {f(x):.3f}")
    
    # Visualize
    x_vals = np.linspace(-1, 6, 100)
    y_vals = f(x_vals)
    
    plt.figure(figsize=(12, 5))
    
    # Function and optimization path
    plt.subplot(1, 2, 1)
    plt.plot(x_vals, y_vals, 'b-', label='f(x) = x² + 4x + 4')
    plt.plot(history_x, history_f, 'ro-', label='Optimization path')
    plt.xlabel('x')
    plt.ylabel('f(x)')
    plt.legend()
    plt.grid(True)
    plt.title('Gradient Descent Optimization')
    
    # Convergence
    plt.subplot(1, 2, 2)
    plt.plot(history_f, 'b-o')
    plt.xlabel('Iteration')
    plt.ylabel('Function value')
    plt.title('Convergence')
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()

gradient_descent_1d()
```

### Learning Rate Effects

```python
def compare_learning_rates():
    """Compare different learning rates"""
    
    def f(x):
        return x**2
    
    def df_dx(x):
        return 2*x
    
    learning_rates = [0.01, 0.1, 0.5, 1.1]
    starting_point = 3.0
    num_iterations = 10
    
    plt.figure(figsize=(12, 8))
    
    for i, lr in enumerate(learning_rates):
        x = starting_point
        history = [x]
        
        for _ in range(num_iterations):
            grad = df_dx(x)
            x = x - lr * grad
            history.append(x)
        
        plt.subplot(2, 2, i+1)
        plt.plot(history, 'bo-')
        plt.axhline(y=0, color='r', linestyle='--', alpha=0.5)
        plt.title(f'Learning Rate = {lr}')
        plt.xlabel('Iteration')
        plt.ylabel('x value')
        plt.grid(True)
        
        if lr > 1:
            plt.title(f'Learning Rate = {lr} (Diverges!)')
    
    plt.tight_layout()
    plt.show()

compare_learning_rates()
```

## 🔗 Automatic Differentiation

Modern deep learning frameworks use automatic differentiation (autodiff) to compute gradients efficiently.

### Forward Mode vs Reverse Mode

**Forward Mode**: Compute derivatives in the same direction as function evaluation
- Good for functions with few inputs, many outputs
- Used in some scientific computing applications

**Reverse Mode**: Compute derivatives backward through the computation graph
- Good for functions with many inputs, few outputs
- Used in deep learning (backpropagation is reverse mode autodiff)

### PyTorch Example

```python
import torch

# Enable gradient computation
x = torch.tensor(2.0, requires_grad=True)
y = torch.tensor(3.0, requires_grad=True)

# Define computation
z = x**2 + 3*x*y + y**2
print(f"z = {z.item():.3f}")

# Compute gradients automatically
z.backward()

print(f"∂z/∂x = {x.grad.item():.3f}")  # Should be 2x + 3y = 13
print(f"∂z/∂y = {y.grad.item():.3f}")  # Should be 3x + 2y = 12

# Verify analytically
print(f"Analytical ∂z/∂x = {2*x.item() + 3*y.item():.3f}")
print(f"Analytical ∂z/∂y = {3*x.item() + 2*y.item():.3f}")
```

### Multi-step Computation

```python
# More complex example
x = torch.tensor(1.0, requires_grad=True)

# Multi-step computation
a = x**2
b = torch.exp(a)
c = torch.sin(b)
loss = c**2

print(f"Forward pass: x={x.item():.3f} → a={a.item():.3f} → b={b.item():.3f} → c={c.item():.3f} → loss={loss.item():.3f}")

# Compute gradient
loss.backward()
print(f"∂loss/∂x = {x.grad.item():.6f}")

# Verify with chain rule manually
# loss = sin²(e^(x²))
# d/dx loss = 2*sin(e^(x²)) * cos(e^(x²)) * e^(x²) * 2x
import math
manual_grad = 2 * math.sin(math.exp(x.item()**2)) * math.cos(math.exp(x.item()**2)) * math.exp(x.item()**2) * 2 * x.item()
print(f"Manual calculation: {manual_grad:.6f}")
```

## 🎯 Applications in Deep Learning

### 1. Loss Function Gradients

```python
# Example: Mean Squared Error Loss
def mse_gradient_example():
    # Simulated data
    batch_size = 5
    output_size = 3
    
    predictions = torch.randn(batch_size, output_size, requires_grad=True)
    targets = torch.randn(batch_size, output_size)
    
    # MSE Loss: L = (1/n) * Σ(y_pred - y_true)²
    loss = torch.mean((predictions - targets)**2)
    
    print(f"Loss: {loss.item():.4f}")
    
    # Compute gradients
    loss.backward()
    
    print(f"Gradient shape: {predictions.grad.shape}")
    print(f"Gradient w.r.t. predictions:\n{predictions.grad}")
    
    # Manual calculation: ∂L/∂y_pred = 2(y_pred - y_true) / n
    manual_grad = 2 * (predictions - targets) / batch_size
    print(f"Manual gradient:\n{manual_grad.detach()}")

mse_gradient_example()
```

### 2. Activation Function Derivatives

```python
# Common activation functions and their derivatives
import torch.nn.functional as F

def activation_derivatives():
    x = torch.linspace(-3, 3, 100, requires_grad=True)
    
    # ReLU
    relu_out = F.relu(x)
    relu_out.sum().backward(retain_graph=True)
    relu_grad = x.grad.clone()
    x.grad.zero_()
    
    # Sigmoid
    sigmoid_out = torch.sigmoid(x)
    sigmoid_out.sum().backward(retain_graph=True)
    sigmoid_grad = x.grad.clone()
    x.grad.zero_()
    
    # Tanh
    tanh_out = torch.tanh(x)
    tanh_out.sum().backward()
    tanh_grad = x.grad.clone()
    
    # Plot
    plt.figure(figsize=(15, 5))
    x_np = x.detach().numpy()
    
    # ReLU
    plt.subplot(1, 3, 1)
    plt.plot(x_np, relu_out.detach().numpy(), 'b-', label='ReLU(x)')
    plt.plot(x_np, relu_grad.numpy(), 'r--', label="ReLU'(x)")
    plt.title('ReLU and its Derivative')
    plt.legend()
    plt.grid(True)
    
    # Sigmoid
    plt.subplot(1, 3, 2)
    plt.plot(x_np, sigmoid_out.detach().numpy(), 'b-', label='σ(x)')
    plt.plot(x_np, sigmoid_grad.numpy(), 'r--', label="σ'(x)")
    plt.title('Sigmoid and its Derivative')
    plt.legend()
    plt.grid(True)
    
    # Tanh
    plt.subplot(1, 3, 3)
    plt.plot(x_np, tanh_out.detach().numpy(), 'b-', label='tanh(x)')
    plt.plot(x_np, tanh_grad.numpy(), 'r--', label="tanh'(x)")
    plt.title('Tanh and its Derivative')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()

activation_derivatives()
```

## 🧮 Key Insights

### Why Gradients Matter
1. **Learning Direction**: Gradients tell us which direction to adjust parameters
2. **Learning Rate**: Gradient magnitude suggests how much to adjust
3. **Convergence**: Zero gradient indicates we've found a local optimum

### Common Gradient Problems
1. **Vanishing Gradients**: Gradients become very small in deep networks
2. **Exploding Gradients**: Gradients become very large
3. **Saddle Points**: Points where gradient is zero but not optimal

### Best Practices
1. **Gradient Clipping**: Prevent exploding gradients
2. **Proper Initialization**: Help maintain gradient flow
3. **Normalization**: Batch norm, layer norm to stabilize gradients
4. **Learning Rate Scheduling**: Adjust learning rate during training

---

*Next: Explore Probability and Statistics to understand uncertainty and randomness in deep learning.*