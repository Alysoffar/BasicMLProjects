# Linear Algebra for Deep Learning

## 🔢 Introduction

Linear algebra is the backbone of deep learning. Every operation in neural networks - from simple predictions to complex transformations - relies on vectors, matrices, and tensors.

## 📐 Vectors

### Definition
A vector is an ordered list of numbers representing magnitude and direction in space.

**Mathematical Notation:**
$$\mathbf{v} = \begin{bmatrix} v_1 \\ v_2 \\ \vdots \\ v_n \end{bmatrix}$$

### Key Properties

**Vector Addition:**
$$\mathbf{a} + \mathbf{b} = \begin{bmatrix} a_1 + b_1 \\ a_2 + b_2 \\ \vdots \\ a_n + b_n \end{bmatrix}$$

**Scalar Multiplication:**
$$c \cdot \mathbf{v} = \begin{bmatrix} c \cdot v_1 \\ c \cdot v_2 \\ \vdots \\ c \cdot v_n \end{bmatrix}$$

**Dot Product (Inner Product):**
$$\mathbf{a} \cdot \mathbf{b} = \sum_{i=1}^{n} a_i b_i = a_1b_1 + a_2b_2 + \cdots + a_nb_n$$

**Magnitude (Norm):**
$$\|\mathbf{v}\| = \sqrt{\sum_{i=1}^{n} v_i^2} = \sqrt{v_1^2 + v_2^2 + \cdots + v_n^2}$$

### Python Implementation

```python
import numpy as np

# Create vectors
a = np.array([1, 2, 3])
b = np.array([4, 5, 6])

# Vector operations
vector_sum = a + b                    # [5, 7, 9]
scalar_mult = 3 * a                   # [3, 6, 9]
dot_product = np.dot(a, b)            # 32
magnitude = np.linalg.norm(a)         # 3.74

print(f"Vector sum: {vector_sum}")
print(f"Scalar multiplication: {scalar_mult}")
print(f"Dot product: {dot_product}")
print(f"Magnitude: {magnitude:.2f}")
```

### Deep Learning Applications

1. **Feature Vectors**: Input data represented as vectors
2. **Weight Vectors**: Neuron parameters
3. **Gradient Vectors**: Direction of steepest ascent/descent
4. **Embedding Vectors**: Dense representations of discrete objects

## 🔳 Matrices

### Definition
A matrix is a rectangular array of numbers arranged in rows and columns.

**Mathematical Notation:**
$$\mathbf{A} = \begin{bmatrix} a_{11} & a_{12} & \cdots & a_{1n} \\ a_{21} & a_{22} & \cdots & a_{2n} \\ \vdots & \vdots & \ddots & \vdots \\ a_{m1} & a_{m2} & \cdots & a_{mn} \end{bmatrix}$$

### Matrix Operations

**Matrix Addition:**
$$(\mathbf{A} + \mathbf{B})_{ij} = a_{ij} + b_{ij}$$

**Matrix Multiplication:**
$$(\mathbf{AB})_{ij} = \sum_{k=1}^{p} a_{ik}b_{kj}$$

**Important**: Matrix multiplication is not commutative! $\mathbf{AB} \neq \mathbf{BA}$

**Matrix-Vector Multiplication:**
$$\mathbf{Av} = \begin{bmatrix} a_{11} & a_{12} & \cdots & a_{1n} \\ a_{21} & a_{22} & \cdots & a_{2n} \\ \vdots & \vdots & \ddots & \vdots \\ a_{m1} & a_{m2} & \cdots & a_{mn} \end{bmatrix} \begin{bmatrix} v_1 \\ v_2 \\ \vdots \\ v_n \end{bmatrix} = \begin{bmatrix} \sum_{j=1}^{n} a_{1j}v_j \\ \sum_{j=1}^{n} a_{2j}v_j \\ \vdots \\ \sum_{j=1}^{n} a_{mj}v_j \end{bmatrix}$$

### Special Matrices

**Identity Matrix:**
$$\mathbf{I} = \begin{bmatrix} 1 & 0 & \cdots & 0 \\ 0 & 1 & \cdots & 0 \\ \vdots & \vdots & \ddots & \vdots \\ 0 & 0 & \cdots & 1 \end{bmatrix}$$

**Transpose:**
$$\mathbf{A}^T_{ij} = \mathbf{A}_{ji}$$

**Inverse:**
$$\mathbf{A}\mathbf{A}^{-1} = \mathbf{A}^{-1}\mathbf{A} = \mathbf{I}$$

### Python Implementation

```python
import numpy as np

# Create matrices
A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])
v = np.array([1, 2])

# Matrix operations
matrix_sum = A + B                    # Element-wise addition
matrix_product = np.dot(A, B)         # Matrix multiplication
matrix_vector = np.dot(A, v)          # Matrix-vector multiplication

# Special operations
transpose = A.T                       # Transpose
identity = np.eye(2)                  # 2x2 identity matrix
inverse = np.linalg.inv(A)            # Matrix inverse

print(f"Matrix sum:\n{matrix_sum}")
print(f"Matrix product:\n{matrix_product}")
print(f"Matrix-vector product: {matrix_vector}")
print(f"Transpose:\n{transpose}")
print(f"Inverse:\n{inverse}")

# Verify inverse
verification = np.dot(A, inverse)
print(f"A * A^(-1):\n{verification}")
```

### Deep Learning Applications

1. **Weight Matrices**: Store connection weights between layers
2. **Data Matrices**: Rows are samples, columns are features
3. **Linear Transformations**: Each layer applies matrix multiplication
4. **Covariance Matrices**: Capture relationships between features

## 🧊 Tensors

### Definition
Tensors are generalizations of vectors and matrices to higher dimensions.

- **0-th order tensor**: Scalar (single number)
- **1st order tensor**: Vector
- **2nd order tensor**: Matrix
- **3rd order tensor**: 3D array
- **n-th order tensor**: n-dimensional array

### Tensor Operations

**Element-wise Operations:**
```python
import torch

# Create 3D tensors
A = torch.randn(2, 3, 4)  # 2x3x4 tensor
B = torch.randn(2, 3, 4)  # Same shape

# Element-wise operations
C = A + B          # Addition
D = A * B          # Element-wise multiplication
E = torch.sin(A)   # Apply function element-wise
```

**Matrix Multiplication in Tensors:**
```python
# Batch matrix multiplication
A = torch.randn(10, 3, 4)  # 10 matrices of size 3x4
B = torch.randn(10, 4, 5)  # 10 matrices of size 4x5
C = torch.bmm(A, B)        # Result: 10 matrices of size 3x5
```

**Broadcasting:**
```python
# Different sized tensors can be combined
A = torch.randn(3, 4)      # 3x4 matrix
b = torch.randn(4)         # Vector of length 4

C = A + b                  # b is broadcast to match A's shape
```

### Deep Learning Applications

1. **Input Data**: Images as 3D tensors (height × width × channels)
2. **Mini-batches**: 4D tensors (batch × channels × height × width)
3. **Hidden States**: Multi-dimensional representations
4. **Model Parameters**: High-dimensional parameter spaces

## 🔍 Key Concepts for Neural Networks

### 1. Linear Transformation

A linear layer in a neural network performs:
$$\mathbf{y} = \mathbf{Wx} + \mathbf{b}$$

Where:
- $\mathbf{x}$: Input vector (features)
- $\mathbf{W}$: Weight matrix (learned parameters)
- $\mathbf{b}$: Bias vector (learned parameters)
- $\mathbf{y}$: Output vector

**Example Calculation:**
```python
# Linear layer example
input_size = 4
output_size = 3
batch_size = 2

# Random input batch
X = torch.randn(batch_size, input_size)  # 2x4 matrix

# Layer parameters
W = torch.randn(input_size, output_size)  # 4x3 matrix
b = torch.randn(output_size)              # 3-element vector

# Forward pass
Y = torch.mm(X, W) + b  # Result: 2x3 matrix

print(f"Input shape: {X.shape}")
print(f"Weight shape: {W.shape}")
print(f"Output shape: {Y.shape}")
```

### 2. Eigenvalues and Eigenvectors

For a square matrix $\mathbf{A}$, an eigenvector $\mathbf{v}$ and eigenvalue $\lambda$ satisfy:
$$\mathbf{Av} = \lambda\mathbf{v}$$

**Applications in Deep Learning:**
- **Principal Component Analysis (PCA)**: Data dimensionality reduction
- **Spectral Normalization**: Controlling gradients in GANs
- **Understanding Network Dynamics**: Analyzing learning behavior

```python
# Eigenvalue decomposition
A = np.array([[4, 2], [1, 3]])
eigenvalues, eigenvectors = np.linalg.eig(A)

print(f"Eigenvalues: {eigenvalues}")
print(f"Eigenvectors:\n{eigenvectors}")

# Verify the eigenvalue equation
v1 = eigenvectors[:, 0]  # First eigenvector
lambda1 = eigenvalues[0]  # First eigenvalue

left_side = np.dot(A, v1)
right_side = lambda1 * v1

print(f"Av: {left_side}")
print(f"λv: {right_side}")
print(f"Equal? {np.allclose(left_side, right_side)}")
```

### 3. Matrix Decompositions

**Singular Value Decomposition (SVD):**
$$\mathbf{A} = \mathbf{U}\mathbf{\Sigma}\mathbf{V}^T$$

Where:
- $\mathbf{U}$: Left singular vectors
- $\mathbf{\Sigma}$: Diagonal matrix of singular values
- $\mathbf{V}^T$: Right singular vectors (transposed)

**Applications:**
- **Dimensionality Reduction**: Keeping only largest singular values
- **Matrix Completion**: Filling missing values
- **Regularization**: Low-rank approximations

```python
# SVD example
A = np.random.randn(5, 3)
U, s, Vt = np.linalg.svd(A, full_matrices=False)

# Reconstruct matrix
A_reconstructed = U @ np.diag(s) @ Vt

print(f"Original shape: {A.shape}")
print(f"U shape: {U.shape}")
print(f"s shape: {s.shape}")
print(f"Vt shape: {Vt.shape}")
print(f"Reconstruction error: {np.linalg.norm(A - A_reconstructed):.10f}")
```

## 🎯 Practical Applications

### 1. Batch Processing

Neural networks process multiple samples simultaneously:

```python
# Batch processing example
batch_size = 32
input_features = 784  # 28x28 flattened image
hidden_units = 128
output_classes = 10

# Simulate a batch of MNIST images
X_batch = torch.randn(batch_size, input_features)

# Layer 1: Input to Hidden
W1 = torch.randn(input_features, hidden_units)
b1 = torch.randn(hidden_units)
hidden = torch.mm(X_batch, W1) + b1  # (32, 128)

# Apply activation function
hidden_activated = torch.relu(hidden)

# Layer 2: Hidden to Output
W2 = torch.randn(hidden_units, output_classes)
b2 = torch.randn(output_classes)
output = torch.mm(hidden_activated, W2) + b2  # (32, 10)

print(f"Batch input shape: {X_batch.shape}")
print(f"Hidden layer shape: {hidden.shape}")
print(f"Final output shape: {output.shape}")
```

### 2. Gradient Computation

The gradient of a loss function with respect to weights:

```python
# Gradient computation example
def compute_gradients(X, y, W, b):
    """
    Compute gradients for a simple linear layer
    X: input data (batch_size, input_features)
    y: true labels (batch_size, output_features)
    W: weights (input_features, output_features)
    b: bias (output_features,)
    """
    # Forward pass
    predictions = torch.mm(X, W) + b
    
    # Loss (mean squared error)
    loss = torch.mean((predictions - y) ** 2)
    
    # Compute gradients manually
    batch_size = X.shape[0]
    error = predictions - y
    
    # Gradients
    dW = torch.mm(X.T, error) / batch_size
    db = torch.mean(error, dim=0)
    
    return loss, dW, db

# Example usage
X = torch.randn(100, 20)  # 100 samples, 20 features
y = torch.randn(100, 5)   # 100 samples, 5 outputs
W = torch.randn(20, 5)    # Weights
b = torch.randn(5)        # Bias

loss, grad_W, grad_b = compute_gradients(X, y, W, b)
print(f"Loss: {loss:.4f}")
print(f"Weight gradient shape: {grad_W.shape}")
print(f"Bias gradient shape: {grad_b.shape}")
```

## 📊 Computational Complexity

Understanding the computational cost of operations:

| Operation | Input Shapes | Output Shape | Complexity |
|-----------|-------------|--------------|------------|
| Vector Addition | (n,) + (n,) | (n,) | O(n) |
| Dot Product | (n,) · (n,) | scalar | O(n) |
| Matrix-Vector | (m,n) × (n,) | (m,) | O(mn) |
| Matrix-Matrix | (m,k) × (k,n) | (m,n) | O(mkn) |

**Memory Considerations:**
- **Forward Pass**: Store activations for backpropagation
- **Backward Pass**: Compute and store gradients
- **Large Models**: May require gradient checkpointing

## 🧠 Intuitive Understanding

### Why Matrix Multiplication?

1. **Weighted Combinations**: Each output is a weighted sum of inputs
2. **Parallel Processing**: Process entire batches simultaneously
3. **Linear Transformations**: Rotate, scale, and translate data
4. **Feature Mixing**: Combine different input features

### Geometric Interpretation

- **Vectors**: Points in high-dimensional space
- **Matrix Multiplication**: Rotation and scaling transformations
- **Neural Networks**: Series of geometric transformations
- **Learning**: Finding the right transformations to separate classes

---

*Next: Explore Calculus to understand how neural networks learn through optimization.*