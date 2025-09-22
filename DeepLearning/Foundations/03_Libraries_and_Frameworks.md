# Deep Learning Libraries and Frameworks

## 🛠️ Overview

Deep learning frameworks provide high-level APIs that make it easier to build, train, and deploy neural networks. They handle the complex mathematics, GPU acceleration, and optimization automatically.

## 🔥 PyTorch

PyTorch is a dynamic, research-friendly framework developed by Facebook's AI Research lab.

### Key Features

- **Dynamic Computation Graphs**: Build graphs on-the-fly
- **Pythonic**: Natural Python syntax and debugging
- **Research Friendly**: Easy to experiment and prototype
- **Strong GPU Support**: Seamless CPU/GPU switching

### Installation

```bash
# CPU version
pip install torch torchvision torchaudio

# GPU version (CUDA 11.8)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### Basic Example

```python
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

# Define a simple neural network
class SimpleNet(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(SimpleNet, self).__init__()
        self.layer1 = nn.Linear(input_size, hidden_size)
        self.layer2 = nn.Linear(hidden_size, output_size)
        
    def forward(self, x):
        x = F.relu(self.layer1(x))
        x = self.layer2(x)
        return x

# Create model
model = SimpleNet(784, 128, 10)

# Define loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Training step
def train_step(model, data, target):
    optimizer.zero_grad()           # Clear gradients
    output = model(data)            # Forward pass
    loss = criterion(output, target) # Compute loss
    loss.backward()                 # Backward pass
    optimizer.step()                # Update weights
    return loss.item()
```

### Key PyTorch Components

**Tensors**: Multi-dimensional arrays with GPU support
```python
import torch

# Create tensors
x = torch.randn(3, 4)  # 3x4 random tensor
y = torch.zeros(3, 4)  # 3x4 zero tensor
z = torch.ones(3, 4)   # 3x4 ones tensor

# GPU operations
if torch.cuda.is_available():
    x = x.cuda()  # Move to GPU
    x = x.cpu()   # Move back to CPU
```

**Autograd**: Automatic differentiation
```python
# Enable gradient tracking
x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
y = x ** 2
z = y.sum()

# Compute gradients
z.backward()
print(x.grad)  # dz/dx = 2x = [2., 4., 6.]
```

## 🧠 TensorFlow/Keras

TensorFlow is Google's production-ready framework with Keras as its high-level API.

### Key Features

- **Production Ready**: Excellent deployment tools
- **Ecosystem**: TensorBoard, TensorFlow Serving, TensorFlow Lite
- **Static Graphs**: Better optimization for production
- **Keras Integration**: High-level, user-friendly API

### Installation

```bash
# CPU version
pip install tensorflow

# GPU version (if you have CUDA installed)
pip install tensorflow-gpu
```

### Basic Example

```python
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# Define model using Sequential API
model = keras.Sequential([
    layers.Dense(128, activation='relu', input_shape=(784,)),
    layers.Dropout(0.2),
    layers.Dense(10, activation='softmax')
])

# Compile model
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Model summary
model.summary()

# Training
history = model.fit(
    x_train, y_train,
    epochs=10,
    batch_size=32,
    validation_split=0.2,
    verbose=1
)
```

### Functional API

```python
# More flexible model definition
inputs = keras.Input(shape=(784,))
x = layers.Dense(128, activation='relu')(inputs)
x = layers.Dropout(0.2)(x)
outputs = layers.Dense(10, activation='softmax')(x)

model = keras.Model(inputs=inputs, outputs=outputs)
```

## ⚡ JAX

JAX is a newer framework focused on high-performance computing and functional programming.

### Key Features

- **XLA Compilation**: Extremely fast execution
- **Functional Programming**: Pure functions and immutability
- **Auto-vectorization**: Automatic batch processing
- **Research Applications**: Popular in research

### Example

```python
import jax.numpy as jnp
from jax import grad, jit, vmap
import jax.random as random

# Define a simple function
def predict(params, x):
    return jnp.dot(x, params['weights']) + params['bias']

# Compute gradients
grad_predict = grad(predict)

# JIT compilation for speed
fast_predict = jit(predict)
```

## 📊 Framework Comparison

| Feature | PyTorch | TensorFlow/Keras | JAX |
|---------|---------|------------------|-----|
| **Learning Curve** | Moderate | Easy | Steep |
| **Research** | Excellent | Good | Excellent |
| **Production** | Good | Excellent | Moderate |
| **Community** | Large | Largest | Growing |
| **Debugging** | Easy | Moderate | Hard |
| **Performance** | High | High | Highest |

## 🏁 Getting Started - Choosing a Framework

### For Beginners
**Recommendation: Keras/TensorFlow**
- Easy to learn
- Extensive documentation
- Large community support

### For Research
**Recommendation: PyTorch**
- Flexible and intuitive
- Dynamic graphs for experimentation
- Popular in academic community

### For High Performance
**Recommendation: JAX**
- Fastest execution
- Best for large-scale computations
- Cutting-edge research

## 🚀 Practical Example: Complete Workflow

Let's implement the same neural network in both PyTorch and TensorFlow:

### PyTorch Implementation

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np

# Generate sample data
X = torch.randn(1000, 20)
y = torch.randint(0, 2, (1000,))

# Create dataset and dataloader
dataset = TensorDataset(X, y)
dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

# Define model
class BinaryClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(20, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        return self.network(x)

# Training
model = BinaryClassifier()
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters())

for epoch in range(10):
    for batch_x, batch_y in dataloader:
        optimizer.zero_grad()
        predictions = model(batch_x).squeeze()
        loss = criterion(predictions, batch_y.float())
        loss.backward()
        optimizer.step()
```

### TensorFlow/Keras Implementation

```python
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np

# Generate sample data
X = np.random.randn(1000, 20)
y = np.random.randint(0, 2, (1000,))

# Define model
model = keras.Sequential([
    layers.Dense(64, activation='relu', input_shape=(20,)),
    layers.Dropout(0.2),
    layers.Dense(32, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])

# Compile model
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# Train model
history = model.fit(
    X, y,
    epochs=10,
    batch_size=32,
    validation_split=0.2,
    verbose=1
)
```

## 🎯 Best Practices

### 1. Code Organization
```python
# Organize your code into modules
# models.py
# training.py
# data.py
# utils.py
```

### 2. Reproducibility
```python
# Set random seeds
torch.manual_seed(42)
np.random.seed(42)
tf.random.set_seed(42)
```

### 3. GPU Usage
```python
# PyTorch
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)

# TensorFlow
with tf.device('/GPU:0'):
    # Your model operations
    pass
```

### 4. Model Saving/Loading
```python
# PyTorch
torch.save(model.state_dict(), 'model.pth')
model.load_state_dict(torch.load('model.pth'))

# TensorFlow
model.save('model.h5')
model = keras.models.load_model('model.h5')
```

## 📚 Additional Tools

### Visualization
- **TensorBoard**: Visualize training metrics
- **Weights & Biases**: Experiment tracking
- **Matplotlib/Seaborn**: Custom visualizations

### Data Processing
- **NumPy**: Numerical computations
- **Pandas**: Data manipulation
- **OpenCV**: Image processing
- **NLTK/spaCy**: Text processing

### Deployment
- **TorchServe**: PyTorch model serving
- **TensorFlow Serving**: TensorFlow model serving
- **ONNX**: Model format for interoperability
- **Docker**: Containerization

---

*Next: Dive into the Mathematics section to understand the theory behind these frameworks.*