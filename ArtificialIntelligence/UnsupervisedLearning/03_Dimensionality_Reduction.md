# 📐 Dimensionality Reduction

## 📋 Overview

Dimensionality reduction is the process of reducing the number of features in a dataset while preserving as much relevant information as possible. It's crucial for visualization, noise reduction, and solving the curse of dimensionality.

## 🎯 Learning Objectives

- **Understand** the curse of dimensionality and its implications
- **Master** linear dimensionality reduction techniques (PCA, LDA)
- **Explore** non-linear methods (t-SNE, UMAP, Autoencoders)
- **Apply** dimensionality reduction for preprocessing and visualization
- **Evaluate** the quality of dimensionality reduction

## 🚨 The Curse of Dimensionality

### Problems with High-Dimensional Data

1. **Sparsity**: Data becomes sparse in high-dimensional space
2. **Distance Concentration**: All points become equidistant
3. **Computational Complexity**: Exponential growth in computation
4. **Overfitting**: Models become prone to overfitting
5. **Visualization**: Impossible to visualize beyond 3D

### Mathematical Intuition

In high dimensions, the volume of a hypersphere compared to a hypercube approaches zero:

$$\lim_{d \to \infty} \frac{V_{\text{sphere}}}{V_{\text{cube}}} = \lim_{d \to \infty} \frac{\pi^{d/2}/\Gamma(d/2+1)}{2^d} = 0$$

### Demonstration

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification

def demonstrate_curse_of_dimensionality():
    dimensions = [2, 5, 10, 20, 50, 100]
    n_samples = 1000
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.ravel()
    
    for i, d in enumerate(dimensions):
        # Generate random points in d-dimensional unit hypercube
        points = np.random.uniform(-1, 1, (n_samples, d))
        
        # Calculate distances from origin
        distances = np.linalg.norm(points, axis=1)
        
        # Plot histogram of distances
        axes[i].hist(distances, bins=50, alpha=0.7, density=True)
        axes[i].set_title(f'Dimension: {d}')
        axes[i].set_xlabel('Distance from Origin')
        axes[i].set_ylabel('Density')
        axes[i].axvline(distances.mean(), color='red', linestyle='--', 
                       label=f'Mean: {distances.mean():.2f}')
        axes[i].legend()
    
    plt.tight_layout()
    plt.suptitle('Distance Distribution in High Dimensions', y=1.02)
    plt.show()
    
    # Show how variance in distances decreases
    variances = []
    for d in range(1, 101):
        points = np.random.uniform(-1, 1, (1000, d))
        distances = np.linalg.norm(points, axis=1)
        variances.append(np.var(distances))
    
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, 101), variances)
    plt.xlabel('Dimensions')
    plt.ylabel('Variance in Distances')
    plt.title('Distance Variance vs Dimensionality')
    plt.grid(True, alpha=0.3)
    plt.show()

demonstrate_curse_of_dimensionality()
```

## 🔍 Principal Component Analysis (PCA)

### Mathematical Foundation

PCA finds orthogonal directions (principal components) that maximize variance in the data.

#### Objective Function
Maximize the variance of projected data:
$$\max_{w: ||w||=1} \text{Var}(X^T w) = \max_{w: ||w||=1} w^T \Sigma w$$

Where $\Sigma$ is the covariance matrix of $X$.

#### Solution via Eigendecomposition
The principal components are eigenvectors of the covariance matrix:
$$\Sigma w_i = \lambda_i w_i$$

Eigenvalues $\lambda_i$ represent the variance explained by each component.

### Step-by-Step Algorithm

1. **Center the data**: $X' = X - \mu$
2. **Compute covariance matrix**: $\Sigma = \frac{1}{n-1}X'^T X'$
3. **Find eigenvalues and eigenvectors**: $\Sigma W = W\Lambda$
4. **Sort by eigenvalues**: Order components by decreasing variance
5. **Project data**: $Y = X' W_k$ (using first $k$ components)

### Implementation from Scratch

```python
class PCA_Custom:
    def __init__(self, n_components=None):
        self.n_components = n_components
        
    def fit(self, X):
        # Center the data
        self.mean_ = np.mean(X, axis=0)
        X_centered = X - self.mean_
        
        # Compute covariance matrix
        cov_matrix = np.cov(X_centered.T)
        
        # Eigendecomposition
        eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
        
        # Sort by eigenvalues (descending)
        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]
        
        # Store components
        if self.n_components is None:
            self.n_components = len(eigenvalues)
        
        self.components_ = eigenvectors[:, :self.n_components].T
        self.explained_variance_ = eigenvalues[:self.n_components]
        self.explained_variance_ratio_ = self.explained_variance_ / np.sum(eigenvalues)
        
        return self
    
    def transform(self, X):
        X_centered = X - self.mean_
        return X_centered @ self.components_.T
    
    def fit_transform(self, X):
        return self.fit(X).transform(X)
    
    def inverse_transform(self, X_transformed):
        return X_transformed @ self.components_ + self.mean_

# Example usage and visualization
def demonstrate_pca():
    # Generate sample data
    np.random.seed(42)
    mean = [0, 0]
    cov = [[3, 1.5], [1.5, 1]]
    X = np.random.multivariate_normal(mean, cov, 200)
    
    # Apply PCA
    pca = PCA_Custom(n_components=2)
    X_pca = pca.fit_transform(X)
    
    # Plotting
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Original data
    axes[0].scatter(X[:, 0], X[:, 1], alpha=0.6)
    axes[0].set_title('Original Data')
    axes[0].set_xlabel('Feature 1')
    axes[0].set_ylabel('Feature 2')
    axes[0].grid(True, alpha=0.3)
    axes[0].axis('equal')
    
    # Original data with principal components
    axes[1].scatter(X[:, 0], X[:, 1], alpha=0.6)
    
    # Plot principal components
    for i, (component, variance) in enumerate(zip(pca.components_, pca.explained_variance_)):
        axes[1].arrow(pca.mean_[0], pca.mean_[1], 
                     component[0]*np.sqrt(variance)*2, 
                     component[1]*np.sqrt(variance)*2,
                     head_width=0.1, head_length=0.1, 
                     fc=f'C{i}', ec=f'C{i}', linewidth=2,
                     label=f'PC{i+1} ({pca.explained_variance_ratio_[i]:.1%})')
    
    axes[1].set_title('Data with Principal Components')
    axes[1].set_xlabel('Feature 1')
    axes[1].set_ylabel('Feature 2')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    axes[1].axis('equal')
    
    # Transformed data
    axes[2].scatter(X_pca[:, 0], X_pca[:, 1], alpha=0.6)
    axes[2].set_title('PCA-Transformed Data')
    axes[2].set_xlabel('First Principal Component')
    axes[2].set_ylabel('Second Principal Component')
    axes[2].grid(True, alpha=0.3)
    axes[2].axis('equal')
    
    plt.tight_layout()
    plt.show()
    
    # Explained variance plot
    plt.figure(figsize=(10, 6))
    plt.subplot(1, 2, 1)
    plt.bar(range(1, len(pca.explained_variance_ratio_) + 1), 
            pca.explained_variance_ratio_)
    plt.xlabel('Principal Component')
    plt.ylabel('Explained Variance Ratio')
    plt.title('Variance Explained by Each Component')
    
    plt.subplot(1, 2, 2)
    cumsum_variance = np.cumsum(pca.explained_variance_ratio_)
    plt.plot(range(1, len(cumsum_variance) + 1), cumsum_variance, 'bo-')
    plt.xlabel('Number of Components')
    plt.ylabel('Cumulative Explained Variance')
    plt.title('Cumulative Explained Variance')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

demonstrate_pca()
```

### Choosing Number of Components

#### 1. **Explained Variance Threshold**
```python
def select_components_by_variance(pca, threshold=0.95):
    cumsum_variance = np.cumsum(pca.explained_variance_ratio_)
    n_components = np.argmax(cumsum_variance >= threshold) + 1
    return n_components
```

#### 2. **Elbow Method**
```python
def elbow_method_pca(X, max_components=None):
    if max_components is None:
        max_components = min(X.shape)
    
    explained_variances = []
    for n in range(1, max_components + 1):
        pca = PCA_Custom(n_components=n)
        pca.fit(X)
        explained_variances.append(np.sum(pca.explained_variance_ratio_))
    
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, max_components + 1), explained_variances, 'bo-')
    plt.xlabel('Number of Components')
    plt.ylabel('Cumulative Explained Variance')
    plt.title('Elbow Method for PCA')
    plt.grid(True, alpha=0.3)
    plt.show()
    
    return explained_variances
```

## 🎭 t-SNE (t-Distributed Stochastic Neighbor Embedding)

### Purpose and Intuition

t-SNE is designed for visualization by preserving local neighborhood structure. It converts similarities between data points to joint probabilities and minimizes the divergence between high and low-dimensional representations.

### Mathematical Foundation

#### High-Dimensional Similarities
$$p_{j|i} = \frac{\exp(-||x_i - x_j||^2 / 2\sigma_i^2)}{\sum_{k \neq i} \exp(-||x_i - x_k||^2 / 2\sigma_i^2)}$$

$$p_{ij} = \frac{p_{j|i} + p_{i|j}}{2n}$$

#### Low-Dimensional Similarities
$$q_{ij} = \frac{(1 + ||y_i - y_j||^2)^{-1}}{\sum_{k \neq l}(1 + ||y_k - y_l||^2)^{-1}}$$

#### Objective Function
Minimize Kullback-Leibler divergence:
$$C = KL(P||Q) = \sum_{i,j} p_{ij} \log \frac{p_{ij}}{q_{ij}}$$

### Implementation and Usage

```python
from sklearn.manifold import TSNE
from sklearn.datasets import load_digits, load_wine

def demonstrate_tsne():
    # Load dataset
    digits = load_digits()
    X, y = digits.data, digits.target
    
    # Apply different dimensionality reduction techniques
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # Original high-dimensional visualization (first 2 features)
    axes[0, 0].scatter(X[:, 0], X[:, 1], c=y, cmap='tab10', alpha=0.6)
    axes[0, 0].set_title('Original Data (First 2 Features)')
    
    # PCA
    pca = PCA_Custom(n_components=2)
    X_pca = pca.fit_transform(X)
    axes[0, 1].scatter(X_pca[:, 0], X_pca[:, 1], c=y, cmap='tab10', alpha=0.6)
    axes[0, 1].set_title('PCA')
    
    # t-SNE with different perplexities
    perplexities = [5, 30, 50]
    for i, perplexity in enumerate(perplexities):
        tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42, 
                   learning_rate=200, n_iter=1000)
        X_tsne = tsne.fit_transform(X)
        
        row = 0 if i == 2 else 1
        col = 2 if i == 2 else i
        
        axes[row, col].scatter(X_tsne[:, 0], X_tsne[:, 1], c=y, cmap='tab10', alpha=0.6)
        axes[row, col].set_title(f't-SNE (perplexity={perplexity})')
    
    # Remove empty subplot
    axes[1, 2].remove()
    
    plt.tight_layout()
    plt.show()

def compare_dimensionality_reduction_methods():
    # Generate different types of data
    from sklearn.datasets import make_swiss_roll, make_s_curve
    
    datasets = [
        make_swiss_roll(n_samples=1000, noise=0.1, random_state=42),
        make_s_curve(n_samples=1000, noise=0.1, random_state=42)
    ]
    
    dataset_names = ['Swiss Roll', 'S-Curve']
    
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    
    for row, ((X, color), name) in enumerate(zip(datasets, dataset_names)):
        # Original 3D data
        ax = fig.add_subplot(2, 4, row*4 + 1, projection='3d')
        ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=color, cmap='viridis')
        ax.set_title(f'{name} (3D)')
        
        # PCA
        pca = PCA_Custom(n_components=2)
        X_pca = pca.fit_transform(X)
        axes[row, 1].scatter(X_pca[:, 0], X_pca[:, 1], c=color, cmap='viridis')
        axes[row, 1].set_title('PCA')
        
        # t-SNE
        tsne = TSNE(n_components=2, random_state=42)
        X_tsne = tsne.fit_transform(X)
        axes[row, 2].scatter(X_tsne[:, 0], X_tsne[:, 1], c=color, cmap='viridis')
        axes[row, 2].set_title('t-SNE')
        
        # UMAP (if available)
        try:
            import umap
            reducer = umap.UMAP(random_state=42)
            X_umap = reducer.fit_transform(X)
            axes[row, 3].scatter(X_umap[:, 0], X_umap[:, 1], c=color, cmap='viridis')
            axes[row, 3].set_title('UMAP')
        except ImportError:
            axes[row, 3].text(0.5, 0.5, 'UMAP not available\npip install umap-learn', 
                             ha='center', va='center', transform=axes[row, 3].transAxes)
            axes[row, 3].set_title('UMAP (Not Available)')
    
    plt.tight_layout()
    plt.show()

demonstrate_tsne()
compare_dimensionality_reduction_methods()
```

### t-SNE Parameters and Best Practices

#### Key Parameters
- **perplexity**: Balance between local and global structure (5-50)
- **learning_rate**: Step size for optimization (10-1000)
- **n_iter**: Number of optimization iterations (250-1000)

#### Best Practices
1. **Preprocessing**: Scale data, apply PCA if very high-dimensional
2. **Perplexity**: Start with 30, adjust based on dataset size
3. **Multiple runs**: Different random seeds can give different results
4. **Interpretation**: Distances in t-SNE space are not meaningful

## 🗺️ UMAP (Uniform Manifold Approximation and Projection)

### Advantages over t-SNE

1. **Preserves global structure** better than t-SNE
2. **Faster** on large datasets
3. **Deterministic** results with fixed random seed
4. **Better preservation** of distances

### Key Parameters

- **n_neighbors**: Size of local neighborhood (2-100)
- **min_dist**: Minimum distance between points in embedding (0.0-0.99)
- **metric**: Distance metric to use

```python
# UMAP example (requires: pip install umap-learn)
try:
    import umap
    
    def demonstrate_umap():
        # Load dataset
        wine = load_wine()
        X, y = wine.data, wine.target
        
        # Different UMAP parameters
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.ravel()
        
        n_neighbors_values = [5, 15, 50]
        min_dist_values = [0.1, 0.5]
        
        plot_idx = 0
        for min_dist in min_dist_values:
            for n_neighbors in n_neighbors_values:
                reducer = umap.UMAP(n_neighbors=n_neighbors, 
                                  min_dist=min_dist, 
                                  random_state=42)
                X_umap = reducer.fit_transform(X)
                
                axes[plot_idx].scatter(X_umap[:, 0], X_umap[:, 1], 
                                     c=y, cmap='viridis', alpha=0.6)
                axes[plot_idx].set_title(f'UMAP (neighbors={n_neighbors}, min_dist={min_dist})')
                plot_idx += 1
        
        plt.tight_layout()
        plt.show()
    
    demonstrate_umap()
    
except ImportError:
    print("UMAP not available. Install with: pip install umap-learn")
```

## 🏗️ Autoencoders for Dimensionality Reduction

### Concept

Autoencoders learn non-linear dimensionality reduction by training a neural network to reconstruct input data through a bottleneck layer.

### Architecture

```
Input → Encoder → Bottleneck → Decoder → Output
 784      128       32        128      784
```

### Implementation

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

class Autoencoder(nn.Module):
    def __init__(self, input_dim, encoding_dim):
        super(Autoencoder, self).__init__()
        
        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, encoding_dim),
            nn.ReLU()
        )
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(encoding_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, input_dim),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded
    
    def encode(self, x):
        return self.encoder(x)

def train_autoencoder(X, encoding_dim=32, epochs=100, batch_size=32):
    # Prepare data
    X_tensor = torch.FloatTensor(X)
    dataset = TensorDataset(X_tensor, X_tensor)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    # Initialize model
    model = Autoencoder(X.shape[1], encoding_dim)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # Training loop
    losses = []
    for epoch in range(epochs):
        epoch_loss = 0
        for batch_X, _ in dataloader:
            optimizer.zero_grad()
            
            # Forward pass
            reconstructed = model(batch_X)
            loss = criterion(reconstructed, batch_X)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
        
        losses.append(epoch_loss / len(dataloader))
        
        if epoch % 20 == 0:
            print(f'Epoch [{epoch}/{epochs}], Loss: {losses[-1]:.4f}')
    
    return model, losses

# Example usage
def demonstrate_autoencoder():
    # Generate sample data
    X, y = make_classification(n_samples=1000, n_features=20, n_classes=3, 
                              n_clusters_per_class=1, random_state=42)
    
    # Normalize data
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Train autoencoder
    model, losses = train_autoencoder(X_scaled, encoding_dim=2, epochs=100)
    
    # Get encoded representations
    with torch.no_grad():
        X_encoded = model.encode(torch.FloatTensor(X_scaled)).numpy()
    
    # Visualize results
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # Training loss
    axes[0].plot(losses)
    axes[0].set_title('Training Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('MSE Loss')
    axes[0].grid(True, alpha=0.3)
    
    # Original data (first 2 features)
    axes[1].scatter(X_scaled[:, 0], X_scaled[:, 1], c=y, cmap='viridis', alpha=0.6)
    axes[1].set_title('Original Data (First 2 Features)')
    
    # Encoded data
    axes[2].scatter(X_encoded[:, 0], X_encoded[:, 1], c=y, cmap='viridis', alpha=0.6)
    axes[2].set_title('Autoencoder Embedding (2D)')
    
    plt.tight_layout()
    plt.show()

# Note: This requires PyTorch. Uncomment if available.
# demonstrate_autoencoder()
```

## 📊 Evaluation Metrics

### 1. **Reconstruction Error**
For methods that can reconstruct original data:

```python
def reconstruction_error(X_original, X_reconstructed):
    return np.mean((X_original - X_reconstructed) ** 2)
```

### 2. **Trustworthiness**
Measures how well local neighborhoods are preserved:

```python
from sklearn.neighbors import NearestNeighbors

def trustworthiness(X_high, X_low, k=5):
    n_samples = X_high.shape[0]
    
    # Find k-nearest neighbors in high-dimensional space
    nbrs_high = NearestNeighbors(n_neighbors=k+1).fit(X_high)
    _, indices_high = nbrs_high.kneighbors(X_high)
    
    # Find k-nearest neighbors in low-dimensional space
    nbrs_low = NearestNeighbors(n_neighbors=k+1).fit(X_low)
    _, indices_low = nbrs_low.kneighbors(X_low)
    
    # Calculate trustworthiness
    trustworthiness_sum = 0
    for i in range(n_samples):
        # Neighbors in high-dim (excluding self)
        neighbors_high = set(indices_high[i][1:])
        # Neighbors in low-dim (excluding self)
        neighbors_low = set(indices_low[i][1:])
        
        # Points that are neighbors in low-dim but not in high-dim
        false_neighbors = neighbors_low - neighbors_high
        
        for j in false_neighbors:
            # Rank of j in high-dimensional space from point i
            rank_high = np.where(indices_high[i] == j)[0]
            if len(rank_high) > 0:
                trustworthiness_sum += max(0, rank_high[0] - k)
    
    trustworthiness_score = 1 - (2 / (n_samples * k * (2 * n_samples - 3 * k - 1))) * trustworthiness_sum
    return trustworthiness_score
```

### 3. **Explained Variance Ratio**
For linear methods like PCA:

```python
def explained_variance_ratio(eigenvalues):
    return eigenvalues / np.sum(eigenvalues)
```

## 🎯 Choosing the Right Method

### Decision Framework

| Use Case | Method | Why |
|----------|--------|-----|
| **Linear relationships** | PCA, LDA | Fast, interpretable |
| **Visualization** | t-SNE, UMAP | Preserves local structure |
| **Feature extraction** | PCA, Autoencoders | Reduces noise |
| **Non-linear manifolds** | UMAP, Autoencoders | Captures complex patterns |
| **Supervised reduction** | LDA | Uses class information |

### Comparison Table

| Method | Linear | Preserves Distances | Good for Visualization | Scalable |
|--------|--------|--------------------|-----------------------|----------|
| **PCA** | ✅ | Global | ❌ | ✅ |
| **t-SNE** | ❌ | Local | ✅ | ❌ |
| **UMAP** | ❌ | Local + Global | ✅ | ✅ |
| **Autoencoders** | ❌ | Depends | ✅ | ✅ |
| **LDA** | ✅ | Class-aware | ✅ | ✅ |

## 🛠️ Practical Guidelines

### 1. **Data Preprocessing**
```python
# Always scale your data
from sklearn.preprocessing import StandardScaler, MinMaxScaler

# For PCA (sensitive to scale)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# For neural networks (bounded activation)
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)
```

### 2. **Choosing Number of Components**
```python
def choose_components(X, method='pca', threshold=0.95):
    if method == 'pca':
        pca = PCA_Custom()
        pca.fit(X)
        cumsum = np.cumsum(pca.explained_variance_ratio_)
        n_components = np.argmax(cumsum >= threshold) + 1
        return n_components
    elif method == 'elbow':
        # Implement elbow method
        pass
```

### 3. **Pipeline Integration**
```python
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

# Create pipeline with dimensionality reduction
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('pca', PCA_Custom(n_components=0.95)),  # Keep 95% variance
    ('classifier', RandomForestClassifier())
])

pipeline.fit(X_train, y_train)
```

## 🚀 Advanced Topics

### 1. **Kernel PCA**
Non-linear extension of PCA using kernel trick.

### 2. **Sparse PCA**
Encourages sparsity in principal components for interpretability.

### 3. **Incremental PCA**
Memory-efficient PCA for large datasets.

### 4. **Variational Autoencoders**
Probabilistic autoencoders for generative modeling.

## 📚 Further Reading

- "The Elements of Statistical Learning" - Hastie, Tibshirani, Friedman
- "Pattern Recognition and Machine Learning" - Christopher Bishop
- Original t-SNE paper - van der Maaten & Hinton (2008)
- UMAP paper - McInnes, Healy & Melville (2018)

## 🔗 Next Steps

1. **Practice**: Apply different methods to various datasets
2. **Experiment**: Tune parameters and compare results
3. **Combine**: Use dimensionality reduction in ML pipelines
4. **Visualize**: Create compelling data visualizations

---

**Ready to reduce dimensions and reveal hidden structure? Let's compress! 📐**