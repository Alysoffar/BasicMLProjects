# 🎯 Clustering Algorithms

## 📋 Overview

Clustering is the task of grouping similar data points together while keeping dissimilar points apart. It's one of the most fundamental and widely-used unsupervised learning techniques, with applications ranging from customer segmentation to gene analysis.

## 🎯 Learning Objectives

- **Understand** different clustering paradigms and their use cases
- **Implement** clustering algorithms from scratch
- **Apply** clustering to real-world datasets
- **Evaluate** clustering quality using various metrics
- **Choose** the right algorithm for your specific problem

## 🔍 Types of Clustering

### 1. **Partitional Clustering**
Divides data into non-overlapping clusters where each point belongs to exactly one cluster.

**Examples**: K-means, K-medoids, Fuzzy C-means

### 2. **Hierarchical Clustering**
Creates a tree-like structure of clusters that can be viewed at different levels of granularity.

**Examples**: Agglomerative clustering, Divisive clustering

### 3. **Density-Based Clustering**
Groups together points in high-density regions and identifies outliers in low-density areas.

**Examples**: DBSCAN, OPTICS, Mean Shift

### 4. **Distribution-Based Clustering**
Assumes data comes from a mixture of probability distributions.

**Examples**: Gaussian Mixture Models, Expectation-Maximization

## 🚀 K-Means Clustering

### Mathematical Foundation

K-means minimizes the within-cluster sum of squares (WCSS):

$$J = \sum_{i=1}^{k} \sum_{x \in C_i} ||x - \mu_i||^2$$

Where:
- $k$ = number of clusters
- $C_i$ = cluster $i$
- $\mu_i$ = centroid of cluster $i$

### Algorithm Steps

1. **Initialize**: Choose $k$ and place centroids randomly
2. **Assignment**: Assign each point to nearest centroid
3. **Update**: Move centroids to center of assigned points
4. **Repeat**: Steps 2-3 until convergence

### Implementation from Scratch

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs

class KMeans:
    def __init__(self, k=3, max_iters=100, tol=1e-4):
        self.k = k
        self.max_iters = max_iters
        self.tol = tol
    
    def fit(self, X):
        # Initialize centroids randomly
        n_samples, n_features = X.shape
        self.centroids = np.random.randn(self.k, n_features)
        
        for iteration in range(self.max_iters):
            # Assign points to closest centroid
            distances = np.sqrt(((X - self.centroids[:, np.newaxis])**2).sum(axis=2))
            self.labels = np.argmin(distances, axis=0)
            
            # Update centroids
            new_centroids = np.array([X[self.labels == i].mean(axis=0) 
                                    for i in range(self.k)])
            
            # Check convergence
            if np.all(np.abs(self.centroids - new_centroids) < self.tol):
                break
                
            self.centroids = new_centroids
        
        return self
    
    def predict(self, X):
        distances = np.sqrt(((X - self.centroids[:, np.newaxis])**2).sum(axis=2))
        return np.argmin(distances, axis=0)
    
    def fit_predict(self, X):
        return self.fit(X).predict(X)

# Example usage
X, y_true = make_blobs(n_samples=300, centers=4, cluster_std=0.6, 
                       random_state=42)

# Fit K-means
kmeans = KMeans(k=4)
y_pred = kmeans.fit_predict(X)

# Visualize results
plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.scatter(X[:, 0], X[:, 1], c=y_true, cmap='viridis', alpha=0.6)
plt.title('True Clusters')

plt.subplot(1, 3, 2)
plt.scatter(X[:, 0], X[:, 1], c=y_pred, cmap='viridis', alpha=0.6)
plt.scatter(kmeans.centroids[:, 0], kmeans.centroids[:, 1], 
           c='red', marker='x', s=200, linewidths=3)
plt.title('K-means Results')

plt.subplot(1, 3, 3)
# Plot within-cluster sum of squares for different k values
wcss = []
K_range = range(1, 11)
for k in K_range:
    kmeans_temp = KMeans(k=k)
    kmeans_temp.fit(X)
    wcss.append(sum([np.sum((X[kmeans_temp.labels == i] - kmeans_temp.centroids[i])**2) 
                    for i in range(k)]))

plt.plot(K_range, wcss, 'bo-')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('WCSS')
plt.title('Elbow Method for Optimal k')
plt.show()
```

### Advantages and Disadvantages

**✅ Advantages:**
- Simple and fast algorithm
- Works well with spherical clusters
- Guaranteed convergence
- Memory efficient

**❌ Disadvantages:**
- Requires specifying number of clusters
- Sensitive to initialization and outliers
- Assumes spherical clusters of similar size
- Struggles with non-linear cluster boundaries

## 🌲 Hierarchical Clustering

### Agglomerative Clustering

Bottom-up approach that starts with individual points and merges clusters.

#### Algorithm Steps
1. Start with each point as its own cluster
2. Merge the two closest clusters
3. Repeat until desired number of clusters or all merged

#### Linkage Criteria

**Single Linkage**: Distance between closest points
$$d(C_i, C_j) = \min_{x \in C_i, y \in C_j} d(x, y)$$

**Complete Linkage**: Distance between farthest points
$$d(C_i, C_j) = \max_{x \in C_i, y \in C_j} d(x, y)$$

**Average Linkage**: Average distance between all pairs
$$d(C_i, C_j) = \frac{1}{|C_i| \cdot |C_j|} \sum_{x \in C_i} \sum_{y \in C_j} d(x, y)$$

**Ward Linkage**: Minimizes variance when merging
$$d(C_i, C_j) = \sqrt{\frac{2n_in_j}{n_i + n_j}} ||\mu_i - \mu_j||_2$$

### Implementation

```python
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering

class AgglomerativeClustering_Custom:
    def __init__(self, n_clusters=2, linkage='ward'):
        self.n_clusters = n_clusters
        self.linkage = linkage
    
    def fit(self, X):
        n_samples = X.shape[0]
        
        # Initialize distance matrix
        distances = np.zeros((n_samples, n_samples))
        for i in range(n_samples):
            for j in range(i+1, n_samples):
                distances[i, j] = distances[j, i] = np.linalg.norm(X[i] - X[j])
        
        # Initialize clusters (each point is its own cluster)
        clusters = [[i] for i in range(n_samples)]
        
        # Merge clusters until desired number reached
        while len(clusters) > self.n_clusters:
            min_dist = float('inf')
            merge_indices = None
            
            # Find closest clusters
            for i in range(len(clusters)):
                for j in range(i+1, len(clusters)):
                    dist = self._cluster_distance(clusters[i], clusters[j], distances)
                    if dist < min_dist:
                        min_dist = dist
                        merge_indices = (i, j)
            
            # Merge closest clusters
            i, j = merge_indices
            clusters[i].extend(clusters[j])
            del clusters[j]
        
        # Assign labels
        self.labels_ = np.zeros(n_samples, dtype=int)
        for cluster_id, cluster in enumerate(clusters):
            for point_id in cluster:
                self.labels_[point_id] = cluster_id
        
        return self
    
    def _cluster_distance(self, cluster1, cluster2, distances):
        if self.linkage == 'single':
            return min(distances[i, j] for i in cluster1 for j in cluster2)
        elif self.linkage == 'complete':
            return max(distances[i, j] for i in cluster1 for j in cluster2)
        elif self.linkage == 'average':
            return np.mean([distances[i, j] for i in cluster1 for j in cluster2])
        else:  # ward - simplified version
            return np.mean([distances[i, j] for i in cluster1 for j in cluster2])

# Example usage with dendrogram
X, _ = make_blobs(n_samples=50, centers=3, random_state=42)

# Create linkage matrix for dendrogram
linkage_matrix = linkage(X, method='ward')

# Plot dendrogram
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
dendrogram(linkage_matrix)
plt.title('Dendrogram')
plt.xlabel('Sample Index')
plt.ylabel('Distance')

# Fit agglomerative clustering
agg_clustering = AgglomerativeClustering(n_clusters=3, linkage='ward')
y_pred = agg_clustering.fit_predict(X)

plt.subplot(1, 3, 2)
plt.scatter(X[:, 0], X[:, 1], c=y_pred, cmap='viridis', alpha=0.6)
plt.title('Agglomerative Clustering Results')

# Compare different linkage methods
linkage_methods = ['ward', 'complete', 'average', 'single']
plt.subplot(1, 3, 3)
for i, method in enumerate(linkage_methods):
    agg = AgglomerativeClustering(n_clusters=3, linkage=method)
    labels = agg.fit_predict(X)
    silhouette_avg = silhouette_score(X, labels)
    plt.bar(i, silhouette_avg, alpha=0.7, label=method)

plt.xlabel('Linkage Method')
plt.ylabel('Silhouette Score')
plt.title('Linkage Method Comparison')
plt.legend()
plt.xticks(range(len(linkage_methods)), linkage_methods)
plt.show()
```

## 🎯 DBSCAN (Density-Based Spatial Clustering)

### Core Concepts

**Dense Region**: Area with many points within a small radius

**Core Point**: Point with at least `min_samples` neighbors within `eps` distance

**Border Point**: Non-core point within `eps` distance of a core point

**Outlier**: Point that is neither core nor border

### Algorithm Parameters

- **eps (ε)**: Maximum distance between two points to be neighbors
- **min_samples**: Minimum number of points to form a dense region

### Mathematical Definition

A point $p$ is a core point if:
$$|N_\epsilon(p)| \geq \text{min\_samples}$$

Where $N_\epsilon(p) = \{q \in D : \text{distance}(p,q) \leq \epsilon\}$

### Implementation

```python
from sklearn.neighbors import NearestNeighbors

class DBSCAN_Custom:
    def __init__(self, eps=0.5, min_samples=5):
        self.eps = eps
        self.min_samples = min_samples
    
    def fit_predict(self, X):
        n_samples = X.shape[0]
        
        # Find neighbors for each point
        nbrs = NearestNeighbors(radius=self.eps).fit(X)
        neighborhoods = nbrs.radius_neighbors(X, return_distance=False)
        
        # Initialize labels (-1 means unvisited)
        labels = np.full(n_samples, -1)
        cluster_id = 0
        
        for i in range(n_samples):
            if labels[i] != -1:  # Already processed
                continue
                
            neighbors = neighborhoods[i]
            
            if len(neighbors) < self.min_samples:  # Not a core point
                labels[i] = -1  # Mark as noise
                continue
            
            # Start new cluster
            labels[i] = cluster_id
            seed_set = list(neighbors)
            
            # Expand cluster
            j = 0
            while j < len(seed_set):
                neighbor = seed_set[j]
                
                if labels[neighbor] == -1:  # Was noise, now border point
                    labels[neighbor] = cluster_id
                elif labels[neighbor] == -1:  # Unvisited
                    labels[neighbor] = cluster_id
                    
                    # Check if neighbor is also core point
                    neighbor_neighbors = neighborhoods[neighbor]
                    if len(neighbor_neighbors) >= self.min_samples:
                        seed_set.extend(neighbor_neighbors)
                
                j += 1
            
            cluster_id += 1
        
        return labels

# Example usage with different datasets
def plot_dbscan_results():
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # Different datasets
    datasets = [
        make_blobs(n_samples=300, centers=4, cluster_std=0.6, random_state=42),
        make_circles(n_samples=300, noise=0.1, factor=0.6, random_state=42),
        make_moons(n_samples=300, noise=0.1, random_state=42)
    ]
    
    dataset_names = ['Blobs', 'Circles', 'Moons']
    
    for i, (X, y_true) in enumerate(datasets):
        # True clusters
        axes[0, i].scatter(X[:, 0], X[:, 1], c=y_true, cmap='viridis', alpha=0.6)
        axes[0, i].set_title(f'{dataset_names[i]} - True Clusters')
        
        # DBSCAN results
        dbscan = DBSCAN_Custom(eps=0.3, min_samples=10)
        y_pred = dbscan.fit_predict(X)
        
        # Color points by cluster (-1 is noise/outliers)
        unique_labels = set(y_pred)
        colors = plt.cm.Spectral(np.linspace(0, 1, len(unique_labels)))
        
        for k, col in zip(unique_labels, colors):
            if k == -1:
                col = 'black'  # Black for noise
            
            class_member_mask = (y_pred == k)
            xy = X[class_member_mask]
            axes[1, i].scatter(xy[:, 0], xy[:, 1], c=[col], alpha=0.6,
                             s=30 if k != -1 else 10)
        
        axes[1, i].set_title(f'{dataset_names[i]} - DBSCAN Results')
    
    plt.tight_layout()
    plt.show()

plot_dbscan_results()
```

### Advantages and Disadvantages

**✅ Advantages:**
- Finds clusters of arbitrary shape
- Automatically determines number of clusters
- Robust to outliers
- Can identify noise points

**❌ Disadvantages:**
- Sensitive to hyperparameters (eps, min_samples)
- Struggles with varying densities
- High-dimensional data challenges
- Memory intensive for large datasets

## 📊 Clustering Evaluation Metrics

### Internal Evaluation (No Ground Truth)

#### 1. **Silhouette Score**

Measures how similar a point is to its own cluster compared to other clusters:

$$s(i) = \frac{b(i) - a(i)}{\max(a(i), b(i))}$$

Where:
- $a(i)$ = average distance to points in same cluster
- $b(i)$ = average distance to points in nearest cluster

Range: [-1, 1], higher is better

```python
from sklearn.metrics import silhouette_score, silhouette_samples

def plot_silhouette_analysis(X, range_n_clusters):
    for n_clusters in range_n_clusters:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7))
        
        # Perform clustering
        kmeans = KMeans(k=n_clusters)
        cluster_labels = kmeans.fit_predict(X)
        
        # Calculate silhouette scores
        silhouette_avg = silhouette_score(X, cluster_labels)
        sample_silhouette_values = silhouette_samples(X, cluster_labels)
        
        # Plot silhouette plot
        y_lower = 10
        for i in range(n_clusters):
            cluster_silhouette_values = sample_silhouette_values[cluster_labels == i]
            cluster_silhouette_values.sort()
            
            size_cluster_i = cluster_silhouette_values.shape[0]
            y_upper = y_lower + size_cluster_i
            
            color = plt.cm.nipy_spectral(float(i) / n_clusters)
            ax1.fill_betweenx(np.arange(y_lower, y_upper),
                             0, cluster_silhouette_values,
                             facecolor=color, edgecolor=color, alpha=0.7)
            
            y_lower = y_upper + 10
        
        ax1.axvline(x=silhouette_avg, color="red", linestyle="--")
        ax1.set_title(f'Silhouette Plot (n_clusters = {n_clusters})')
        ax1.set_xlabel('Silhouette coefficient values')
        ax1.set_ylabel('Cluster label')
        
        # Plot actual clusters
        colors = plt.cm.nipy_spectral(cluster_labels.astype(float) / n_clusters)
        ax2.scatter(X[:, 0], X[:, 1], marker='.', s=30, c=colors, alpha=0.7)
        ax2.scatter(kmeans.centroids[:, 0], kmeans.centroids[:, 1],
                   marker='x', s=300, linewidths=3, color='red')
        ax2.set_title(f'Clustering (n_clusters = {n_clusters})')
        
        plt.suptitle(f'Silhouette Analysis (Average Score: {silhouette_avg:.3f})')
        plt.show()

# Example usage
X, _ = make_blobs(n_samples=500, centers=4, cluster_std=0.6, random_state=42)
plot_silhouette_analysis(X, [2, 3, 4, 5])
```

#### 2. **Calinski-Harabasz Index**

Ratio of between-cluster to within-cluster variance:

$$CH = \frac{tr(B_k)}{tr(W_k)} \times \frac{n-k}{k-1}$$

Where:
- $B_k$ = between-cluster variance matrix
- $W_k$ = within-cluster variance matrix
- $n$ = number of samples, $k$ = number of clusters

Higher values indicate better clustering.

#### 3. **Davies-Bouldin Index**

Average similarity ratio of each cluster with its most similar cluster:

$$DB = \frac{1}{k} \sum_{i=1}^{k} \max_{j \neq i} \left( \frac{\sigma_i + \sigma_j}{d(c_i, c_j)} \right)$$

Lower values indicate better clustering.

### External Evaluation (Ground Truth Available)

#### 1. **Adjusted Rand Index (ARI)**

Measures similarity between true and predicted clustering:

$$ARI = \frac{RI - E[RI]}{\max(RI) - E[RI]}$$

Range: [-1, 1], higher is better

#### 2. **Normalized Mutual Information (NMI)**

Measures information shared between clusterings:

$$NMI = \frac{MI(U,V)}{\sqrt{H(U) \times H(V)}}$$

Range: [0, 1], higher is better

## 🎯 Choosing the Right Algorithm

### Decision Framework

```python
def recommend_clustering_algorithm(data_properties):
    recommendations = []
    
    if data_properties['known_clusters']:
        if data_properties['spherical_clusters']:
            recommendations.append("K-means")
        else:
            recommendations.append("Spectral Clustering")
    
    if data_properties['arbitrary_shapes']:
        recommendations.append("DBSCAN")
        recommendations.append("Spectral Clustering")
    
    if data_properties['hierarchical_structure']:
        recommendations.append("Agglomerative Clustering")
    
    if data_properties['outliers_important']:
        recommendations.append("DBSCAN")
    
    if data_properties['soft_assignments']:
        recommendations.append("Gaussian Mixture Models")
    
    return recommendations

# Example usage
data_props = {
    'known_clusters': False,
    'spherical_clusters': False,
    'arbitrary_shapes': True,
    'hierarchical_structure': False,
    'outliers_important': True,
    'soft_assignments': False
}

print("Recommended algorithms:", recommend_clustering_algorithm(data_props))
```

### Algorithm Comparison Table

| Algorithm | Best For | Pros | Cons |
|-----------|----------|------|------|
| **K-means** | Spherical clusters, known k | Fast, simple | Assumes spherical clusters |
| **Hierarchical** | Exploring cluster structure | No need to specify k | Expensive O(n³) |
| **DBSCAN** | Arbitrary shapes, outliers | Finds any shape | Parameter sensitive |
| **GMM** | Soft assignments | Probabilistic | Assumes Gaussian |

## 🛠️ Practical Tips

### 1. **Data Preprocessing**
```python
# Always scale your data
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

### 2. **Parameter Selection**
```python
# Use domain knowledge and validation
# For DBSCAN, plot k-distance graph
def plot_k_distance(X, k=4):
    neighbors = NearestNeighbors(n_neighbors=k)
    neighbors_fit = neighbors.fit(X)
    distances, indices = neighbors_fit.kneighbors(X)
    distances = np.sort(distances[:, k-1], axis=0)
    
    plt.figure(figsize=(8, 6))
    plt.plot(distances)
    plt.ylabel(f'{k}-NN distance')
    plt.xlabel('Data Points sorted by distance')
    plt.title('K-distance Graph')
    plt.show()
```

### 3. **Validation**
```python
# Cross-validation for clustering
from sklearn.model_selection import cross_val_score

def validate_clustering(X, algorithm, param_grid):
    best_score = -1
    best_params = None
    
    for params in param_grid:
        clusterer = algorithm(**params)
        labels = clusterer.fit_predict(X)
        
        if len(set(labels)) > 1:  # More than one cluster
            score = silhouette_score(X, labels)
            if score > best_score:
                best_score = score
                best_params = params
    
    return best_params, best_score
```

## 🚀 Advanced Topics

### 1. **Fuzzy C-Means**
Allows soft assignments where points can belong to multiple clusters.

### 2. **Spectral Clustering**
Uses eigenvalues of similarity matrix for clustering non-convex shapes.

### 3. **OPTICS**
Extension of DBSCAN that handles varying densities better.

### 4. **Mini-Batch K-Means**
Scalable version of K-means for large datasets.

## 📚 Further Reading

- "Cluster Analysis" by Brian Everitt
- "Finding Groups in Data" by Leonard Kaufman
- Scikit-learn Clustering Documentation
- "A Tutorial on Clustering Algorithms" - TopCoder

## 🔗 Next Steps

1. **Practice**: Implement algorithms on different datasets
2. **Experiment**: Try various parameter settings
3. **Combine**: Use clustering for preprocessing other ML tasks
4. **Explore**: Advanced algorithms like Mean Shift, Affinity Propagation

---

**Ready to group your data? Start clustering! 🎯**