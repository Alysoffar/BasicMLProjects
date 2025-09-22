# 🚨 Anomaly Detection

## 📋 Overview

Anomaly detection identifies rare items, events, or observations that deviate significantly from the majority of data. Also known as outlier detection, it's crucial for fraud detection, quality control, network security, and data cleaning.

## 🎯 Learning Objectives

- **Understand** different types of anomalies and detection scenarios
- **Master** statistical and distance-based detection methods
- **Implement** machine learning approaches for anomaly detection
- **Apply** ensemble methods and evaluation techniques
- **Handle** practical challenges in real-world anomaly detection

## 🔍 Types of Anomalies

### 1. **Point Anomalies**
Individual data points that are anomalous relative to the rest of the data.

Example: Unusually high temperature reading from a sensor.

### 2. **Contextual Anomalies**
Data points that are anomalous in a specific context but not otherwise.

Example: High temperature in winter (contextual) vs summer (normal).

### 3. **Collective Anomalies**
Collection of data points that together are anomalous.

Example: Unusual pattern in network traffic indicating a coordinated attack.

## 📊 Statistical Methods

### 1. **Z-Score Method**

Identifies points that are far from the mean in terms of standard deviations.

#### Mathematical Foundation

For a data point $x_i$:
$$z_i = \frac{x_i - \mu}{\sigma}$$

Points with $|z_i| > \text{threshold}$ (typically 2 or 3) are considered anomalies.

#### Implementation

```python
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import pandas as pd

class ZScoreDetector:
    def __init__(self, threshold=3):
        self.threshold = threshold
        self.mean_ = None
        self.std_ = None
    
    def fit(self, X):
        if len(X.shape) == 1:
            X = X.reshape(-1, 1)
        
        self.mean_ = np.mean(X, axis=0)
        self.std_ = np.std(X, axis=0)
        return self
    
    def predict(self, X):
        if len(X.shape) == 1:
            X = X.reshape(-1, 1)
        
        z_scores = np.abs((X - self.mean_) / self.std_)
        # Anomaly if any feature has z-score > threshold
        anomalies = np.any(z_scores > self.threshold, axis=1)
        return anomalies.astype(int)
    
    def decision_function(self, X):
        if len(X.shape) == 1:
            X = X.reshape(-1, 1)
        
        z_scores = np.abs((X - self.mean_) / self.std_)
        return np.max(z_scores, axis=1)  # Max z-score across features

def demonstrate_zscore():
    # Generate sample data with outliers
    np.random.seed(42)
    normal_data = np.random.normal(0, 1, 1000)
    outliers = np.random.normal(0, 1, 50) + np.random.choice([-6, 6], 50)
    data = np.concatenate([normal_data, outliers])
    
    # Apply Z-score detection
    detector = ZScoreDetector(threshold=3)
    detector.fit(data)
    anomalies = detector.predict(data)
    scores = detector.decision_function(data)
    
    # Visualization
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # Histogram with anomalies highlighted
    axes[0].hist(data[anomalies == 0], bins=50, alpha=0.7, label='Normal', color='blue')
    axes[0].hist(data[anomalies == 1], bins=50, alpha=0.7, label='Anomaly', color='red')
    axes[0].axvline(detector.mean_ + 3*detector.std_, color='red', linestyle='--', 
                   label='±3σ threshold')
    axes[0].axvline(detector.mean_ - 3*detector.std_, color='red', linestyle='--')
    axes[0].set_title('Data Distribution with Anomalies')
    axes[0].legend()
    
    # Scatter plot
    axes[1].scatter(range(len(data)), data, c=anomalies, cmap='coolwarm', alpha=0.6)
    axes[1].set_title('Data Points Colored by Anomaly Status')
    axes[1].set_xlabel('Index')
    axes[1].set_ylabel('Value')
    
    # Z-scores
    axes[2].scatter(range(len(data)), scores, c=anomalies, cmap='coolwarm', alpha=0.6)
    axes[2].axhline(y=3, color='red', linestyle='--', label='Threshold')
    axes[2].set_title('Z-Scores')
    axes[2].set_xlabel('Index')
    axes[2].set_ylabel('Z-Score')
    axes[2].legend()
    
    plt.tight_layout()
    plt.show()
    
    print(f"Detected {np.sum(anomalies)} anomalies out of {len(data)} points")
    print(f"Anomaly rate: {np.mean(anomalies):.1%}")

demonstrate_zscore()
```

### 2. **Interquartile Range (IQR) Method**

Uses quartiles to identify outliers.

#### Mathematical Foundation

- **Q1**: 25th percentile
- **Q3**: 75th percentile  
- **IQR**: Q3 - Q1
- **Outliers**: Points outside [Q1 - 1.5×IQR, Q3 + 1.5×IQR]

#### Implementation

```python
class IQRDetector:
    def __init__(self, factor=1.5):
        self.factor = factor
        self.q1_ = None
        self.q3_ = None
        self.iqr_ = None
        self.lower_bound_ = None
        self.upper_bound_ = None
    
    def fit(self, X):
        if len(X.shape) == 1:
            X = X.reshape(-1, 1)
        
        self.q1_ = np.percentile(X, 25, axis=0)
        self.q3_ = np.percentile(X, 75, axis=0)
        self.iqr_ = self.q3_ - self.q1_
        
        self.lower_bound_ = self.q1_ - self.factor * self.iqr_
        self.upper_bound_ = self.q3_ + self.factor * self.iqr_
        
        return self
    
    def predict(self, X):
        if len(X.shape) == 1:
            X = X.reshape(-1, 1)
        
        below_lower = np.any(X < self.lower_bound_, axis=1)
        above_upper = np.any(X > self.upper_bound_, axis=1)
        
        return (below_lower | above_upper).astype(int)
    
    def decision_function(self, X):
        if len(X.shape) == 1:
            X = X.reshape(-1, 1)
        
        # Distance from nearest boundary
        lower_dist = np.maximum(0, self.lower_bound_ - X)
        upper_dist = np.maximum(0, X - self.upper_bound_)
        
        return np.max(lower_dist + upper_dist, axis=1)

def compare_statistical_methods():
    # Generate sample data
    np.random.seed(42)
    normal_data = np.random.normal(50, 10, 1000)
    outliers = np.concatenate([
        np.random.normal(20, 2, 20),  # Low outliers
        np.random.normal(90, 2, 15)   # High outliers
    ])
    data = np.concatenate([normal_data, outliers])
    
    # Apply different methods
    zscore_detector = ZScoreDetector(threshold=2.5)
    iqr_detector = IQRDetector(factor=1.5)
    
    zscore_anomalies = zscore_detector.fit(data).predict(data)
    iqr_anomalies = iqr_detector.fit(data).predict(data)
    
    # Visualization
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Box plot
    axes[0, 0].boxplot(data, vert=True)
    axes[0, 0].scatter([1] * len(data), data, 
                      c=iqr_anomalies, cmap='coolwarm', alpha=0.6)
    axes[0, 0].set_title('Box Plot with IQR Outliers')
    
    # Histogram with Z-score
    axes[0, 1].hist(data[zscore_anomalies == 0], bins=50, alpha=0.7, 
                   label='Normal', color='blue')
    axes[0, 1].hist(data[zscore_anomalies == 1], bins=50, alpha=0.7, 
                   label='Anomaly', color='red')
    axes[0, 1].set_title('Z-Score Detection')
    axes[0, 1].legend()
    
    # Histogram with IQR
    axes[1, 0].hist(data[iqr_anomalies == 0], bins=50, alpha=0.7, 
                   label='Normal', color='blue')
    axes[1, 0].hist(data[iqr_anomalies == 1], bins=50, alpha=0.7, 
                   label='Anomaly', color='red')
    axes[1, 0].set_title('IQR Detection')
    axes[1, 0].legend()
    
    # Comparison
    comparison = pd.DataFrame({
        'Z-Score': zscore_anomalies,
        'IQR': iqr_anomalies
    })
    
    confusion = pd.crosstab(comparison['Z-Score'], comparison['IQR'], 
                           margins=True, margins_name='Total')
    
    # Plot comparison
    both_normal = (zscore_anomalies == 0) & (iqr_anomalies == 0)
    both_anomaly = (zscore_anomalies == 1) & (iqr_anomalies == 1)
    zscore_only = (zscore_anomalies == 1) & (iqr_anomalies == 0)
    iqr_only = (zscore_anomalies == 0) & (iqr_anomalies == 1)
    
    colors = ['blue', 'red', 'orange', 'green']
    labels = ['Both Normal', 'Both Anomaly', 'Z-Score Only', 'IQR Only']
    
    for i, (condition, color, label) in enumerate(zip(
        [both_normal, both_anomaly, zscore_only, iqr_only], colors, labels)):
        if np.any(condition):
            axes[1, 1].scatter(range(len(data))[condition], data[condition], 
                             c=color, label=label, alpha=0.6)
    
    axes[1, 1].set_title('Method Comparison')
    axes[1, 1].legend()
    
    plt.tight_layout()
    plt.show()
    
    print("Detection Summary:")
    print(f"Z-Score detected: {np.sum(zscore_anomalies)} anomalies")
    print(f"IQR detected: {np.sum(iqr_anomalies)} anomalies")
    print(f"Both methods agreed on: {np.sum(both_normal) + np.sum(both_anomaly)} points")

compare_statistical_methods()
```

## 🎲 Distance-Based Methods

### 1. **Local Outlier Factor (LOF)**

Measures the local density deviation of a data point with respect to its neighbors.

#### Mathematical Foundation

For a point $p$:

1. **k-distance**: Distance to k-th nearest neighbor
2. **Reachability distance**: $\text{reach-dist}_k(p,o) = \max(k\text{-distance}(o), d(p,o))$
3. **Local reachability density**: 
   $$\text{lrd}_k(p) = \frac{1}{\frac{\sum_{o \in N_k(p)} \text{reach-dist}_k(p,o)}{|N_k(p)|}}$$
4. **LOF**: 
   $$\text{LOF}_k(p) = \frac{\sum_{o \in N_k(p)} \frac{\text{lrd}_k(o)}{\text{lrd}_k(p)}}{|N_k(p)|}$$

#### Implementation

```python
from sklearn.neighbors import LocalOutlierFactor
from sklearn.datasets import make_blobs

def demonstrate_lof():
    # Generate sample data with outliers
    np.random.seed(42)
    
    # Normal clusters
    X_normal, _ = make_blobs(n_samples=300, centers=2, n_features=2, 
                            random_state=42, cluster_std=1.0)
    
    # Add outliers
    outliers = np.random.uniform(low=-6, high=6, size=(20, 2))
    X = np.concatenate([X_normal, outliers])
    
    # Apply LOF
    lof = LocalOutlierFactor(n_neighbors=20, contamination=0.1)
    y_pred = lof.fit_predict(X)
    scores = lof.negative_outlier_factor_
    
    # Convert to anomaly labels (LOF returns -1 for outliers, 1 for inliers)
    anomalies = (y_pred == -1).astype(int)
    
    # Visualization
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # Original data
    axes[0].scatter(X[:, 0], X[:, 1], alpha=0.6)
    axes[0].set_title('Original Data')
    axes[0].grid(True, alpha=0.3)
    
    # LOF results
    axes[1].scatter(X[anomalies == 0, 0], X[anomalies == 0, 1], 
                   c='blue', label='Normal', alpha=0.6)
    axes[1].scatter(X[anomalies == 1, 0], X[anomalies == 1, 1], 
                   c='red', label='Anomaly', alpha=0.8, s=60)
    axes[1].set_title('LOF Detection Results')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    # LOF scores
    scatter = axes[2].scatter(X[:, 0], X[:, 1], c=-scores, 
                             cmap='viridis', alpha=0.6)
    axes[2].set_title('LOF Scores (darker = more anomalous)')
    plt.colorbar(scatter, ax=axes[2], label='LOF Score')
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    print(f"Detected {np.sum(anomalies)} anomalies out of {len(X)} points")
    print(f"LOF scores range: [{-scores.min():.2f}, {-scores.max():.2f}]")

demonstrate_lof()
```

### 2. **k-Nearest Neighbors Distance**

Uses distance to k-th nearest neighbor as anomaly score.

```python
from sklearn.neighbors import NearestNeighbors

class KNNDetector:
    def __init__(self, k=5, contamination=0.1):
        self.k = k
        self.contamination = contamination
        self.threshold_ = None
        self.knn_ = None
    
    def fit(self, X):
        self.knn_ = NearestNeighbors(n_neighbors=self.k + 1)
        self.knn_.fit(X)
        
        # Calculate distances for threshold
        distances, _ = self.knn_.kneighbors(X)
        knn_distances = distances[:, -1]  # Distance to k-th neighbor
        
        # Set threshold based on contamination rate
        self.threshold_ = np.percentile(knn_distances, 
                                      (1 - self.contamination) * 100)
        
        return self
    
    def predict(self, X):
        distances, _ = self.knn_.kneighbors(X)
        knn_distances = distances[:, -1]
        return (knn_distances > self.threshold_).astype(int)
    
    def decision_function(self, X):
        distances, _ = self.knn_.kneighbors(X)
        return distances[:, -1]

def compare_distance_methods():
    # Generate complex dataset
    np.random.seed(42)
    
    # Multiple clusters with different densities
    X1, _ = make_blobs(n_samples=150, centers=[(0, 0)], cluster_std=1.0, random_state=42)
    X2, _ = make_blobs(n_samples=100, centers=[(5, 5)], cluster_std=0.5, random_state=43)
    X3, _ = make_blobs(n_samples=50, centers=[(-3, 4)], cluster_std=2.0, random_state=44)
    
    X_normal = np.vstack([X1, X2, X3])
    
    # Add various types of outliers
    outliers = np.array([
        [8, 0], [0, 8], [-6, -3], [3, -4], [7, 7], [-5, 0]
    ])
    
    X = np.vstack([X_normal, outliers])
    
    # Apply different methods
    lof = LocalOutlierFactor(n_neighbors=15, contamination=0.05)
    knn_detector = KNNDetector(k=10, contamination=0.05)
    
    lof_pred = lof.fit_predict(X)
    lof_anomalies = (lof_pred == -1).astype(int)
    
    knn_anomalies = knn_detector.fit(X).predict(X)
    
    # Visualization
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # Original data
    axes[0].scatter(X_normal[:, 0], X_normal[:, 1], c='blue', alpha=0.6, label='Normal')
    axes[0].scatter(outliers[:, 0], outliers[:, 1], c='red', s=100, 
                   alpha=0.8, label='True Outliers', marker='x')
    axes[0].set_title('True Data Distribution')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # LOF results
    axes[1].scatter(X[lof_anomalies == 0, 0], X[lof_anomalies == 0, 1], 
                   c='blue', alpha=0.6, label='Normal')
    axes[1].scatter(X[lof_anomalies == 1, 0], X[lof_anomalies == 1, 1], 
                   c='red', s=60, alpha=0.8, label='LOF Anomalies')
    axes[1].set_title('LOF Detection')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    # kNN results
    axes[2].scatter(X[knn_anomalies == 0, 0], X[knn_anomalies == 0, 1], 
                   c='blue', alpha=0.6, label='Normal')
    axes[2].scatter(X[knn_anomalies == 1, 0], X[knn_anomalies == 1, 1], 
                   c='red', s=60, alpha=0.8, label='kNN Anomalies')
    axes[2].set_title('k-NN Distance Detection')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

compare_distance_methods()
```

## 🤖 Machine Learning Approaches

### 1. **One-Class SVM**

Learns a boundary around normal data to identify outliers.

#### Mathematical Foundation

Finds hyperplane that separates data from origin with maximum margin:

$$\min_{w,\xi,\rho} \frac{1}{2}||w||^2 + \frac{1}{\nu n}\sum_{i=1}^n \xi_i - \rho$$

Subject to:
- $w^T\phi(x_i) \geq \rho - \xi_i$
- $\xi_i \geq 0$

Where $\nu$ controls the fraction of outliers.

#### Implementation

```python
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler

def demonstrate_one_class_svm():
    # Generate training data (normal)
    np.random.seed(42)
    X_train = np.random.multivariate_normal([0, 0], [[1, 0.5], [0.5, 1]], 500)
    
    # Generate test data (normal + outliers)
    X_test_normal = np.random.multivariate_normal([0, 0], [[1, 0.5], [0.5, 1]], 200)
    X_test_outliers = np.random.uniform(-4, 4, (50, 2))
    X_test = np.vstack([X_test_normal, X_test_outliers])
    
    # Create ground truth labels for test data
    y_true = np.concatenate([np.zeros(200), np.ones(50)])
    
    # Standardize data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train One-Class SVM with different kernels
    kernels = ['linear', 'rbf', 'polynomial']
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    for i, kernel in enumerate(kernels):
        # Train model
        svm = OneClassSVM(kernel=kernel, gamma='scale', nu=0.1)
        svm.fit(X_train_scaled)
        
        # Predict on test data
        y_pred = svm.predict(X_test_scaled)
        anomalies = (y_pred == -1).astype(int)
        
        # Training data visualization
        axes[0, i].scatter(X_train[:, 0], X_train[:, 1], alpha=0.6, c='blue')
        axes[0, i].set_title(f'Training Data - {kernel.capitalize()} Kernel')
        axes[0, i].grid(True, alpha=0.3)
        
        # Test results
        axes[1, i].scatter(X_test[anomalies == 0, 0], X_test[anomalies == 0, 1], 
                          c='blue', alpha=0.6, label='Normal')
        axes[1, i].scatter(X_test[anomalies == 1, 0], X_test[anomalies == 1, 1], 
                          c='red', alpha=0.8, label='Anomaly')
        axes[1, i].set_title(f'Detection Results - {kernel.capitalize()}')
        axes[1, i].legend()
        axes[1, i].grid(True, alpha=0.3)
        
        # Performance metrics
        from sklearn.metrics import precision_score, recall_score, f1_score
        precision = precision_score(y_true, anomalies)
        recall = recall_score(y_true, anomalies)
        f1 = f1_score(y_true, anomalies)
        
        print(f"{kernel.capitalize()} Kernel - Precision: {precision:.3f}, Recall: {recall:.3f}, F1: {f1:.3f}")
    
    plt.tight_layout()
    plt.show()

demonstrate_one_class_svm()
```

### 2. **Isolation Forest**

Isolates anomalies by randomly selecting features and split values.

#### Algorithm Intuition

1. **Random partitioning**: Randomly select feature and split value
2. **Isolation**: Anomalies require fewer splits to isolate
3. **Anomaly score**: Average path length across multiple trees

#### Mathematical Foundation

Anomaly score for point $x$:
$$s(x,n) = 2^{-\frac{E(h(x))}{c(n)}}$$

Where:
- $E(h(x))$: Average path length of $x$ over all trees
- $c(n)$: Average path length of unsuccessful search in BST with $n$ points

#### Implementation

```python
from sklearn.ensemble import IsolationForest

class IsolationForestCustom:
    def __init__(self, n_estimators=100, max_samples='auto', contamination=0.1):
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.contamination = contamination
        self.trees = []
        self.max_depth = None
    
    def _isolation_tree(self, X, depth=0, max_depth=None):
        if max_depth is not None and depth >= max_depth:
            return {'type': 'leaf', 'size': len(X)}
        
        if len(X) <= 1:
            return {'type': 'leaf', 'size': len(X)}
        
        # Random feature and split
        feature = np.random.randint(0, X.shape[1])
        min_val, max_val = X[:, feature].min(), X[:, feature].max()
        
        if min_val == max_val:
            return {'type': 'leaf', 'size': len(X)}
        
        split_value = np.random.uniform(min_val, max_val)
        
        left_mask = X[:, feature] < split_value
        right_mask = ~left_mask
        
        return {
            'type': 'internal',
            'feature': feature,
            'split_value': split_value,
            'left': self._isolation_tree(X[left_mask], depth + 1, max_depth),
            'right': self._isolation_tree(X[right_mask], depth + 1, max_depth)
        }
    
    def _path_length(self, x, tree, depth=0):
        if tree['type'] == 'leaf':
            # Estimate based on tree size
            c = 2 * (np.log(tree['size'] - 1) + 0.5772156649) - (2 * (tree['size'] - 1) / tree['size'])
            return depth + c
        
        if x[tree['feature']] < tree['split_value']:
            return self._path_length(x, tree['left'], depth + 1)
        else:
            return self._path_length(x, tree['right'], depth + 1)
    
    def fit(self, X):
        n_samples = len(X)
        if self.max_samples == 'auto':
            max_samples = min(256, n_samples)
        else:
            max_samples = self.max_samples
        
        self.max_depth = int(np.ceil(np.log2(max_samples)))
        
        self.trees = []
        for _ in range(self.n_estimators):
            # Sample data
            indices = np.random.choice(n_samples, size=max_samples, replace=False)
            sample = X[indices]
            
            # Build tree
            tree = self._isolation_tree(sample, max_depth=self.max_depth)
            self.trees.append(tree)
        
        return self
    
    def decision_function(self, X):
        path_lengths = np.zeros((len(X), self.n_estimators))
        
        for i, tree in enumerate(self.trees):
            for j, x in enumerate(X):
                path_lengths[j, i] = self._path_length(x, tree)
        
        avg_path_lengths = np.mean(path_lengths, axis=1)
        
        # Anomaly score
        c = 2 * (np.log(255) + 0.5772156649) - (2 * 254 / 256)
        scores = np.power(2, -avg_path_lengths / c)
        
        return scores
    
    def predict(self, X):
        scores = self.decision_function(X)
        threshold = np.percentile(scores, (1 - self.contamination) * 100)
        return (scores > threshold).astype(int)

def demonstrate_isolation_forest():
    # Generate data
    np.random.seed(42)
    X_normal, _ = make_blobs(n_samples=300, centers=2, n_features=2, 
                            random_state=42, cluster_std=1.5)
    outliers = np.random.uniform(low=-8, high=8, size=(30, 2))
    X = np.vstack([X_normal, outliers])
    
    # Compare sklearn and custom implementation
    sklearn_if = IsolationForest(contamination=0.1, random_state=42)
    custom_if = IsolationForestCustom(contamination=0.1)
    
    sklearn_pred = sklearn_if.fit_predict(X)
    sklearn_anomalies = (sklearn_pred == -1).astype(int)
    
    custom_anomalies = custom_if.fit(X).predict(X)
    
    # Visualization
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # Original data
    axes[0].scatter(X_normal[:, 0], X_normal[:, 1], alpha=0.6, label='Normal')
    axes[0].scatter(outliers[:, 0], outliers[:, 1], c='red', s=60, 
                   alpha=0.8, label='True Outliers')
    axes[0].set_title('Original Data')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Sklearn results
    axes[1].scatter(X[sklearn_anomalies == 0, 0], X[sklearn_anomalies == 0, 1], 
                   c='blue', alpha=0.6, label='Normal')
    axes[1].scatter(X[sklearn_anomalies == 1, 0], X[sklearn_anomalies == 1, 1], 
                   c='red', s=60, alpha=0.8, label='Anomaly')
    axes[1].set_title('Sklearn Isolation Forest')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    # Custom results
    axes[2].scatter(X[custom_anomalies == 0, 0], X[custom_anomalies == 0, 1], 
                   c='blue', alpha=0.6, label='Normal')
    axes[2].scatter(X[custom_anomalies == 1, 0], X[custom_anomalies == 1, 1], 
                   c='red', s=60, alpha=0.8, label='Anomaly')
    axes[2].set_title('Custom Isolation Forest')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    print(f"Sklearn detected: {np.sum(sklearn_anomalies)} anomalies")
    print(f"Custom detected: {np.sum(custom_anomalies)} anomalies")

demonstrate_isolation_forest()
```

## 🔧 Ensemble Methods

### Combining Multiple Detectors

```python
class EnsembleAnomalyDetector:
    def __init__(self, detectors, combination_method='average'):
        self.detectors = detectors
        self.combination_method = combination_method
        self.fitted_detectors = []
    
    def fit(self, X):
        self.fitted_detectors = []
        for detector in self.detectors:
            fitted_detector = detector.fit(X)
            self.fitted_detectors.append(fitted_detector)
        return self
    
    def decision_function(self, X):
        scores = []
        for detector in self.fitted_detectors:
            if hasattr(detector, 'decision_function'):
                score = detector.decision_function(X)
            elif hasattr(detector, 'negative_outlier_factor_'):
                # For LOF
                score = -detector.negative_outlier_factor_
            else:
                # Fallback: use predict and convert to scores
                pred = detector.predict(X)
                score = pred.astype(float)
            
            # Normalize scores to [0, 1]
            score = (score - score.min()) / (score.max() - score.min() + 1e-8)
            scores.append(score)
        
        scores = np.array(scores).T
        
        if self.combination_method == 'average':
            return np.mean(scores, axis=1)
        elif self.combination_method == 'max':
            return np.max(scores, axis=1)
        elif self.combination_method == 'voting':
            # Majority voting (requires threshold for each detector)
            binary_scores = scores > 0.5
            return np.mean(binary_scores, axis=1)
    
    def predict(self, X, threshold=None):
        scores = self.decision_function(X)
        if threshold is None:
            threshold = np.median(scores)
        return (scores > threshold).astype(int)

def demonstrate_ensemble():
    # Generate complex dataset
    np.random.seed(42)
    X1, _ = make_blobs(n_samples=200, centers=[(2, 2)], cluster_std=1.0)
    X2, _ = make_blobs(n_samples=150, centers=[(-2, -2)], cluster_std=0.8)
    X3, _ = make_blobs(n_samples=100, centers=[(2, -2)], cluster_std=1.2)
    
    X_normal = np.vstack([X1, X2, X3])
    
    # Add different types of outliers
    outliers = np.array([
        [5, 0], [0, 5], [-5, 2], [1, -5], [4, 4], [-4, -4]
    ])
    
    X = np.vstack([X_normal, outliers])
    
    # Create ensemble
    detectors = [
        LocalOutlierFactor(n_neighbors=20, contamination=0.05, novelty=False),
        IsolationForest(contamination=0.05, random_state=42),
        OneClassSVM(nu=0.05, gamma='scale')
    ]
    
    # Fit individual detectors
    lof_pred = detectors[0].fit_predict(X)
    lof_anomalies = (lof_pred == -1).astype(int)
    
    if_anomalies = (detectors[1].fit_predict(X) == -1).astype(int)
    
    svm_anomalies = (detectors[2].fit(X).predict(X) == -1).astype(int)
    
    # Create ensemble (using fitted models)
    ensemble_detectors = [
        IsolationForest(contamination=0.05, random_state=42),
        OneClassSVM(nu=0.05, gamma='scale')
    ]
    
    ensemble = EnsembleAnomalyDetector(ensemble_detectors, 'average')
    ensemble.fit(X)
    ensemble_scores = ensemble.decision_function(X)
    ensemble_anomalies = ensemble.predict(X, threshold=np.percentile(ensemble_scores, 95))
    
    # Visualization
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    methods = ['LOF', 'Isolation Forest', 'One-Class SVM', 
              'Ensemble', 'Ensemble Scores', 'True Outliers']
    results = [lof_anomalies, if_anomalies, svm_anomalies, 
              ensemble_anomalies, None, None]
    
    for i, (method, result) in enumerate(zip(methods, results)):
        row, col = divmod(i, 3)
        
        if method == 'Ensemble Scores':
            scatter = axes[row, col].scatter(X[:, 0], X[:, 1], 
                                           c=ensemble_scores, cmap='viridis')
            plt.colorbar(scatter, ax=axes[row, col])
            axes[row, col].set_title('Ensemble Anomaly Scores')
        elif method == 'True Outliers':
            axes[row, col].scatter(X_normal[:, 0], X_normal[:, 1], 
                                 c='blue', alpha=0.6, label='Normal')
            axes[row, col].scatter(outliers[:, 0], outliers[:, 1], 
                                 c='red', s=100, alpha=0.8, label='True Outliers', marker='x')
            axes[row, col].set_title('Ground Truth')
            axes[row, col].legend()
        else:
            axes[row, col].scatter(X[result == 0, 0], X[result == 0, 1], 
                                 c='blue', alpha=0.6, label='Normal')
            axes[row, col].scatter(X[result == 1, 0], X[result == 1, 1], 
                                 c='red', s=60, alpha=0.8, label='Anomaly')
            axes[row, col].set_title(f'{method} Detection')
            axes[row, col].legend()
        
        axes[row, col].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # Performance comparison
    print("Detection Summary:")
    print(f"LOF: {np.sum(lof_anomalies)} anomalies")
    print(f"Isolation Forest: {np.sum(if_anomalies)} anomalies")
    print(f"One-Class SVM: {np.sum(svm_anomalies)} anomalies")
    print(f"Ensemble: {np.sum(ensemble_anomalies)} anomalies")

demonstrate_ensemble()
```

## 📊 Evaluation Metrics

### 1. **Precision, Recall, F1-Score**

When ground truth is available:

```python
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score

def evaluate_anomaly_detection(y_true, y_pred, y_scores=None):
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    
    results = {
        'precision': precision,
        'recall': recall,
        'f1_score': f1
    }
    
    if y_scores is not None:
        auc = roc_auc_score(y_true, y_scores)
        results['auc_roc'] = auc
    
    return results
```

### 2. **ROC Curve and AUC**

```python
from sklearn.metrics import roc_curve, auc

def plot_roc_curves(y_true, detectors_scores, detector_names):
    plt.figure(figsize=(10, 8))
    
    for scores, name in zip(detectors_scores, detector_names):
        fpr, tpr, _ = roc_curve(y_true, scores)
        roc_auc = auc(fpr, tpr)
        
        plt.plot(fpr, tpr, label=f'{name} (AUC = {roc_auc:.3f})')
    
    plt.plot([0, 1], [0, 1], 'k--', label='Random')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves for Anomaly Detection Methods')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()
```

## 🌟 Real-World Applications

### 1. **Credit Card Fraud Detection**

```python
def fraud_detection_example():
    # Simulate credit card transaction data
    np.random.seed(42)
    
    # Normal transactions
    normal_amount = np.random.lognormal(3, 1, 9900)
    normal_time = np.random.uniform(0, 24, 9900)
    normal_merchant = np.random.choice([0, 1, 2, 3, 4], 9900, p=[0.3, 0.25, 0.2, 0.15, 0.1])
    
    # Fraudulent transactions
    fraud_amount = np.random.lognormal(5, 2, 100)  # Higher amounts
    fraud_time = np.random.choice([2, 3, 4, 23], 100)  # Unusual times
    fraud_merchant = np.random.choice([2, 3, 4], 100)  # Specific merchants
    
    # Combine data
    amounts = np.concatenate([normal_amount, fraud_amount])
    times = np.concatenate([normal_time, fraud_time])
    merchants = np.concatenate([normal_merchant, fraud_merchant])
    
    X = np.column_stack([amounts, times, merchants])
    y_true = np.concatenate([np.zeros(9900), np.ones(100)])
    
    # Preprocess
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Apply anomaly detection
    iso_forest = IsolationForest(contamination=0.01, random_state=42)
    predictions = iso_forest.fit_predict(X_scaled)
    anomalies = (predictions == -1).astype(int)
    
    # Evaluate
    precision = precision_score(y_true, anomalies)
    recall = recall_score(y_true, anomalies)
    f1 = f1_score(y_true, anomalies)
    
    print(f"Fraud Detection Results:")
    print(f"Precision: {precision:.3f}")
    print(f"Recall: {recall:.3f}")
    print(f"F1-Score: {f1:.3f}")
    
    # Visualize
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # Amount vs Time
    axes[0].scatter(X[y_true == 0, 0], X[y_true == 0, 1], 
                   alpha=0.5, label='Normal', s=20)
    axes[0].scatter(X[y_true == 1, 0], X[y_true == 1, 1], 
                   c='red', label='Fraud', s=40)
    axes[0].set_xlabel('Amount')
    axes[0].set_ylabel('Time')
    axes[0].set_title('True Labels')
    axes[0].legend()
    
    # Predictions
    axes[1].scatter(X[anomalies == 0, 0], X[anomalies == 0, 1], 
                   alpha=0.5, label='Normal', s=20)
    axes[1].scatter(X[anomalies == 1, 0], X[anomalies == 1, 1], 
                   c='red', label='Detected Fraud', s=40)
    axes[1].set_xlabel('Amount')
    axes[1].set_ylabel('Time')
    axes[1].set_title('Anomaly Detection Results')
    axes[1].legend()
    
    plt.tight_layout()
    plt.show()

fraud_detection_example()
```

### 2. **Network Intrusion Detection**

```python
def network_intrusion_example():
    # Simulate network traffic data
    np.random.seed(42)
    
    # Normal traffic
    normal_packets = np.random.poisson(100, 1000)
    normal_bytes = np.random.normal(1500, 300, 1000)
    normal_duration = np.random.exponential(2, 1000)
    
    # Attack traffic
    attack_packets = np.random.poisson(500, 50)  # High packet count
    attack_bytes = np.random.normal(500, 100, 50)  # Different size pattern
    attack_duration = np.random.exponential(0.5, 50)  # Short duration
    
    # Combine data
    packets = np.concatenate([normal_packets, attack_packets])
    bytes_data = np.concatenate([normal_bytes, attack_bytes])
    duration = np.concatenate([normal_duration, attack_duration])
    
    X = np.column_stack([packets, bytes_data, duration])
    y_true = np.concatenate([np.zeros(1000), np.ones(50)])
    
    # Apply multiple detectors
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Different methods
    lof = LocalOutlierFactor(contamination=0.05)
    iso_forest = IsolationForest(contamination=0.05, random_state=42)
    
    lof_pred = lof.fit_predict(X_scaled)
    lof_anomalies = (lof_pred == -1).astype(int)
    
    if_pred = iso_forest.fit_predict(X_scaled)
    if_anomalies = (if_pred == -1).astype(int)
    
    # Evaluate methods
    methods = ['LOF', 'Isolation Forest']
    predictions = [lof_anomalies, if_anomalies]
    
    for method, pred in zip(methods, predictions):
        precision = precision_score(y_true, pred)
        recall = recall_score(y_true, pred)
        f1 = f1_score(y_true, pred)
        print(f"{method} - Precision: {precision:.3f}, Recall: {recall:.3f}, F1: {f1:.3f}")

network_intrusion_example()
```

## 🚧 Challenges and Considerations

### 1. **Imbalanced Data**
- **Challenge**: Very few anomalies in real datasets
- **Solutions**: 
  - Appropriate contamination parameter
  - Cost-sensitive learning
  - Ensemble methods

### 2. **Concept Drift**
- **Challenge**: Anomaly patterns change over time
- **Solutions**:
  - Regular model retraining
  - Online learning algorithms
  - Adaptive thresholds

### 3. **High-Dimensional Data**
- **Challenge**: Curse of dimensionality
- **Solutions**:
  - Dimensionality reduction
  - Feature selection
  - Distance-based methods

### 4. **Interpretation**
- **Challenge**: Understanding why something is anomalous
- **Solutions**:
  - Feature importance analysis
  - Local explanations (LIME, SHAP)
  - Rule-based post-processing

## 🎯 Best Practices

### 1. **Data Preprocessing**
```python
# Always scale your data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Handle missing values
from sklearn.impute import SimpleImputer
imputer = SimpleImputer(strategy='median')
X_imputed = imputer.fit_transform(X)
```

### 2. **Model Selection**
```python
def select_best_detector(X, y_true, detectors):
    best_score = -1
    best_detector = None
    
    for detector in detectors:
        pred = detector.fit_predict(X)
        anomalies = (pred == -1).astype(int)
        f1 = f1_score(y_true, anomalies)
        
        if f1 > best_score:
            best_score = f1
            best_detector = detector
    
    return best_detector, best_score
```

### 3. **Threshold Tuning**
```python
def tune_threshold(scores, y_true):
    best_f1 = -1
    best_threshold = None
    
    thresholds = np.percentile(scores, np.arange(90, 99.5, 0.5))
    
    for threshold in thresholds:
        pred = (scores > threshold).astype(int)
        f1 = f1_score(y_true, pred)
        
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
    
    return best_threshold, best_f1
```

## 📚 Further Reading

- "Outlier Analysis" by Charu Aggarwal
- "Anomaly Detection: A Tutorial" by Chandola et al.
- Isolation Forest paper - Liu et al. (2008)
- LOF paper - Breunig et al. (2000)

## 🔗 Next Steps

1. **Practice**: Apply different methods to various datasets
2. **Experiment**: Combine multiple detectors
3. **Deploy**: Implement real-time anomaly detection
4. **Monitor**: Track performance and adapt to changes

---

**Ready to catch the outliers? Let's detect anomalies! 🚨**