# Information Theory for Deep Learning

## 📡 Introduction

Information theory provides the mathematical foundation for understanding communication, compression, and learning. It's crucial for understanding loss functions, model capacity, and representation learning in deep learning.

## 🎯 Core Concepts

### Information Content

The information content of an event measures how "surprising" it is:

$$I(x) = -\log P(x)$$

**Properties:**
- More probable events carry less information
- Independent events have additive information
- Base of logarithm determines units (bits for base 2, nats for base e)

### Entropy

Entropy measures the average information content:

$$H(X) = -\sum_{x \in X} P(x) \log P(x) = E[I(X)]$$

**Interpretations:**
- Average surprise
- Uncertainty in the distribution
- Minimum bits needed to encode messages

### Conditional Entropy

Information needed to describe Y given knowledge of X:

$$H(Y|X) = -\sum_{x,y} P(x,y) \log P(y|x)$$

### Joint Entropy

Total information in two variables:

$$H(X,Y) = -\sum_{x,y} P(x,y) \log P(x,y)$$

### Chain Rule

$$H(X,Y) = H(X) + H(Y|X) = H(Y) + H(X|Y)$$

## 🔗 Mutual Information

Mutual information measures how much information one variable provides about another:

$$I(X;Y) = H(X) - H(X|Y) = H(Y) - H(Y|X)$$

**Alternative formulations:**
$$I(X;Y) = \sum_{x,y} P(x,y) \log \frac{P(x,y)}{P(x)P(y)}$$

$$I(X;Y) = D_{KL}(P(X,Y) \parallel P(X)P(Y))$$

**Properties:**
- $I(X;Y) \geq 0$ (non-negative)
- $I(X;Y) = 0$ if and only if X and Y are independent
- $I(X;X) = H(X)$ (self-information equals entropy)

## 📊 Divergences

### Kullback-Leibler (KL) Divergence

Measures how one distribution differs from another:

$$D_{KL}(P \parallel Q) = \sum_x P(x) \log \frac{P(x)}{Q(x)}$$

**Properties:**
- Always non-negative: $D_{KL}(P \parallel Q) \geq 0$
- Zero if and only if $P = Q$
- Not symmetric: $D_{KL}(P \parallel Q) \neq D_{KL}(Q \parallel P)$

### Jensen-Shannon Divergence

Symmetric version of KL divergence:

$$D_{JS}(P \parallel Q) = \frac{1}{2}D_{KL}(P \parallel M) + \frac{1}{2}D_{KL}(Q \parallel M)$$

Where $M = \frac{1}{2}(P + Q)$

### Cross-Entropy

Related to KL divergence:

$$H(P, Q) = H(P) + D_{KL}(P \parallel Q)$$

For discrete distributions:
$$H(P, Q) = -\sum_x P(x) \log Q(x)$$

## 💻 Python Implementation

```python
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import jensenshannon

def entropy(probs):
    """Calculate entropy of a probability distribution"""
    probs = np.array(probs)
    probs = probs[probs > 0]  # Remove zeros
    return -np.sum(probs * np.log2(probs))

def conditional_entropy(joint_probs):
    """Calculate H(Y|X) from joint probability matrix"""
    # joint_probs[i,j] = P(X=i, Y=j)
    marginal_x = np.sum(joint_probs, axis=1)
    h_y_given_x = 0
    
    for i in range(joint_probs.shape[0]):
        if marginal_x[i] > 0:
            conditional_probs = joint_probs[i, :] / marginal_x[i]
            h_y_x = entropy(conditional_probs)
            h_y_given_x += marginal_x[i] * h_y_x
    
    return h_y_given_x

def mutual_information(joint_probs):
    """Calculate mutual information I(X;Y)"""
    marginal_x = np.sum(joint_probs, axis=1)
    marginal_y = np.sum(joint_probs, axis=0)
    
    mi = 0
    for i in range(joint_probs.shape[0]):
        for j in range(joint_probs.shape[1]):
            if joint_probs[i,j] > 0:
                mi += joint_probs[i,j] * np.log2(
                    joint_probs[i,j] / (marginal_x[i] * marginal_y[j])
                )
    return mi

def kl_divergence(p, q):
    """Calculate KL divergence D_KL(P || Q)"""
    p = np.array(p)
    q = np.array(q)
    
    # Avoid log(0) and division by 0
    mask = (p > 0) & (q > 0)
    return np.sum(p[mask] * np.log(p[mask] / q[mask]))

def cross_entropy(p, q):
    """Calculate cross-entropy H(P, Q)"""
    p = np.array(p)
    q = np.array(q)
    
    mask = (p > 0) & (q > 0)
    return -np.sum(p[mask] * np.log(q[mask]))

# Example calculations
def information_theory_examples():
    print("=== Information Theory Examples ===\n")
    
    # Example 1: Basic entropy
    uniform = [0.25, 0.25, 0.25, 0.25]
    biased = [0.5, 0.3, 0.15, 0.05]
    deterministic = [1.0, 0.0, 0.0, 0.0]
    
    print("1. Entropy Examples:")
    print(f"   Uniform distribution: H = {entropy(uniform):.3f} bits")
    print(f"   Biased distribution:  H = {entropy(biased):.3f} bits")
    print(f"   Deterministic:        H = {entropy(deterministic):.3f} bits")
    
    # Example 2: Joint distributions and mutual information
    # Independent variables
    independent = np.array([[0.15, 0.35], [0.35, 0.15]])  # P(X,Y) = P(X)P(Y)
    
    # Dependent variables
    dependent = np.array([[0.4, 0.1], [0.1, 0.4]])
    
    print(f"\n2. Mutual Information:")
    print(f"   Independent variables: I(X;Y) = {mutual_information(independent):.3f} bits")
    print(f"   Dependent variables:   I(X;Y) = {mutual_information(dependent):.3f} bits")
    
    # Example 3: KL divergence and cross-entropy
    p = [0.5, 0.3, 0.2]
    q1 = [0.5, 0.3, 0.2]  # Same as p
    q2 = [0.33, 0.33, 0.34]  # Different from p
    
    print(f"\n3. KL Divergence and Cross-Entropy:")
    print(f"   D_KL(P || P):  {kl_divergence(p, q1):.3f} bits")
    print(f"   D_KL(P || Q):  {kl_divergence(p, q2):.3f} bits")
    print(f"   H(P):          {entropy(p):.3f} bits")
    print(f"   H(P, P):       {cross_entropy(p, q1):.3f} bits")
    print(f"   H(P, Q):       {cross_entropy(p, q2):.3f} bits")

information_theory_examples()
```

## 🧠 Applications in Deep Learning

### 1. Loss Functions

**Cross-Entropy Loss** minimizes the cross-entropy between true and predicted distributions:

$$L = -\sum_i y_i \log \hat{y}_i$$

This is equivalent to minimizing KL divergence when the true distribution is fixed.

### 2. Information Bottleneck Principle

Neural networks can be understood as implementing information bottlenecks:
- Compress input information while preserving relevant information for the task
- Balance between compression and prediction

$$\min_{p(t|x)} I(X;T) - \beta I(T;Y)$$

Where:
- $T$ is the internal representation
- $\beta$ controls the trade-off

### 3. Variational Inference

**Evidence Lower Bound (ELBO):**
$$\log p(x) \geq E_{q(z)}[\log p(x|z)] - D_{KL}(q(z) \parallel p(z))$$

Used in Variational Autoencoders (VAEs).

### 4. Generative Adversarial Networks (GANs)

The discriminator tries to maximize:
$$V(D,G) = E_{x \sim p_{data}}[\log D(x)] + E_{z \sim p(z)}[\log(1-D(G(z)))]$$

This can be related to Jensen-Shannon divergence.

### 5. Mutual Information Estimation

Deep learning models can estimate mutual information for:
- Feature selection
- Representation learning
- Model interpretability

## 📈 Practical Examples

### Example 1: Classification Loss

```python
import torch
import torch.nn.functional as F

def classification_entropy_example():
    """Demonstrate entropy in classification"""
    
    # True distribution (one-hot)
    true_labels = torch.tensor([0, 1, 2, 1, 0])
    true_dist = F.one_hot(true_labels, num_classes=3).float()
    
    # Predicted distributions
    confident_pred = torch.tensor([
        [0.9, 0.05, 0.05],
        [0.1, 0.8, 0.1],
        [0.05, 0.05, 0.9],
        [0.1, 0.8, 0.1],
        [0.85, 0.1, 0.05]
    ])
    
    uncertain_pred = torch.tensor([
        [0.4, 0.3, 0.3],
        [0.35, 0.4, 0.25],
        [0.3, 0.3, 0.4],
        [0.25, 0.4, 0.35],
        [0.45, 0.3, 0.25]
    ])
    
    # Calculate cross-entropy losses
    confident_loss = F.cross_entropy(torch.log(confident_pred + 1e-8), true_labels)
    uncertain_loss = F.cross_entropy(torch.log(uncertain_pred + 1e-8), true_labels)
    
    print("Classification Entropy Example:")
    print(f"Cross-entropy with confident predictions: {confident_loss:.3f}")
    print(f"Cross-entropy with uncertain predictions: {uncertain_loss:.3f}")
    
    # Entropy of predictions
    confident_entropy = -torch.sum(confident_pred * torch.log(confident_pred + 1e-8), dim=1).mean()
    uncertain_entropy = -torch.sum(uncertain_pred * torch.log(uncertain_pred + 1e-8), dim=1).mean()
    
    print(f"Average entropy of confident predictions: {confident_entropy:.3f}")
    print(f"Average entropy of uncertain predictions: {uncertain_entropy:.3f}")

classification_entropy_example()
```

### Example 2: Information in Neural Networks

```python
def information_flow_example():
    """Analyze information flow through a neural network"""
    
    # Simulate activations in different layers
    np.random.seed(42)
    
    # Input layer (high entropy - diverse patterns)
    input_activations = np.random.randn(1000, 100)
    
    # Hidden layer (medium entropy - some compression)
    hidden_activations = np.tanh(input_activations @ np.random.randn(100, 50))
    
    # Output layer (low entropy - class decisions)
    output_logits = hidden_activations @ np.random.randn(50, 10)
    output_probs = np.exp(output_logits) / np.sum(np.exp(output_logits), axis=1, keepdims=True)
    
    # Calculate effective entropy at each layer
    def effective_entropy(activations):
        """Estimate entropy of activations"""
        # Discretize activations for entropy calculation
        digitized = np.digitize(activations.flatten(), bins=np.linspace(-3, 3, 20))
        unique, counts = np.unique(digitized, return_counts=True)
        probs = counts / len(digitized)
        return entropy(probs)
    
    input_entropy = effective_entropy(input_activations)
    hidden_entropy = effective_entropy(hidden_activations)
    
    # Output entropy
    output_entropy = np.mean([-np.sum(row * np.log2(row + 1e-8)) for row in output_probs])
    
    print("Information Flow Through Network:")
    print(f"Input layer entropy:  {input_entropy:.3f} bits")
    print(f"Hidden layer entropy: {hidden_entropy:.3f} bits")
    print(f"Output layer entropy: {output_entropy:.3f} bits")
    
    # Visualize information compression
    layers = ['Input', 'Hidden', 'Output']
    entropies = [input_entropy, hidden_entropy, output_entropy]
    
    plt.figure(figsize=(10, 6))
    plt.plot(layers, entropies, 'bo-', linewidth=2, markersize=8)
    plt.ylabel('Entropy (bits)')
    plt.title('Information Compression Through Neural Network')
    plt.grid(True, alpha=0.3)
    
    for i, (layer, ent) in enumerate(zip(layers, entropies)):
        plt.annotate(f'{ent:.2f}', (i, ent), textcoords="offset points", 
                    xytext=(0,10), ha='center')
    
    plt.show()

information_flow_example()
```

## 🎯 Key Insights for Deep Learning

### Information Processing View

Neural networks can be viewed as information processing systems:

1. **Compression**: Early layers compress input information
2. **Relevant Information**: Middle layers extract task-relevant features
3. **Decision**: Final layers make decisions based on compressed representation

### Optimization Perspective

- **Cross-entropy loss** encourages the model to output the true distribution
- **Regularization** can be seen as imposing information constraints
- **Dropout** adds noise, forcing robust representations

### Generalization

- Models that learn minimal sufficient statistics generalize better
- Information bottleneck principle explains generalization
- Trade-off between memorization and compression

### Model Capacity

- Information theory provides bounds on model capacity
- Mutual information between inputs and representations indicates learning
- Compression ratios indicate generalization ability

## 🔮 Advanced Topics

### Information-Theoretic Regularization

**Variational Information Bottleneck:**
$$\min_{\theta} I(X;Z) - \beta I(Z;Y)$$

**Mutual Information Neural Estimation (MINE):**
Use neural networks to estimate mutual information between high-dimensional variables.

### Deep Information Theory

Recent research connections:
- Information bottleneck in deep networks
- Phase transitions during training
- Generalization bounds from information theory

---

*Next: Explore Core Components to understand the building blocks of neural networks.*