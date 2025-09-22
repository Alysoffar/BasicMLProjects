# Probability and Statistics for Deep Learning

## 🎲 Introduction

Probability and statistics form the foundation for understanding uncertainty, making predictions, and designing robust learning algorithms in deep learning.

## 📊 Probability Fundamentals

### Basic Concepts

**Sample Space (Ω)**: The set of all possible outcomes
**Event (A)**: A subset of the sample space
**Probability P(A)**: A measure between 0 and 1

**Axioms of Probability:**
1. $P(A) \geq 0$ for any event A
2. $P(\Omega) = 1$ (certainty)
3. For mutually exclusive events: $P(A \cup B) = P(A) + P(B)$

### Types of Probability

**Marginal Probability**: $P(A)$
- Probability of event A occurring

**Joint Probability**: $P(A, B) = P(A \cap B)$
- Probability of both A and B occurring

**Conditional Probability**: $P(A|B) = \frac{P(A, B)}{P(B)}$
- Probability of A given that B has occurred

### Bayes' Theorem

One of the most important theorems in machine learning:

$$P(A|B) = \frac{P(B|A)P(A)}{P(B)}$$

**Components:**
- $P(A|B)$: Posterior probability
- $P(B|A)$: Likelihood
- $P(A)$: Prior probability
- $P(B)$: Evidence (marginal likelihood)

### Python Implementation

```python
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

# Bayes' theorem example: Medical diagnosis
def bayes_medical_example():
    """
    Example: Testing for a rare disease
    - Disease prevalence: 0.1% (prior)
    - Test sensitivity: 99% (true positive rate)
    - Test specificity: 95% (true negative rate)
    """
    
    # Prior probabilities
    P_disease = 0.001  # 0.1% have the disease
    P_no_disease = 1 - P_disease
    
    # Likelihoods
    P_positive_given_disease = 0.99    # Sensitivity
    P_positive_given_no_disease = 0.05  # 1 - Specificity
    
    # Evidence (total probability of testing positive)
    P_positive = (P_positive_given_disease * P_disease + 
                  P_positive_given_no_disease * P_no_disease)
    
    # Posterior (Bayes' theorem)
    P_disease_given_positive = (P_positive_given_disease * P_disease) / P_positive
    
    print("Bayes' Theorem Example: Medical Diagnosis")
    print(f"Prior P(Disease) = {P_disease:.3f}")
    print(f"Likelihood P(+|Disease) = {P_positive_given_disease:.3f}")
    print(f"Evidence P(+) = {P_positive:.6f}")
    print(f"Posterior P(Disease|+) = {P_disease_given_positive:.4f}")
    print(f"\nEven with 99% accurate test, only {P_disease_given_positive:.1%} chance of having disease!")

bayes_medical_example()
```

## 📈 Random Variables and Distributions

### Random Variables

**Discrete Random Variable**: Takes countable values
**Continuous Random Variable**: Takes values in a continuous range

### Probability Mass Function (PMF)
For discrete random variables:
$$P(X = x) = p(x)$$

### Probability Density Function (PDF)
For continuous random variables:
$$P(a \leq X \leq b) = \int_a^b f(x) dx$$

### Cumulative Distribution Function (CDF)
$$F(x) = P(X \leq x)$$

### Important Distributions

#### 1. Bernoulli Distribution
Models binary outcomes (success/failure):
$$P(X = k) = p^k(1-p)^{1-k}, \quad k \in \{0, 1\}$$

**Parameters:**
- $p$: probability of success

**Applications:** Binary classification, coin flips

#### 2. Gaussian (Normal) Distribution
The most important continuous distribution:
$$f(x) = \frac{1}{\sqrt{2\pi\sigma^2}} \exp\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)$$

**Parameters:**
- $\mu$: mean
- $\sigma^2$: variance

**Properties:**
- Bell-shaped, symmetric
- 68-95-99.7 rule
- Central Limit Theorem

#### 3. Categorical Distribution
Generalization of Bernoulli to k categories:
$$P(X = k) = p_k, \quad \sum_{k=1}^K p_k = 1$$

**Applications:** Multi-class classification

### Python Examples

```python
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

def distribution_examples():
    """Visualize common probability distributions"""
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Bernoulli Distribution
    p = 0.3
    x_bern = [0, 1]
    y_bern = [1-p, p]
    axes[0, 0].bar(x_bern, y_bern, alpha=0.7)
    axes[0, 0].set_title(f'Bernoulli Distribution (p={p})')
    axes[0, 0].set_xlabel('Outcome')
    axes[0, 0].set_ylabel('Probability')
    
    # Binomial Distribution
    n, p = 10, 0.3
    x_binom = np.arange(0, n+1)
    y_binom = stats.binom.pmf(x_binom, n, p)
    axes[0, 1].bar(x_binom, y_binom, alpha=0.7)
    axes[0, 1].set_title(f'Binomial Distribution (n={n}, p={p})')
    axes[0, 1].set_xlabel('Number of successes')
    axes[0, 1].set_ylabel('Probability')
    
    # Poisson Distribution
    lam = 3
    x_pois = np.arange(0, 15)
    y_pois = stats.poisson.pmf(x_pois, lam)
    axes[0, 2].bar(x_pois, y_pois, alpha=0.7)
    axes[0, 2].set_title(f'Poisson Distribution (λ={lam})')
    axes[0, 2].set_xlabel('Number of events')
    axes[0, 2].set_ylabel('Probability')
    
    # Normal Distribution
    mu, sigma = 0, 1
    x_norm = np.linspace(-4, 4, 1000)
    y_norm = stats.norm.pdf(x_norm, mu, sigma)
    axes[1, 0].plot(x_norm, y_norm)
    axes[1, 0].set_title(f'Normal Distribution (μ={mu}, σ={sigma})')
    axes[1, 0].set_xlabel('Value')
    axes[1, 0].set_ylabel('Density')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Exponential Distribution
    lam = 1
    x_exp = np.linspace(0, 5, 1000)
    y_exp = stats.expon.pdf(x_exp, scale=1/lam)
    axes[1, 1].plot(x_exp, y_exp)
    axes[1, 1].set_title(f'Exponential Distribution (λ={lam})')
    axes[1, 1].set_xlabel('Value')
    axes[1, 1].set_ylabel('Density')
    axes[1, 1].grid(True, alpha=0.3)
    
    # Beta Distribution
    a, b = 2, 5
    x_beta = np.linspace(0, 1, 1000)
    y_beta = stats.beta.pdf(x_beta, a, b)
    axes[1, 2].plot(x_beta, y_beta)
    axes[1, 2].set_title(f'Beta Distribution (α={a}, β={b})')
    axes[1, 2].set_xlabel('Value')
    axes[1, 2].set_ylabel('Density')
    axes[1, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

distribution_examples()
```

## 📊 Statistical Measures

### Expectation (Mean)

**Discrete:**
$$E[X] = \sum_x x \cdot P(X = x)$$

**Continuous:**
$$E[X] = \int_{-\infty}^{\infty} x \cdot f(x) dx$$

**Properties:**
- $E[aX + b] = aE[X] + b$ (linearity)
- $E[X + Y] = E[X] + E[Y]$ (additivity)

### Variance

Measures spread around the mean:
$$\text{Var}(X) = E[(X - E[X])^2] = E[X^2] - (E[X])^2$$

**Standard Deviation:**
$$\sigma = \sqrt{\text{Var}(X)}$$

### Covariance

Measures linear relationship between two variables:
$$\text{Cov}(X, Y) = E[(X - E[X])(Y - E[Y])] = E[XY] - E[X]E[Y]$$

### Correlation

Normalized covariance:
$$\rho_{X,Y} = \frac{\text{Cov}(X, Y)}{\sigma_X \sigma_Y}$$

Range: $[-1, 1]$

### Python Implementation

```python
def statistical_measures():
    """Calculate and visualize statistical measures"""
    
    # Generate sample data
    np.random.seed(42)
    n = 1000
    
    # Correlated data
    mean = [0, 0]
    cov = [[1, 0.8], [0.8, 1]]
    x, y = np.random.multivariate_normal(mean, cov, n).T
    
    # Calculate statistics
    mean_x, mean_y = np.mean(x), np.mean(y)
    var_x, var_y = np.var(x), np.var(y)
    std_x, std_y = np.std(x), np.std(y)
    
    # Covariance and correlation
    covariance = np.cov(x, y)[0, 1]
    correlation = np.corrcoef(x, y)[0, 1]
    
    print("Statistical Measures:")
    print(f"Mean X: {mean_x:.3f}, Mean Y: {mean_y:.3f}")
    print(f"Variance X: {var_x:.3f}, Variance Y: {var_y:.3f}")
    print(f"Std Dev X: {std_x:.3f}, Std Dev Y: {std_y:.3f}")
    print(f"Covariance: {covariance:.3f}")
    print(f"Correlation: {correlation:.3f}")
    
    # Visualize
    plt.figure(figsize=(12, 5))
    
    # Scatter plot
    plt.subplot(1, 2, 1)
    plt.scatter(x, y, alpha=0.6)
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.title(f'Correlated Data (ρ = {correlation:.3f})')
    plt.grid(True, alpha=0.3)
    
    # Marginal distributions
    plt.subplot(1, 2, 2)
    plt.hist(x, bins=30, alpha=0.7, label=f'X (μ={mean_x:.2f}, σ={std_x:.2f})')
    plt.hist(y, bins=30, alpha=0.7, label=f'Y (μ={mean_y:.2f}, σ={std_y:.2f})')
    plt.xlabel('Value')
    plt.ylabel('Frequency')
    plt.title('Marginal Distributions')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

statistical_measures()
```

## 🎯 Information Theory

### Entropy

Measures uncertainty in a random variable:
$$H(X) = -\sum_x P(x) \log_2 P(x)$$

**Properties:**
- $H(X) \geq 0$ (non-negative)
- $H(X) = 0$ when X is deterministic
- Maximum when X is uniform

### Cross-Entropy

Measures difference between two probability distributions:
$$H(p, q) = -\sum_x p(x) \log q(x)$$

**Applications:** Loss function in classification

### Kullback-Leibler (KL) Divergence

Measures how one distribution differs from another:
$$D_{KL}(p \parallel q) = \sum_x p(x) \log \frac{p(x)}{q(x)}$$

**Properties:**
- $D_{KL}(p \parallel q) \geq 0$
- $D_{KL}(p \parallel q) = 0$ if and only if $p = q$
- Not symmetric: $D_{KL}(p \parallel q) \neq D_{KL}(q \parallel p)$

### Mutual Information

Measures mutual dependence between variables:
$$I(X; Y) = \sum_x \sum_y p(x,y) \log \frac{p(x,y)}{p(x)p(y)}$$

### Python Implementation

```python
def information_theory_examples():
    """Demonstrate information theory concepts"""
    
    # Entropy calculation
    def entropy(probs):
        """Calculate entropy of a probability distribution"""
        probs = np.array(probs)
        probs = probs[probs > 0]  # Remove zeros to avoid log(0)
        return -np.sum(probs * np.log2(probs))
    
    def cross_entropy(p, q):
        """Calculate cross-entropy between two distributions"""
        p = np.array(p)
        q = np.array(q)
        q = np.clip(q, 1e-15, 1)  # Avoid log(0)
        return -np.sum(p * np.log(q))
    
    def kl_divergence(p, q):
        """Calculate KL divergence D_KL(p || q)"""
        p = np.array(p)
        q = np.array(q)
        q = np.clip(q, 1e-15, 1)  # Avoid division by 0
        return np.sum(p * np.log(p / q))
    
    # Example distributions
    uniform = [0.25, 0.25, 0.25, 0.25]  # Maximum entropy
    skewed = [0.7, 0.2, 0.08, 0.02]     # Lower entropy
    deterministic = [1.0, 0.0, 0.0, 0.0]  # Zero entropy
    
    # Calculate entropies
    h_uniform = entropy(uniform)
    h_skewed = entropy(skewed)
    h_deterministic = entropy(deterministic)
    
    print("Information Theory Examples:")
    print(f"Entropy of uniform distribution: {h_uniform:.3f} bits")
    print(f"Entropy of skewed distribution: {h_skewed:.3f} bits")
    print(f"Entropy of deterministic distribution: {h_deterministic:.3f} bits")
    
    # Cross-entropy and KL divergence
    ce = cross_entropy(uniform, skewed)
    kl = kl_divergence(uniform, skewed)
    
    print(f"\nCross-entropy H(uniform, skewed): {ce:.3f}")
    print(f"KL divergence D_KL(uniform || skewed): {kl:.3f}")
    print(f"Relationship: CE = H + KL = {h_uniform:.3f} + {kl:.3f} = {h_uniform + kl:.3f}")
    
    # Visualize
    x = range(len(uniform))
    
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 3, 1)
    plt.bar(x, uniform, alpha=0.7, label=f'H = {h_uniform:.2f}')
    plt.title('Uniform Distribution')
    plt.ylabel('Probability')
    plt.legend()
    
    plt.subplot(1, 3, 2)
    plt.bar(x, skewed, alpha=0.7, label=f'H = {h_skewed:.2f}')
    plt.title('Skewed Distribution')
    plt.ylabel('Probability')
    plt.legend()
    
    plt.subplot(1, 3, 3)
    plt.bar(x, deterministic, alpha=0.7, label=f'H = {h_deterministic:.2f}')
    plt.title('Deterministic Distribution')
    plt.ylabel('Probability')
    plt.legend()
    
    plt.tight_layout()
    plt.show()

information_theory_examples()
```

## 🤖 Applications in Deep Learning

### 1. Loss Functions

**Cross-Entropy Loss** (Classification):
$$L = -\sum_i y_i \log(\hat{y}_i)$$

Where $y_i$ is the true label and $\hat{y}_i$ is the predicted probability.

**Mean Squared Error** (Regression):
$$L = \frac{1}{n}\sum_i (y_i - \hat{y}_i)^2$$

### 2. Regularization

**L2 Regularization** (Ridge):
$$L_{total} = L_{data} + \lambda \sum_i w_i^2$$

**L1 Regularization** (Lasso):
$$L_{total} = L_{data} + \lambda \sum_i |w_i|$$

### 3. Bayesian Neural Networks

Treat weights as random variables with probability distributions:
$$P(w|D) = \frac{P(D|w)P(w)}{P(D)}$$

### 4. Variational Inference

Approximate complex posterior distributions with simpler ones:
$$\min_q D_{KL}(q(w) \parallel p(w|D))$$

### Python Example: Classification Loss

```python
import torch
import torch.nn.functional as F

def classification_loss_example():
    """Demonstrate classification loss functions"""
    
    # Simulated data
    batch_size = 5
    num_classes = 3
    
    # True labels (one-hot)
    true_labels = torch.tensor([0, 1, 2, 0, 1])
    true_probs = F.one_hot(true_labels, num_classes).float()
    
    # Predicted logits
    logits = torch.randn(batch_size, num_classes)
    pred_probs = F.softmax(logits, dim=1)
    
    # Cross-entropy loss
    ce_loss = F.cross_entropy(logits, true_labels)
    
    # Manual cross-entropy calculation
    manual_ce = -torch.sum(true_probs * torch.log(pred_probs + 1e-15)) / batch_size
    
    print("Classification Loss Example:")
    print(f"True labels: {true_labels.tolist()}")
    print(f"Predicted probabilities:\n{pred_probs}")
    print(f"Cross-entropy loss (PyTorch): {ce_loss:.4f}")
    print(f"Cross-entropy loss (manual): {manual_ce:.4f}")
    
    # KL divergence between true and predicted distributions
    kl_div = F.kl_div(torch.log(pred_probs + 1e-15), true_probs, reduction='batchmean')
    print(f"KL divergence: {kl_div:.4f}")

classification_loss_example()
```

## 📈 Statistical Learning Theory

### Bias-Variance Tradeoff

Total error can be decomposed as:
$$\text{Error} = \text{Bias}^2 + \text{Variance} + \text{Irreducible Error}$$

**Bias**: Error from oversimplified assumptions
**Variance**: Error from sensitivity to training data
**Irreducible Error**: Noise in the data

### Overfitting and Underfitting

**Overfitting**: High variance, low bias
- Model memorizes training data
- Poor generalization

**Underfitting**: High bias, low variance
- Model too simple
- Cannot capture underlying patterns

### Central Limit Theorem

For large sample sizes, sample means approach normal distribution:
$$\bar{X}_n \sim \mathcal{N}\left(\mu, \frac{\sigma^2}{n}\right)$$

**Implications for deep learning:**
- Batch normalization
- Initialization strategies
- Convergence guarantees

## 🎯 Key Takeaways

### For Deep Learning Practice

1. **Probability Distributions**: Choose appropriate loss functions
2. **Expectation**: Understanding what models optimize
3. **Variance**: Controlling model complexity
4. **Information Theory**: Designing efficient representations
5. **Bayesian Thinking**: Quantifying uncertainty

### Common Applications

1. **Data Augmentation**: Sampling from noise distributions
2. **Dropout**: Bernoulli random variables for regularization
3. **Variational Autoencoders**: Probabilistic latent variables
4. **Generative Models**: Learning probability distributions
5. **Uncertainty Quantification**: Bayesian deep learning

---

*Next: Explore Information Theory in more detail to understand compression and representation learning.*