# 🧠 Word Embeddings and Language Models

## 📋 Overview

Word embeddings represent words as dense vectors in a continuous vector space, capturing semantic relationships between words. Language models predict the probability of word sequences, forming the foundation for many NLP applications.

## 🎯 Learning Objectives

- **Understand** the concept of word embeddings and their advantages
- **Master** Word2Vec, GloVe, and FastText algorithms
- **Explore** contextual embeddings (ELMo, BERT basics)
- **Build** neural language models from scratch
- **Apply** embeddings to downstream NLP tasks

## 🔤 Introduction to Word Embeddings

### Why Word Embeddings?

Traditional approaches like one-hot encoding and bag-of-words have limitations:
- **High dimensionality**: Vocabulary size determines vector dimension
- **Sparsity**: Most elements are zero
- **No semantic information**: No notion of word similarity

Word embeddings solve these problems by mapping words to dense, low-dimensional vectors that capture semantic relationships.

### Key Properties of Good Embeddings

1. **Semantic similarity**: Similar words have similar vectors
2. **Arithmetic relationships**: King - Man + Woman ≈ Queen
3. **Dimensionality**: Typically 50-300 dimensions
4. **Learned from data**: Automatically discovered from text

## 🎯 Word2Vec: Learning Word Representations

### Skip-gram Model

```python
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict, Counter
import random
from sklearn.manifold import TSNE
from sklearn.metrics.pairwise import cosine_similarity
import warnings
warnings.filterwarnings('ignore')

class Word2Vec:
    """Word2Vec implementation using Skip-gram with Negative Sampling"""
    
    def __init__(self, vector_size=100, window=5, min_count=1, negative=5, epochs=100, lr=0.01):
        self.vector_size = vector_size
        self.window = window
        self.min_count = min_count
        self.negative = negative
        self.epochs = epochs
        self.lr = lr
        
        # Vocabulary and mappings
        self.word_to_id = {}
        self.id_to_word = {}
        self.word_counts = Counter()
        
        # Model parameters
        self.W_in = None  # Input word embeddings
        self.W_out = None  # Output word embeddings
        
    def build_vocabulary(self, sentences):
        """Build vocabulary from sentences"""
        # Count words
        for sentence in sentences:
            for word in sentence:
                self.word_counts[word] += 1
        
        # Filter by min_count
        vocab = [word for word, count in self.word_counts.items() if count >= self.min_count]
        
        # Create mappings
        self.word_to_id = {word: i for i, word in enumerate(vocab)}
        self.id_to_word = {i: word for word, i in self.word_to_id.items()}
        self.vocab_size = len(vocab)
        
        print(f"Vocabulary size: {self.vocab_size}")
        return self
    
    def initialize_weights(self):
        """Initialize embedding matrices"""
        # Xavier initialization
        bound = 1.0 / np.sqrt(self.vector_size)
        self.W_in = np.random.uniform(-bound, bound, (self.vocab_size, self.vector_size))
        self.W_out = np.random.uniform(-bound, bound, (self.vocab_size, self.vector_size))
    
    def sigmoid(self, x):
        """Sigmoid activation with numerical stability"""
        x = np.clip(x, -500, 500)  # Prevent overflow
        return 1.0 / (1.0 + np.exp(-x))
    
    def negative_sampling(self, target_id, num_samples):
        """Sample negative examples"""
        # Create probability distribution based on word frequency
        word_probs = np.array([self.word_counts[self.id_to_word[i]] for i in range(self.vocab_size)])
        word_probs = word_probs ** 0.75  # Subsampling factor
        word_probs = word_probs / word_probs.sum()
        
        # Sample negative examples
        negative_samples = []
        while len(negative_samples) < num_samples:
            sample = np.random.choice(self.vocab_size, p=word_probs)
            if sample != target_id:
                negative_samples.append(sample)
        
        return negative_samples
    
    def train_pair(self, center_id, context_id):
        """Train on a single (center, context) pair"""
        # Get embeddings
        center_emb = self.W_in[center_id]  # (vector_size,)
        context_emb = self.W_out[context_id]  # (vector_size,)
        
        # Positive sample
        score = np.dot(center_emb, context_emb)
        prob = self.sigmoid(score)
        
        # Gradient for positive sample
        grad_pos = (1 - prob) * self.lr
        
        # Update embeddings for positive sample
        self.W_in[center_id] += grad_pos * context_emb
        self.W_out[context_id] += grad_pos * center_emb
        
        # Negative samples
        negative_samples = self.negative_sampling(context_id, self.negative)
        
        for neg_id in negative_samples:
            neg_emb = self.W_out[neg_id]
            score = np.dot(center_emb, neg_emb)
            prob = self.sigmoid(score)
            
            # Gradient for negative sample
            grad_neg = -prob * self.lr
            
            # Update embeddings for negative sample
            self.W_in[center_id] += grad_neg * neg_emb
            self.W_out[neg_id] += grad_neg * center_emb
    
    def generate_training_data(self, sentences):
        """Generate (center, context) pairs"""
        pairs = []
        
        for sentence in sentences:
            for i, center_word in enumerate(sentence):
                if center_word not in self.word_to_id:
                    continue
                
                center_id = self.word_to_id[center_word]
                
                # Get context words within window
                start = max(0, i - self.window)
                end = min(len(sentence), i + self.window + 1)
                
                for j in range(start, end):
                    if j != i and sentence[j] in self.word_to_id:
                        context_id = self.word_to_id[sentence[j]]
                        pairs.append((center_id, context_id))
        
        return pairs
    
    def train(self, sentences):
        """Train Word2Vec model"""
        print("Building vocabulary...")
        self.build_vocabulary(sentences)
        
        print("Initializing weights...")
        self.initialize_weights()
        
        print("Generating training pairs...")
        training_pairs = self.generate_training_data(sentences)
        print(f"Training pairs: {len(training_pairs)}")
        
        print("Training model...")
        for epoch in range(self.epochs):
            # Shuffle training pairs
            random.shuffle(training_pairs)
            
            epoch_loss = 0
            for center_id, context_id in training_pairs:
                self.train_pair(center_id, context_id)
            
            if (epoch + 1) % 20 == 0:
                print(f"Epoch {epoch + 1}/{self.epochs} completed")
        
        print("Training completed!")
        return self
    
    def get_vector(self, word):
        """Get embedding vector for a word"""
        if word in self.word_to_id:
            word_id = self.word_to_id[word]
            return self.W_in[word_id]
        else:
            return np.zeros(self.vector_size)
    
    def similarity(self, word1, word2):
        """Calculate cosine similarity between two words"""
        vec1 = self.get_vector(word1)
        vec2 = self.get_vector(word2)
        
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0
        
        return np.dot(vec1, vec2) / (norm1 * norm2)
    
    def most_similar(self, word, top_n=10):
        """Find most similar words"""
        if word not in self.word_to_id:
            return []
        
        word_vec = self.get_vector(word)
        similarities = []
        
        for other_word in self.word_to_id:
            if other_word != word:
                sim = self.similarity(word, other_word)
                similarities.append((other_word, sim))
        
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_n]
    
    def analogy(self, word_a, word_b, word_c, top_n=5):
        """Solve analogy: word_a is to word_b as word_c is to ?"""
        if not all(word in self.word_to_id for word in [word_a, word_b, word_c]):
            return []
        
        # Calculate: word_b - word_a + word_c
        vec_a = self.get_vector(word_a)
        vec_b = self.get_vector(word_b)
        vec_c = self.get_vector(word_c)
        
        target_vec = vec_b - vec_a + vec_c
        
        # Find closest words
        similarities = []
        for word in self.word_to_id:
            if word not in [word_a, word_b, word_c]:
                word_vec = self.get_vector(word)
                sim = np.dot(target_vec, word_vec) / (np.linalg.norm(target_vec) * np.linalg.norm(word_vec))
                similarities.append((word, sim))
        
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_n]

def demonstrate_word2vec():
    """Demonstrate Word2Vec training and usage"""
    
    # Sample corpus (in practice, use much larger corpus)
    sentences = [
        ['the', 'cat', 'sat', 'on', 'the', 'mat'],
        ['the', 'dog', 'ran', 'in', 'the', 'park'],
        ['cats', 'like', 'to', 'sit', 'in', 'the', 'sun'],
        ['dogs', 'love', 'to', 'run', 'and', 'play'],
        ['the', 'sun', 'is', 'shining', 'bright'],
        ['animals', 'need', 'food', 'and', 'water'],
        ['pets', 'are', 'loyal', 'companions'],
        ['the', 'park', 'has', 'many', 'trees'],
        ['trees', 'provide', 'shade', 'from', 'sun'],
        ['water', 'is', 'essential', 'for', 'life'],
        ['bright', 'light', 'comes', 'from', 'the', 'sun'],
        ['loyal', 'dogs', 'protect', 'their', 'owners'],
        ['cats', 'and', 'dogs', 'are', 'popular', 'pets'],
        ['the', 'mat', 'is', 'soft', 'and', 'comfortable'],
        ['companions', 'provide', 'emotional', 'support']
    ]
    
    # Train Word2Vec model
    print("🧠 Training Word2Vec Model")
    print("=" * 40)
    
    model = Word2Vec(vector_size=50, window=3, epochs=100, lr=0.01)
    model.train(sentences)
    
    # Test similarity
    print("\n🔍 Word Similarities:")
    test_words = ['cat', 'dog', 'sun', 'park']
    
    for word in test_words:
        if word in model.word_to_id:
            similar_words = model.most_similar(word, top_n=3)
            print(f"Most similar to '{word}':")
            for similar_word, similarity in similar_words:
                print(f"  {similar_word}: {similarity:.3f}")
            print()
    
    # Test analogies
    print("🧩 Word Analogies:")
    analogies = [
        ('cat', 'cats', 'dog'),  # cat:cats :: dog:?
        ('sun', 'bright', 'water'),  # sun:bright :: water:?
    ]
    
    for word_a, word_b, word_c in analogies:
        results = model.analogy(word_a, word_b, word_c, top_n=3)
        print(f"{word_a}:{word_b} :: {word_c}:?")
        for word, score in results:
            print(f"  {word}: {score:.3f}")
        print()
    
    # Visualize embeddings
    words_to_plot = list(model.word_to_id.keys())[:15]  # First 15 words
    embeddings = np.array([model.get_vector(word) for word in words_to_plot])
    
    # Apply t-SNE for visualization
    tsne = TSNE(n_components=2, random_state=42, perplexity=5)
    embeddings_2d = tsne.fit_transform(embeddings)
    
    plt.figure(figsize=(12, 8))
    plt.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], alpha=0.7, s=100)
    
    for i, word in enumerate(words_to_plot):
        plt.annotate(word, (embeddings_2d[i, 0], embeddings_2d[i, 1]), 
                    xytext=(5, 5), textcoords='offset points', fontsize=12)
    
    plt.title('Word2Vec Embeddings Visualization (t-SNE)')
    plt.xlabel('t-SNE Dimension 1')
    plt.ylabel('t-SNE Dimension 2')
    plt.grid(True, alpha=0.3)
    plt.show()
    
    return model

# Demonstrate Word2Vec
word2vec_model = demonstrate_word2vec()
```

## 🌟 Advanced Embedding Techniques

### GloVe (Global Vectors for Word Representation)

```python
class GloVe:
    """Global Vectors (GloVe) implementation"""
    
    def __init__(self, vector_size=100, max_vocab=None, min_count=1, 
                 x_max=100, alpha=0.75, epochs=50, lr=0.05):
        self.vector_size = vector_size
        self.max_vocab = max_vocab
        self.min_count = min_count
        self.x_max = x_max
        self.alpha = alpha
        self.epochs = epochs
        self.lr = lr
        
        # Vocabulary
        self.word_to_id = {}
        self.id_to_word = {}
        self.word_counts = Counter()
        
        # Embeddings
        self.W = None  # Main word vectors
        self.W_tilde = None  # Context word vectors
        self.b = None  # Word biases
        self.b_tilde = None  # Context biases
        
        # Co-occurrence matrix
        self.cooccurrence = None
    
    def build_vocabulary(self, sentences):
        """Build vocabulary from sentences"""
        # Count words
        for sentence in sentences:
            for word in sentence:
                self.word_counts[word] += 1
        
        # Filter by min_count and max_vocab
        vocab_items = [(word, count) for word, count in self.word_counts.items() 
                      if count >= self.min_count]
        
        if self.max_vocab:
            vocab_items = sorted(vocab_items, key=lambda x: x[1], reverse=True)[:self.max_vocab]
        
        vocab = [word for word, count in vocab_items]
        
        # Create mappings
        self.word_to_id = {word: i for i, word in enumerate(vocab)}
        self.id_to_word = {i: word for word, i in self.word_to_id.items()}
        self.vocab_size = len(vocab)
        
        print(f"GloVe vocabulary size: {self.vocab_size}")
        return self
    
    def build_cooccurrence_matrix(self, sentences, window_size=5):
        """Build co-occurrence matrix"""
        cooccur = defaultdict(float)
        
        for sentence in sentences:
            for i, center_word in enumerate(sentence):
                if center_word not in self.word_to_id:
                    continue
                
                center_id = self.word_to_id[center_word]
                
                # Context window
                start = max(0, i - window_size)
                end = min(len(sentence), i + window_size + 1)
                
                for j in range(start, end):
                    if j != i and sentence[j] in self.word_to_id:
                        context_id = self.word_to_id[sentence[j]]
                        distance = abs(i - j)
                        cooccur[(center_id, context_id)] += 1.0 / distance
        
        # Convert to matrix format for training
        self.cooccurrence = []
        for (i, j), count in cooccur.items():
            self.cooccurrence.append((i, j, count))
        
        print(f"Co-occurrence pairs: {len(self.cooccurrence)}")
        return self
    
    def initialize_parameters(self):
        """Initialize model parameters"""
        # Xavier initialization
        bound = 1.0 / np.sqrt(self.vector_size)
        
        self.W = np.random.uniform(-bound, bound, (self.vocab_size, self.vector_size))
        self.W_tilde = np.random.uniform(-bound, bound, (self.vocab_size, self.vector_size))
        self.b = np.random.uniform(-bound, bound, self.vocab_size)
        self.b_tilde = np.random.uniform(-bound, bound, self.vocab_size)
    
    def weighting_function(self, x):
        """GloVe weighting function"""
        if x < self.x_max:
            return (x / self.x_max) ** self.alpha
        else:
            return 1.0
    
    def train(self, sentences, window_size=5):
        """Train GloVe model"""
        print("Building vocabulary...")
        self.build_vocabulary(sentences)
        
        print("Building co-occurrence matrix...")
        self.build_cooccurrence_matrix(sentences, window_size)
        
        print("Initializing parameters...")
        self.initialize_parameters()
        
        print("Training GloVe model...")
        
        for epoch in range(self.epochs):
            total_cost = 0.0
            
            # Shuffle co-occurrence data
            random.shuffle(self.cooccurrence)
            
            for i, j, x_ij in self.cooccurrence:
                # Weight
                weight = self.weighting_function(x_ij)
                
                # Prediction
                diff = np.dot(self.W[i], self.W_tilde[j]) + self.b[i] + self.b_tilde[j] - np.log(x_ij)
                
                # Cost
                cost = weight * (diff ** 2)
                total_cost += cost
                
                # Gradients
                grad_main = weight * diff * self.W_tilde[j]
                grad_context = weight * diff * self.W[i]
                grad_bias_main = weight * diff
                grad_bias_context = weight * diff
                
                # Updates
                self.W[i] -= self.lr * grad_main
                self.W_tilde[j] -= self.lr * grad_context
                self.b[i] -= self.lr * grad_bias_main
                self.b_tilde[j] -= self.lr * grad_bias_context
            
            if (epoch + 1) % 10 == 0:
                avg_cost = total_cost / len(self.cooccurrence)
                print(f"Epoch {epoch + 1}/{self.epochs}, Average cost: {avg_cost:.4f}")
        
        print("GloVe training completed!")
        return self
    
    def get_vector(self, word):
        """Get final embedding (average of main and context vectors)"""
        if word in self.word_to_id:
            word_id = self.word_to_id[word]
            return (self.W[word_id] + self.W_tilde[word_id]) / 2.0
        else:
            return np.zeros(self.vector_size)
    
    def similarity(self, word1, word2):
        """Calculate cosine similarity"""
        vec1 = self.get_vector(word1)
        vec2 = self.get_vector(word2)
        
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0
        
        return np.dot(vec1, vec2) / (norm1 * norm2)
    
    def most_similar(self, word, top_n=10):
        """Find most similar words"""
        if word not in self.word_to_id:
            return []
        
        similarities = []
        for other_word in self.word_to_id:
            if other_word != word:
                sim = self.similarity(word, other_word)
                similarities.append((other_word, sim))
        
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_n]

def demonstrate_glove():
    """Demonstrate GloVe training"""
    
    # Use same corpus as Word2Vec for comparison
    sentences = [
        ['the', 'cat', 'sat', 'on', 'the', 'mat'],
        ['the', 'dog', 'ran', 'in', 'the', 'park'],
        ['cats', 'like', 'to', 'sit', 'in', 'the', 'sun'],
        ['dogs', 'love', 'to', 'run', 'and', 'play'],
        ['the', 'sun', 'is', 'shining', 'bright'],
        ['animals', 'need', 'food', 'and', 'water'],
        ['pets', 'are', 'loyal', 'companions'],
        ['the', 'park', 'has', 'many', 'trees'],
        ['trees', 'provide', 'shade', 'from', 'sun'],
        ['water', 'is', 'essential', 'for', 'life']
    ]
    
    print("\n🌟 Training GloVe Model")
    print("=" * 40)
    
    glove_model = GloVe(vector_size=50, epochs=30, lr=0.1)
    glove_model.train(sentences, window_size=3)
    
    # Test similarities
    print("\n🔍 GloVe Word Similarities:")
    test_words = ['cat', 'dog', 'sun']
    
    for word in test_words:
        if word in glove_model.word_to_id:
            similar_words = glove_model.most_similar(word, top_n=3)
            print(f"Most similar to '{word}':")
            for similar_word, similarity in similar_words:
                print(f"  {similar_word}: {similarity:.3f}")
            print()
    
    return glove_model

# Demonstrate GloVe
glove_model = demonstrate_glove()
```

## 🧬 Neural Language Models

### Simple LSTM Language Model

```python
class SimpleLSTMLanguageModel:
    """Simple LSTM-based language model implementation"""
    
    def __init__(self, vocab_size, embedding_dim=128, hidden_dim=256, num_layers=2):
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # Word mappings
        self.word_to_id = {}
        self.id_to_word = {}
        
        # LSTM parameters (simplified - in practice use PyTorch/TensorFlow)
        self.embeddings = None
        self.lstm_weights = {}
        self.output_weights = None
        
    def build_vocabulary(self, texts):
        """Build vocabulary from texts"""
        vocab = set()
        for text in texts:
            vocab.update(text.lower().split())
        
        # Add special tokens
        vocab.add('<START>')
        vocab.add('<END>')
        vocab.add('<UNK>')
        
        # Create mappings
        vocab_list = sorted(list(vocab))
        self.word_to_id = {word: i for i, word in enumerate(vocab_list)}
        self.id_to_word = {i: word for word, i in self.word_to_id.items()}
        self.vocab_size = len(vocab_list)
        
        print(f"LSTM Language Model vocabulary size: {self.vocab_size}")
        return self
    
    def text_to_sequence(self, text, max_length=None):
        """Convert text to sequence of token IDs"""
        words = ['<START>'] + text.lower().split() + ['<END>']
        
        if max_length:
            words = words[:max_length]
        
        sequence = []
        for word in words:
            if word in self.word_to_id:
                sequence.append(self.word_to_id[word])
            else:
                sequence.append(self.word_to_id['<UNK>'])
        
        return sequence
    
    def create_training_data(self, texts, sequence_length=10):
        """Create training sequences"""
        X, y = [], []
        
        for text in texts:
            sequence = self.text_to_sequence(text)
            
            # Create overlapping sequences
            for i in range(len(sequence) - sequence_length):
                X.append(sequence[i:i + sequence_length])
                y.append(sequence[i + sequence_length])
        
        return np.array(X), np.array(y)
    
    def softmax(self, x):
        """Stable softmax function"""
        exp_x = np.exp(x - np.max(x))
        return exp_x / np.sum(exp_x)
    
    def predict_next_word(self, sequence, temperature=1.0):
        """Predict next word given sequence (simplified)"""
        # This is a simplified prediction - real implementation would use LSTM forward pass
        
        # For demonstration, use simple n-gram like probability
        if len(sequence) >= 2:
            last_two = tuple(sequence[-2:])
            
            # Simple lookup based on last two words (very simplified)
            candidates = list(range(self.vocab_size))
            probs = np.random.dirichlet(np.ones(self.vocab_size))  # Random for demo
            
            # Apply temperature
            if temperature != 1.0:
                probs = np.power(probs, 1.0 / temperature)
                probs = probs / np.sum(probs)
            
            # Sample from distribution
            next_word_id = np.random.choice(candidates, p=probs)
            return next_word_id
        else:
            return np.random.choice(self.vocab_size)
    
    def generate_text(self, seed_text="", max_length=20, temperature=1.0):
        """Generate text using the language model"""
        if seed_text:
            sequence = self.text_to_sequence(seed_text)
        else:
            sequence = [self.word_to_id['<START>']]
        
        generated = sequence.copy()
        
        for _ in range(max_length):
            next_word_id = self.predict_next_word(generated, temperature)
            
            if next_word_id == self.word_to_id['<END>']:
                break
            
            generated.append(next_word_id)
        
        # Convert back to words
        words = [self.id_to_word[word_id] for word_id in generated 
                if word_id != self.word_to_id['<START>']]
        
        return ' '.join(words)

def demonstrate_lstm_language_model():
    """Demonstrate LSTM language model"""
    
    # Sample training texts
    training_texts = [
        "the cat sat on the mat and looked around",
        "dogs love to run and play in the park",
        "the sun is shining bright in the sky",
        "cats like to sleep in warm sunny places",
        "children play games in the park every day",
        "birds fly high in the blue sky above",
        "flowers bloom in spring when weather is warm",
        "people walk their dogs in the morning"
    ]
    
    print("\n🧬 LSTM Language Model Demo")
    print("=" * 40)
    
    # Build model
    model = SimpleLSTMLanguageModel(vocab_size=1000, embedding_dim=64, hidden_dim=128)
    model.build_vocabulary(training_texts)
    
    # Create training data
    X, y = model.create_training_data(training_texts, sequence_length=5)
    print(f"Training sequences: {len(X)}")
    
    # Generate text with different temperatures
    print("\n📝 Text Generation:")
    
    for temperature in [0.5, 1.0, 1.5]:
        print(f"\nTemperature {temperature}:")
        for i in range(3):
            generated = model.generate_text(seed_text="the cat", max_length=10, temperature=temperature)
            print(f"  {i+1}: {generated}")
    
    return model

# Demonstrate LSTM Language Model
lstm_model = demonstrate_lstm_language_model()
```

## 📊 Embedding Evaluation Methods

### Intrinsic Evaluation

```python
class EmbeddingEvaluator:
    """Evaluate word embeddings using various metrics"""
    
    def __init__(self, embeddings_dict):
        """
        embeddings_dict: Dictionary mapping words to their embedding vectors
        """
        self.embeddings = embeddings_dict
        self.vocab = set(embeddings_dict.keys())
    
    def word_similarity_evaluation(self, word_pairs_with_scores):
        """
        Evaluate on word similarity datasets
        word_pairs_with_scores: List of (word1, word2, human_score) tuples
        """
        model_scores = []
        human_scores = []
        
        for word1, word2, human_score in word_pairs_with_scores:
            if word1 in self.vocab and word2 in self.vocab:
                vec1 = self.embeddings[word1]
                vec2 = self.embeddings[word2]
                
                # Cosine similarity
                norm1 = np.linalg.norm(vec1)
                norm2 = np.linalg.norm(vec2)
                
                if norm1 > 0 and norm2 > 0:
                    model_score = np.dot(vec1, vec2) / (norm1 * norm2)
                    model_scores.append(model_score)
                    human_scores.append(human_score)
        
        # Calculate correlation
        if len(model_scores) > 1:
            correlation = np.corrcoef(model_scores, human_scores)[0, 1]
            return correlation, len(model_scores)
        else:
            return 0.0, 0
    
    def analogy_evaluation(self, analogies):
        """
        Evaluate on analogy tasks
        analogies: List of (a, b, c, d) tuples where a:b :: c:d
        """
        correct = 0
        total = 0
        
        for a, b, c, d in analogies:
            if all(word in self.vocab for word in [a, b, c, d]):
                # Calculate: b - a + c
                vec_a = self.embeddings[a]
                vec_b = self.embeddings[b]
                vec_c = self.embeddings[c]
                
                target_vec = vec_b - vec_a + vec_c
                
                # Find closest word (excluding a, b, c)
                best_word = None
                best_similarity = -1
                
                for word in self.vocab:
                    if word not in [a, b, c]:
                        word_vec = self.embeddings[word]
                        similarity = np.dot(target_vec, word_vec) / (
                            np.linalg.norm(target_vec) * np.linalg.norm(word_vec)
                        )
                        
                        if similarity > best_similarity:
                            best_similarity = similarity
                            best_word = word
                
                if best_word == d:
                    correct += 1
                total += 1
        
        accuracy = correct / total if total > 0 else 0
        return accuracy, correct, total
    
    def clustering_evaluation(self, word_categories):
        """
        Evaluate clustering quality
        word_categories: Dict mapping category names to lists of words
        """
        from sklearn.cluster import KMeans
        from sklearn.metrics import adjusted_rand_score
        
        # Collect words and their true categories
        words = []
        true_labels = []
        vectors = []
        
        for category, category_words in word_categories.items():
            for word in category_words:
                if word in self.vocab:
                    words.append(word)
                    true_labels.append(category)
                    vectors.append(self.embeddings[word])
        
        if len(vectors) < 2:
            return 0.0
        
        vectors = np.array(vectors)
        
        # Perform k-means clustering
        n_clusters = len(word_categories)
        kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        predicted_labels = kmeans.fit_predict(vectors)
        
        # Calculate adjusted rand index
        ari = adjusted_rand_score(true_labels, predicted_labels)
        return ari

def demonstrate_embedding_evaluation():
    """Demonstrate embedding evaluation methods"""
    
    # Create embeddings dictionary from our trained models
    embeddings_dict = {}
    
    # Use Word2Vec embeddings
    for word in word2vec_model.word_to_id:
        embeddings_dict[word] = word2vec_model.get_vector(word)
    
    evaluator = EmbeddingEvaluator(embeddings_dict)
    
    print("\n📊 Embedding Evaluation")
    print("=" * 40)
    
    # Word similarity evaluation
    word_pairs = [
        ('cat', 'cats', 0.9),
        ('dog', 'dogs', 0.9),
        ('cat', 'dog', 0.7),
        ('sun', 'bright', 0.6),
        ('cat', 'sun', 0.1),
        ('the', 'and', 0.2)
    ]
    
    correlation, num_pairs = evaluator.word_similarity_evaluation(word_pairs)
    print(f"Word Similarity Correlation: {correlation:.3f} ({num_pairs} pairs)")
    
    # Analogy evaluation
    analogies = [
        ('cat', 'cats', 'dog', 'dogs'),
        ('sun', 'bright', 'water', 'wet')  # This might not work well with small corpus
    ]
    
    accuracy, correct, total = evaluator.analogy_evaluation(analogies)
    print(f"Analogy Accuracy: {accuracy:.3f} ({correct}/{total})")
    
    # Clustering evaluation
    word_categories = {
        'animals': ['cat', 'cats', 'dog', 'dogs'],
        'places': ['park', 'mat'],
        'nature': ['sun', 'trees', 'water']
    }
    
    clustering_score = evaluator.clustering_evaluation(word_categories)
    print(f"Clustering Score (ARI): {clustering_score:.3f}")

demonstrate_embedding_evaluation()
```

## 🌟 Contextual Embeddings Introduction

### Understanding Context

```python
def demonstrate_contextual_embeddings():
    """Demonstrate the concept of contextual embeddings"""
    
    print("\n🎭 Contextual vs Static Embeddings")
    print("=" * 50)
    
    # Example sentences showing polysemy (multiple meanings)
    examples = [
        {
            'word': 'bank',
            'sentences': [
                "I went to the bank to deposit money",
                "The river bank was covered with flowers",
                "The pilot had to bank the airplane to the left"
            ]
        },
        {
            'word': 'bark',
            'sentences': [
                "The dog's bark was very loud",
                "The tree bark was rough to touch",
                "The captain ordered the crew to bark commands"
            ]
        },
        {
            'word': 'light',
            'sentences': [
                "The light from the sun was bright",
                "The bag was very light to carry",
                "Please light the candle for dinner"
            ]
        }
    ]
    
    print("Examples of why context matters:")
    print()
    
    for example in examples:
        word = example['word']
        sentences = example['sentences']
        
        print(f"Word: '{word}'")
        for i, sentence in enumerate(sentences, 1):
            print(f"  {i}. {sentence}")
        print(f"  → Different meanings require different embeddings!")
        print()
    
    print("Static embeddings (Word2Vec, GloVe):")
    print("  ✗ One vector per word type")
    print("  ✗ Cannot handle polysemy")
    print("  ✗ No context awareness")
    print()
    
    print("Contextual embeddings (ELMo, BERT):")
    print("  ✓ Different vectors for different contexts")
    print("  ✓ Handle polysemy naturally")
    print("  ✓ Context-dependent representations")
    print()
    
    # Simulate contextual embedding differences
    print("Simulated contextual similarity scores:")
    print("(In real contextual models like BERT)")
    print()
    
    # Example: 'bank' in different contexts
    contexts = [
        "financial bank",
        "river bank", 
        "airplane bank"
    ]
    
    # Simulated similarities (would be computed by actual model)
    similarities = np.array([
        [1.0, 0.2, 0.3],  # financial bank
        [0.2, 1.0, 0.1],  # river bank
        [0.3, 0.1, 1.0]   # airplane bank
    ])
    
    print("Contextual similarities for 'bank':")
    for i, context1 in enumerate(contexts):
        for j, context2 in enumerate(contexts):
            if i < j:
                sim = similarities[i, j]
                print(f"  '{context1}' vs '{context2}': {sim:.1f}")
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(similarities, annot=True, cmap='Blues', 
                xticklabels=contexts, yticklabels=contexts,
                fmt='.1f')
    plt.title("Contextual Embedding Similarities for 'bank'")
    plt.tight_layout()
    plt.show()

demonstrate_contextual_embeddings()
```

## 🎯 Practical Applications of Embeddings

### Document Similarity and Clustering

```python
class DocumentEmbedder:
    """Create document embeddings from word embeddings"""
    
    def __init__(self, word_embeddings):
        self.word_embeddings = word_embeddings
        self.embedding_dim = len(next(iter(word_embeddings.values())))
    
    def simple_average(self, document):
        """Simple averaging of word embeddings"""
        words = document.lower().split()
        vectors = []
        
        for word in words:
            if word in self.word_embeddings:
                vectors.append(self.word_embeddings[word])
        
        if vectors:
            return np.mean(vectors, axis=0)
        else:
            return np.zeros(self.embedding_dim)
    
    def tfidf_weighted_average(self, documents):
        """TF-IDF weighted average of word embeddings"""
        from sklearn.feature_extraction.text import TfidfVectorizer
        
        # Calculate TF-IDF weights
        vectorizer = TfidfVectorizer()
        tfidf_matrix = vectorizer.fit_transform(documents)
        feature_names = vectorizer.get_feature_names_out()
        
        doc_embeddings = []
        
        for doc_idx, document in enumerate(documents):
            words = document.lower().split()
            weighted_vectors = []
            
            for word in words:
                if word in self.word_embeddings and word in feature_names:
                    # Get TF-IDF weight
                    word_idx = list(feature_names).index(word)
                    tfidf_weight = tfidf_matrix[doc_idx, word_idx]
                    
                    # Weight the embedding
                    weighted_vector = tfidf_weight * self.word_embeddings[word]
                    weighted_vectors.append(weighted_vector)
            
            if weighted_vectors:
                doc_embedding = np.sum(weighted_vectors, axis=0)
            else:
                doc_embedding = np.zeros(self.embedding_dim)
            
            doc_embeddings.append(doc_embedding)
        
        return np.array(doc_embeddings)

def demonstrate_document_embeddings():
    """Demonstrate document embeddings and clustering"""
    
    # Sample documents
    documents = [
        "cats and dogs are popular pets that bring joy to families",
        "the sun shines bright and provides energy for all life on earth",
        "dogs love to run and play fetch with their owners in parks",
        "solar energy from the sun is a renewable source of power",
        "cats like to sleep in warm sunny spots during the day",
        "trees and plants need sunlight to grow and produce oxygen",
        "pet owners should provide proper care and nutrition for animals",
        "renewable energy sources help protect our environment"
    ]
    
    # Create embeddings dictionary
    embeddings_dict = {}
    for word in word2vec_model.word_to_id:
        embeddings_dict[word] = word2vec_model.get_vector(word)
    
    doc_embedder = DocumentEmbedder(embeddings_dict)
    
    print("\n📄 Document Embeddings and Clustering")
    print("=" * 45)
    
    # Method 1: Simple averaging
    simple_embeddings = np.array([doc_embedder.simple_average(doc) for doc in documents])
    
    # Method 2: TF-IDF weighted averaging
    tfidf_embeddings = doc_embedder.tfidf_weighted_average(documents)
    
    # Document similarity matrix
    def compute_similarity_matrix(embeddings):
        n_docs = len(embeddings)
        similarity_matrix = np.zeros((n_docs, n_docs))
        
        for i in range(n_docs):
            for j in range(n_docs):
                if i != j:
                    sim = cosine_similarity([embeddings[i]], [embeddings[j]])[0, 0]
                    similarity_matrix[i, j] = sim
                else:
                    similarity_matrix[i, j] = 1.0
        
        return similarity_matrix
    
    # Compute similarities
    simple_sim_matrix = compute_similarity_matrix(simple_embeddings)
    tfidf_sim_matrix = compute_similarity_matrix(tfidf_embeddings)
    
    # Visualization
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Simple averaging similarities
    sns.heatmap(simple_sim_matrix, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=[f'Doc {i+1}' for i in range(len(documents))],
                yticklabels=[f'Doc {i+1}' for i in range(len(documents))],
                ax=axes[0])
    axes[0].set_title('Document Similarities\n(Simple Averaging)')
    
    # TF-IDF weighted similarities
    sns.heatmap(tfidf_sim_matrix, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=[f'Doc {i+1}' for i in range(len(documents))],
                yticklabels=[f'Doc {i+1}' for i in range(len(documents))],
                ax=axes[1])
    axes[1].set_title('Document Similarities\n(TF-IDF Weighted)')
    
    plt.tight_layout()
    plt.show()
    
    # Document clustering
    from sklearn.cluster import KMeans
    
    # Cluster documents
    n_clusters = 3
    kmeans_simple = KMeans(n_clusters=n_clusters, random_state=42)
    clusters_simple = kmeans_simple.fit_predict(simple_embeddings)
    
    kmeans_tfidf = KMeans(n_clusters=n_clusters, random_state=42)
    clusters_tfidf = kmeans_tfidf.fit_predict(tfidf_embeddings)
    
    print("Document Clustering Results:")
    print()
    
    print("Simple Averaging Clusters:")
    for cluster_id in range(n_clusters):
        cluster_docs = [i for i, c in enumerate(clusters_simple) if c == cluster_id]
        print(f"  Cluster {cluster_id + 1}:")
        for doc_idx in cluster_docs:
            print(f"    Doc {doc_idx + 1}: {documents[doc_idx][:50]}...")
        print()
    
    print("TF-IDF Weighted Clusters:")
    for cluster_id in range(n_clusters):
        cluster_docs = [i for i, c in enumerate(clusters_tfidf) if c == cluster_id]
        print(f"  Cluster {cluster_id + 1}:")
        for doc_idx in cluster_docs:
            print(f"    Doc {doc_idx + 1}: {documents[doc_idx][:50]}...")
        print()

demonstrate_document_embeddings()
```

## 🚀 Modern Embedding Techniques Overview

### Pre-trained Embeddings and Transfer Learning

```python
def modern_embeddings_overview():
    """Overview of modern embedding techniques"""
    
    print("\n🚀 Modern Embedding Techniques")
    print("=" * 40)
    
    techniques = {
        "Static Embeddings": {
            "Word2Vec (2013)": {
                "approach": "Skip-gram / CBOW",
                "pros": ["Fast training", "Good for similarity tasks"],
                "cons": ["No context awareness", "Fixed vocabulary"]
            },
            "GloVe (2014)": {
                "approach": "Global co-occurrence statistics",
                "pros": ["Global + local statistics", "Linear structure"],
                "cons": ["No context awareness", "Large memory requirements"]
            },
            "FastText (2016)": {
                "approach": "Subword information",
                "pros": ["Handles OOV words", "Good for morphologically rich languages"],
                "cons": ["No context awareness", "Larger model size"]
            }
        },
        
        "Contextual Embeddings": {
            "ELMo (2018)": {
                "approach": "Bidirectional LSTM",
                "pros": ["Context-dependent", "Pre-trained"],
                "cons": ["Computationally expensive", "Limited by LSTM"]
            },
            "BERT (2018)": {
                "approach": "Bidirectional Transformer",
                "pros": ["Truly bidirectional", "State-of-the-art performance"],
                "cons": ["Very large models", "Computationally intensive"]
            },
            "GPT (2018-2023)": {
                "approach": "Autoregressive Transformer",
                "pros": ["Excellent generation", "Scalable"],
                "cons": ["Unidirectional", "Large computational requirements"]
            }
        },
        
        "Modern Approaches": {
            "RoBERTa (2019)": {
                "approach": "Optimized BERT training",
                "pros": ["Better than BERT", "Robust optimization"],
                "cons": ["Even larger training requirements"]
            },
            "ELECTRA (2020)": {
                "approach": "Replaced token detection",
                "pros": ["More efficient training", "Good performance"],
                "cons": ["Complex training setup"]
            },
            "T5 (2019)": {
                "approach": "Text-to-text transfer",
                "pros": ["Unified framework", "Versatile"],
                "cons": ["Very large models"]
            }
        }
    }
    
    for category, models in techniques.items():
        print(f"\n📚 {category}:")
        for model_name, details in models.items():
            print(f"\n  {model_name}:")
            print(f"    Approach: {details['approach']}")
            print(f"    Pros: {', '.join(details['pros'])}")
            print(f"    Cons: {', '.join(details['cons'])}")
    
    # Timeline visualization
    timeline_data = {
        2013: "Word2Vec",
        2014: "GloVe", 
        2016: "FastText",
        2018: "ELMo, BERT, GPT-1",
        2019: "GPT-2, RoBERTa, T5",
        2020: "GPT-3, ELECTRA",
        2021: "T5, Switch Transformer",
        2022: "PaLM, ChatGPT",
        2023: "GPT-4, LLaMA"
    }
    
    years = list(timeline_data.keys())
    models = list(timeline_data.values())
    
    plt.figure(figsize=(14, 8))
    plt.plot(years, range(len(years)), 'o-', linewidth=3, markersize=10)
    
    for i, (year, model) in enumerate(timeline_data.items()):
        plt.annotate(f"{year}\n{model}", (year, i), 
                    xytext=(10, 0), textcoords='offset points',
                    ha='left', va='center', fontsize=10,
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='lightblue'))
    
    plt.xlabel('Year')
    plt.ylabel('Development Timeline')
    plt.title('Evolution of Word Embeddings and Language Models')
    plt.grid(True, alpha=0.3)
    plt.yticks([])
    plt.tight_layout()
    plt.show()
    
    print("\n🎯 Choosing the Right Embedding:")
    print("• Small datasets / limited compute: Word2Vec, GloVe")
    print("• Need context awareness: BERT, RoBERTa")
    print("• Text generation: GPT family")
    print("• Multilingual tasks: Multilingual BERT, XLM-R")
    print("• Real-time applications: DistilBERT, ALBERT")

modern_embeddings_overview()
```

## 📚 Summary

We've covered comprehensive word embeddings and language models:

### Key Concepts Mastered

1. **Static Embeddings**: Word2Vec, GloVe implementations from scratch
2. **Language Models**: N-gram and neural approaches
3. **Evaluation Methods**: Intrinsic and extrinsic evaluation
4. **Contextual Understanding**: Why context matters in language
5. **Document Embeddings**: Aggregating word embeddings for documents

### Technical Skills Developed

- Implementing Word2Vec skip-gram with negative sampling
- Building GloVe from co-occurrence matrices
- Creating simple neural language models
- Evaluating embeddings on various tasks
- Understanding the evolution to modern contextual models

### Foundation for Advanced NLP

This knowledge prepares you for:
- Understanding transformer architectures
- Working with pre-trained models (BERT, GPT)
- Fine-tuning language models for specific tasks
- Building modern NLP applications

---

**Ready to embed meaning into vectors? Let's represent language! 🧠**