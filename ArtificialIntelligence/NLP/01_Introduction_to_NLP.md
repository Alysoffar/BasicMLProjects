# 🗣️ Introduction to Natural Language Processing

## 📋 Overview

Natural Language Processing (NLP) is a field of AI that enables computers to understand, interpret, and generate human language. It combines computational linguistics with machine learning to bridge the gap between human communication and computer understanding.

## 🎯 Learning Objectives

- **Understand** the fundamentals of NLP and its challenges
- **Master** text preprocessing and tokenization techniques
- **Explore** language models and statistical approaches
- **Learn** feature extraction methods (TF-IDF, word embeddings)
- **Apply** NLP to real-world problems and applications

## 🌍 What is Natural Language Processing?

### Core Challenges in NLP

1. **Ambiguity**: Words and sentences can have multiple meanings
2. **Context Dependency**: Meaning changes based on context
3. **Variability**: Different ways to express the same idea
4. **Cultural Nuances**: Language varies across cultures and regions
5. **Evolution**: Language constantly changes over time

### NLP Pipeline

```
Raw Text → Preprocessing → Feature Extraction → Model → Output
```

### Example: Sentiment Analysis Pipeline

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter, defaultdict
import re
import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, confusion_matrix
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.stem import PorterStemmer, WordNetLemmatizer
import warnings
warnings.filterwarnings('ignore')

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('corpora/stopwords')
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('punkt')
    nltk.download('stopwords')
    nltk.download('wordnet')
    nltk.download('omw-1.4')

class NLPPipeline:
    """Complete NLP pipeline for text processing"""
    
    def __init__(self):
        self.stemmer = PorterStemmer()
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        
    def clean_text(self, text):
        """Basic text cleaning"""
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove punctuation
        text = text.translate(str.maketrans('', '', string.punctuation))
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def tokenize(self, text):
        """Tokenize text into words"""
        return word_tokenize(text)
    
    def remove_stopwords(self, tokens):
        """Remove common stopwords"""
        return [token for token in tokens if token not in self.stop_words]
    
    def stem_tokens(self, tokens):
        """Apply stemming to tokens"""
        return [self.stemmer.stem(token) for token in tokens]
    
    def lemmatize_tokens(self, tokens):
        """Apply lemmatization to tokens"""
        return [self.lemmatizer.lemmatize(token) for token in tokens]
    
    def process_text(self, text, use_stemming=True, use_lemmatization=False):
        """Complete text processing pipeline"""
        # Clean text
        cleaned = self.clean_text(text)
        
        # Tokenize
        tokens = self.tokenize(cleaned)
        
        # Remove stopwords
        tokens = self.remove_stopwords(tokens)
        
        # Apply stemming or lemmatization
        if use_stemming:
            tokens = self.stem_tokens(tokens)
        elif use_lemmatization:
            tokens = self.lemmatize_tokens(tokens)
        
        return tokens
    
    def demonstrate_pipeline(self):
        """Demonstrate the NLP pipeline with examples"""
        
        sample_texts = [
            "The cats are playing in the garden. They're having so much fun!",
            "I absolutely LOVE this movie!!! It's the BEST thing I've ever seen 😍",
            "This product is terrible. I hate it and want my money back.",
            "The meeting will be held at 3:00 PM tomorrow. Please bring your reports.",
            "Check out this link: https://example.com for more information!"
        ]
        
        print("🔄 NLP Pipeline Demonstration")
        print("=" * 50)
        
        for i, text in enumerate(sample_texts, 1):
            print(f"\n📝 Example {i}:")
            print(f"Original: {text}")
            
            # Clean text
            cleaned = self.clean_text(text)
            print(f"Cleaned: {cleaned}")
            
            # Tokenize
            tokens = self.tokenize(cleaned)
            print(f"Tokens: {tokens}")
            
            # Remove stopwords
            no_stopwords = self.remove_stopwords(tokens)
            print(f"No Stopwords: {no_stopwords}")
            
            # Stemming vs Lemmatization
            stemmed = self.stem_tokens(no_stopwords)
            lemmatized = self.lemmatize_tokens(no_stopwords)
            
            print(f"Stemmed: {stemmed}")
            print(f"Lemmatized: {lemmatized}")
            print("-" * 40)

# Demonstrate the pipeline
nlp_pipeline = NLPPipeline()
nlp_pipeline.demonstrate_pipeline()
```

## 📊 Text Statistics and Analysis

```python
def analyze_text_statistics(texts):
    """Comprehensive text analysis"""
    
    # Combine all texts for corpus analysis
    corpus = ' '.join(texts)
    
    # Basic statistics
    total_chars = len(corpus)
    total_words = len(corpus.split())
    total_sentences = len(sent_tokenize(corpus))
    
    # Word frequency analysis
    words = word_tokenize(corpus.lower())
    word_freq = Counter(words)
    
    # Character frequency
    char_freq = Counter(corpus.lower())
    
    # Sentence length analysis
    sentences = sent_tokenize(corpus)
    sentence_lengths = [len(sent.split()) for sent in sentences]
    
    # Vocabulary richness
    unique_words = len(set(words))
    vocabulary_richness = unique_words / total_words if total_words > 0 else 0
    
    print("📊 Text Statistics Analysis")
    print("=" * 40)
    print(f"Total Characters: {total_chars:,}")
    print(f"Total Words: {total_words:,}")
    print(f"Total Sentences: {total_sentences:,}")
    print(f"Unique Words: {unique_words:,}")
    print(f"Vocabulary Richness: {vocabulary_richness:.3f}")
    print(f"Average Words per Sentence: {np.mean(sentence_lengths):.1f}")
    print(f"Average Characters per Word: {total_chars/total_words:.1f}")
    
    # Visualizations
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # Most common words
    most_common_words = dict(word_freq.most_common(15))
    axes[0, 0].bar(range(len(most_common_words)), list(most_common_words.values()))
    axes[0, 0].set_xticks(range(len(most_common_words)))
    axes[0, 0].set_xticklabels(list(most_common_words.keys()), rotation=45)
    axes[0, 0].set_title('Most Common Words')
    axes[0, 0].set_ylabel('Frequency')
    
    # Word length distribution
    word_lengths = [len(word) for word in words if word.isalpha()]
    axes[0, 1].hist(word_lengths, bins=range(1, max(word_lengths)+2), alpha=0.7, color='green')
    axes[0, 1].set_title('Word Length Distribution')
    axes[0, 1].set_xlabel('Word Length')
    axes[0, 1].set_ylabel('Frequency')
    
    # Sentence length distribution
    axes[0, 2].hist(sentence_lengths, bins=20, alpha=0.7, color='orange')
    axes[0, 2].set_title('Sentence Length Distribution')
    axes[0, 2].set_xlabel('Words per Sentence')
    axes[0, 2].set_ylabel('Frequency')
    
    # Character frequency (top 20)
    char_freq_clean = {k: v for k, v in char_freq.items() if k.isalpha()}
    top_chars = dict(Counter(char_freq_clean).most_common(20))
    axes[1, 0].bar(range(len(top_chars)), list(top_chars.values()))
    axes[1, 0].set_xticks(range(len(top_chars)))
    axes[1, 0].set_xticklabels(list(top_chars.keys()))
    axes[1, 0].set_title('Character Frequency')
    axes[1, 0].set_ylabel('Frequency')
    
    # Zipf's Law demonstration
    word_ranks = range(1, min(1001, len(word_freq)))
    word_frequencies = [freq for word, freq in word_freq.most_common(1000)]
    
    axes[1, 1].loglog(word_ranks, word_frequencies, 'b-', alpha=0.7)
    axes[1, 1].set_title("Zipf's Law: Word Frequency vs Rank")
    axes[1, 1].set_xlabel('Rank (log scale)')
    axes[1, 1].set_ylabel('Frequency (log scale)')
    axes[1, 1].grid(True, alpha=0.3)
    
    # Vocabulary growth curve
    vocab_sizes = []
    running_vocab = set()
    for word in words:
        running_vocab.add(word)
        vocab_sizes.append(len(running_vocab))
    
    # Sample every 100th point for visualization
    sample_indices = range(0, len(vocab_sizes), max(1, len(vocab_sizes)//1000))
    sampled_vocab_sizes = [vocab_sizes[i] for i in sample_indices]
    
    axes[1, 2].plot(sample_indices, sampled_vocab_sizes, 'purple', linewidth=2)
    axes[1, 2].set_title('Vocabulary Growth Curve')
    axes[1, 2].set_xlabel('Words Processed')
    axes[1, 2].set_ylabel('Unique Words Seen')
    axes[1, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    return {
        'total_chars': total_chars,
        'total_words': total_words,
        'total_sentences': total_sentences,
        'unique_words': unique_words,
        'vocabulary_richness': vocabulary_richness,
        'word_freq': word_freq,
        'sentence_lengths': sentence_lengths
    }

# Example usage with sample texts
sample_corpus = [
    "Natural language processing is a fascinating field that combines linguistics and computer science.",
    "Machine learning algorithms can be trained to understand and generate human language.",
    "Text analysis involves extracting meaningful insights from unstructured textual data.",
    "Sentiment analysis helps determine the emotional tone of written communication.",
    "Language models like GPT have revolutionized the way we approach NLP tasks."
]

stats = analyze_text_statistics(sample_corpus)
```

## 🔤 Tokenization Techniques

### Word-Level Tokenization

```python
class TokenizationMethods:
    """Different tokenization approaches"""
    
    def __init__(self):
        self.nlp_pipeline = NLPPipeline()
    
    def whitespace_tokenization(self, text):
        """Simple whitespace-based tokenization"""
        return text.split()
    
    def regex_tokenization(self, text):
        """Regex-based tokenization"""
        # Keep words, numbers, and some punctuation
        pattern = r'\b\w+\b|\$?\d+(?:\.\d+)?%?'
        return re.findall(pattern, text)
    
    def nltk_tokenization(self, text):
        """NLTK word tokenization"""
        return word_tokenize(text)
    
    def sentence_tokenization(self, text):
        """Split text into sentences"""
        return sent_tokenize(text)
    
    def subword_tokenization_simple(self, text, vocab_size=1000):
        """Simple subword tokenization (BPE-like)"""
        # This is a simplified version for demonstration
        words = text.lower().split()
        
        # Start with character level
        vocab = set()
        for word in words:
            for char in word:
                vocab.add(char)
        
        # Build subword vocabulary (simplified)
        subwords = set(vocab)
        
        # Add common bigrams
        for word in words:
            for i in range(len(word)-1):
                bigram = word[i:i+2]
                if len(subwords) < vocab_size:
                    subwords.add(bigram)
        
        return list(subwords)
    
    def compare_tokenization_methods(self):
        """Compare different tokenization methods"""
        
        sample_text = """
        Hello world! This is a test sentence with numbers like 123 and $45.67.
        Don't you think tokenization is interesting? 
        Let's see how different methods handle contractions, punctuation, and special characters like @mentions and #hashtags.
        """
        
        print("🔤 Tokenization Methods Comparison")
        print("=" * 50)
        print(f"Original text: {sample_text.strip()}")
        print()
        
        # Compare methods
        methods = {
            "Whitespace": self.whitespace_tokenization,
            "Regex": self.regex_tokenization, 
            "NLTK": self.nltk_tokenization
        }
        
        for method_name, method_func in methods.items():
            tokens = method_func(sample_text)
            print(f"{method_name} Tokenization:")
            print(f"  Tokens ({len(tokens)}): {tokens}")
            print()
        
        # Sentence tokenization
        sentences = self.sentence_tokenization(sample_text)
        print(f"Sentence Tokenization:")
        for i, sent in enumerate(sentences, 1):
            print(f"  Sentence {i}: {sent.strip()}")
        print()
        
        # Subword tokenization
        subwords = self.subword_tokenization_simple(sample_text)
        print(f"Subword Vocabulary (first 20): {subwords[:20]}")

tokenizer = TokenizationMethods()
tokenizer.compare_tokenization_methods()
```

## 🎯 Feature Extraction Methods

### 1. Bag of Words (BoW)

```python
class BagOfWords:
    """Bag of Words implementation"""
    
    def __init__(self):
        self.vocabulary = {}
        self.vocab_size = 0
        
    def fit(self, documents):
        """Build vocabulary from documents"""
        vocab_set = set()
        
        for doc in documents:
            words = doc.lower().split()
            vocab_set.update(words)
        
        # Create word to index mapping
        self.vocabulary = {word: idx for idx, word in enumerate(sorted(vocab_set))}
        self.vocab_size = len(self.vocabulary)
        
        return self
    
    def transform(self, documents):
        """Transform documents to BoW vectors"""
        vectors = np.zeros((len(documents), self.vocab_size))
        
        for doc_idx, doc in enumerate(documents):
            word_counts = Counter(doc.lower().split())
            
            for word, count in word_counts.items():
                if word in self.vocabulary:
                    word_idx = self.vocabulary[word]
                    vectors[doc_idx, word_idx] = count
        
        return vectors
    
    def fit_transform(self, documents):
        """Fit and transform in one step"""
        return self.fit(documents).transform(documents)

def demonstrate_bow():
    """Demonstrate Bag of Words"""
    
    documents = [
        "I love machine learning",
        "Machine learning is fascinating", 
        "I hate spam emails",
        "Learning new things is great",
        "Spam detection is important"
    ]
    
    # Create BoW
    bow = BagOfWords()
    bow_vectors = bow.fit_transform(documents)
    
    print("📊 Bag of Words Demonstration")
    print("=" * 40)
    print(f"Vocabulary: {list(bow.vocabulary.keys())}")
    print(f"Vocabulary size: {bow.vocab_size}")
    print()
    
    # Display vectors
    vocab_words = list(bow.vocabulary.keys())
    for i, (doc, vector) in enumerate(zip(documents, bow_vectors)):
        print(f"Document {i+1}: '{doc}'")
        non_zero_indices = np.where(vector > 0)[0]
        word_counts = [(vocab_words[idx], int(vector[idx])) for idx in non_zero_indices]
        print(f"  Vector: {word_counts}")
        print()
    
    # Visualize BoW matrix
    plt.figure(figsize=(12, 8))
    plt.imshow(bow_vectors, cmap='Blues', aspect='auto')
    plt.colorbar(label='Word Count')
    plt.xlabel('Vocabulary Words')
    plt.ylabel('Documents')
    plt.title('Bag of Words Matrix')
    
    # Add word labels
    plt.xticks(range(len(vocab_words)), vocab_words, rotation=45, ha='right')
    plt.yticks(range(len(documents)), [f'Doc {i+1}' for i in range(len(documents))])
    
    # Add text annotations
    for i in range(len(documents)):
        for j in range(len(vocab_words)):
            if bow_vectors[i, j] > 0:
                plt.text(j, i, str(int(bow_vectors[i, j])), 
                        ha='center', va='center', color='red', fontweight='bold')
    
    plt.tight_layout()
    plt.show()

demonstrate_bow()
```

### 2. TF-IDF (Term Frequency-Inverse Document Frequency)

```python
class TFIDFVectorizer:
    """Custom TF-IDF implementation"""
    
    def __init__(self, max_features=None, min_df=1, max_df=1.0):
        self.max_features = max_features
        self.min_df = min_df
        self.max_df = max_df
        self.vocabulary = {}
        self.idf_values = {}
        
    def fit(self, documents):
        """Fit TF-IDF on documents"""
        # Count document frequencies
        doc_freq = defaultdict(int)
        total_docs = len(documents)
        
        for doc in documents:
            words = set(doc.lower().split())
            for word in words:
                doc_freq[word] += 1
        
        # Filter vocabulary based on min_df and max_df
        filtered_vocab = {}
        for word, freq in doc_freq.items():
            df_ratio = freq / total_docs
            if (freq >= self.min_df and df_ratio <= self.max_df):
                filtered_vocab[word] = freq
        
        # Limit vocabulary size if specified
        if self.max_features:
            # Sort by document frequency and take top max_features
            sorted_vocab = sorted(filtered_vocab.items(), key=lambda x: x[1], reverse=True)
            filtered_vocab = dict(sorted_vocab[:self.max_features])
        
        # Create vocabulary mapping
        self.vocabulary = {word: idx for idx, word in enumerate(sorted(filtered_vocab.keys()))}
        
        # Calculate IDF values
        for word in self.vocabulary:
            self.idf_values[word] = np.log(total_docs / doc_freq[word])
        
        return self
    
    def transform(self, documents):
        """Transform documents to TF-IDF vectors"""
        n_docs = len(documents)
        n_features = len(self.vocabulary)
        tfidf_matrix = np.zeros((n_docs, n_features))
        
        for doc_idx, doc in enumerate(documents):
            words = doc.lower().split()
            word_counts = Counter(words)
            total_words = len(words)
            
            for word, count in word_counts.items():
                if word in self.vocabulary:
                    word_idx = self.vocabulary[word]
                    
                    # TF: term frequency
                    tf = count / total_words
                    
                    # IDF: inverse document frequency
                    idf = self.idf_values[word]
                    
                    # TF-IDF
                    tfidf_matrix[doc_idx, word_idx] = tf * idf
        
        return tfidf_matrix
    
    def fit_transform(self, documents):
        """Fit and transform in one step"""
        return self.fit(documents).transform(documents)

def demonstrate_tfidf():
    """Demonstrate TF-IDF"""
    
    documents = [
        "the cat sat on the mat",
        "the dog ran in the park", 
        "cats and dogs are pets",
        "I love my pet cat",
        "dogs like to run and play"
    ]
    
    # Custom TF-IDF
    custom_tfidf = TFIDFVectorizer()
    custom_vectors = custom_tfidf.fit_transform(documents)
    
    # Sklearn TF-IDF for comparison
    sklearn_tfidf = TfidfVectorizer()
    sklearn_vectors = sklearn_tfidf.fit_transform(documents).toarray()
    
    print("📈 TF-IDF Demonstration")
    print("=" * 40)
    print(f"Vocabulary: {list(custom_tfidf.vocabulary.keys())}")
    print()
    
    # Show TF-IDF values for each document
    vocab_words = list(custom_tfidf.vocabulary.keys())
    
    for i, (doc, vector) in enumerate(zip(documents, custom_vectors)):
        print(f"Document {i+1}: '{doc}'")
        non_zero_indices = np.where(vector > 0.001)[0]  # Show values > 0.001
        word_scores = [(vocab_words[idx], vector[idx]) for idx in non_zero_indices]
        word_scores.sort(key=lambda x: x[1], reverse=True)
        print(f"  Top TF-IDF scores: {[(word, f'{score:.3f}') for word, score in word_scores[:5]]}")
        print()
    
    # Visualize TF-IDF matrix
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Custom implementation
    im1 = axes[0].imshow(custom_vectors, cmap='YlOrRd', aspect='auto')
    axes[0].set_title('Custom TF-IDF Implementation')
    axes[0].set_xlabel('Vocabulary Words')
    axes[0].set_ylabel('Documents')
    axes[0].set_xticks(range(len(vocab_words)))
    axes[0].set_xticklabels(vocab_words, rotation=45, ha='right')
    axes[0].set_yticks(range(len(documents)))
    axes[0].set_yticklabels([f'Doc {i+1}' for i in range(len(documents))])
    plt.colorbar(im1, ax=axes[0], label='TF-IDF Score')
    
    # Sklearn implementation
    sklearn_words = sklearn_tfidf.get_feature_names_out()
    im2 = axes[1].imshow(sklearn_vectors, cmap='YlOrRd', aspect='auto')
    axes[1].set_title('Scikit-learn TF-IDF')
    axes[1].set_xlabel('Vocabulary Words')
    axes[1].set_ylabel('Documents')
    axes[1].set_xticks(range(len(sklearn_words)))
    axes[1].set_xticklabels(sklearn_words, rotation=45, ha='right')
    axes[1].set_yticks(range(len(documents)))
    axes[1].set_yticklabels([f'Doc {i+1}' for i in range(len(documents))])
    plt.colorbar(im2, ax=axes[1], label='TF-IDF Score')
    
    plt.tight_layout()
    plt.show()

demonstrate_tfidf()
```

## 🧠 Language Models

### N-gram Language Models

```python
class NGramLanguageModel:
    """N-gram language model implementation"""
    
    def __init__(self, n=2):
        self.n = n
        self.ngrams = defaultdict(int)
        self.context_counts = defaultdict(int)
        self.vocabulary = set()
        
    def tokenize(self, text):
        """Tokenize text and add start/end tokens"""
        tokens = ['<START>'] * (self.n - 1) + text.lower().split() + ['<END>']
        return tokens
    
    def fit(self, texts):
        """Train the n-gram model"""
        for text in texts:
            tokens = self.tokenize(text)
            self.vocabulary.update(tokens)
            
            # Count n-grams
            for i in range(len(tokens) - self.n + 1):
                ngram = tuple(tokens[i:i + self.n])
                context = ngram[:-1]
                
                self.ngrams[ngram] += 1
                self.context_counts[context] += 1
        
        return self
    
    def probability(self, word, context):
        """Calculate P(word|context)"""
        if len(context) != self.n - 1:
            raise ValueError(f"Context must have length {self.n - 1}")
        
        ngram = context + (word,)
        
        if self.context_counts[context] == 0:
            return 1.0 / len(self.vocabulary)  # Uniform distribution
        
        return self.ngrams[ngram] / self.context_counts[context]
    
    def generate_text(self, max_length=20, seed_text=""):
        """Generate text using the language model"""
        if seed_text:
            tokens = self.tokenize(seed_text)
            generated = tokens[-(self.n-1):]  # Take last n-1 tokens as context
        else:
            generated = ['<START>'] * (self.n - 1)
        
        for _ in range(max_length):
            context = tuple(generated[-(self.n-1):])
            
            # Get all possible next words
            candidates = []
            probs = []
            
            for vocab_word in self.vocabulary:
                if vocab_word not in ['<START>', '<END>']:
                    prob = self.probability(vocab_word, context)
                    if prob > 0:
                        candidates.append(vocab_word)
                        probs.append(prob)
            
            if not candidates:
                break
            
            # Normalize probabilities
            probs = np.array(probs)
            probs = probs / probs.sum()
            
            # Sample next word
            next_word = np.random.choice(candidates, p=probs)
            
            if next_word == '<END>':
                break
            
            generated.append(next_word)
        
        # Remove start tokens
        result = [word for word in generated if word != '<START>']
        return ' '.join(result)
    
    def perplexity(self, test_texts):
        """Calculate perplexity on test texts"""
        total_log_prob = 0
        total_words = 0
        
        for text in test_texts:
            tokens = self.tokenize(text)
            
            for i in range(self.n - 1, len(tokens)):
                context = tuple(tokens[i - self.n + 1:i])
                word = tokens[i]
                
                prob = self.probability(word, context)
                if prob > 0:
                    total_log_prob += np.log(prob)
                else:
                    total_log_prob += np.log(1e-10)  # Small value for zero probability
                
                total_words += 1
        
        avg_log_prob = total_log_prob / total_words
        perplexity = np.exp(-avg_log_prob)
        
        return perplexity

def demonstrate_ngram_models():
    """Demonstrate n-gram language models"""
    
    # Sample training texts
    training_texts = [
        "the cat sat on the mat",
        "the dog ran in the park",
        "cats like to sit in the sun",
        "dogs love to run and play",
        "the sun is shining bright",
        "cats and dogs are pets",
        "pets need love and care"
    ]
    
    # Train models with different n values
    models = {}
    for n in [2, 3, 4]:
        model = NGramLanguageModel(n=n)
        model.fit(training_texts)
        models[n] = model
    
    print("🔤 N-gram Language Models")
    print("=" * 40)
    
    # Generate text with different models
    for n, model in models.items():
        print(f"\n{n}-gram Model:")
        print(f"Vocabulary size: {len(model.vocabulary)}")
        
        # Generate some text
        for i in range(3):
            generated = model.generate_text(max_length=10)
            print(f"  Generated {i+1}: {generated}")
        
        # Calculate perplexity
        test_texts = ["the cat likes the sun", "dogs run in parks"]
        perplexity = model.perplexity(test_texts)
        print(f"  Perplexity on test: {perplexity:.2f}")
    
    # Analyze n-gram statistics
    print("\n📊 N-gram Statistics:")
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    for idx, (n, model) in enumerate(models.items()):
        # Most common n-grams
        top_ngrams = Counter(model.ngrams).most_common(10)
        
        ngram_strs = [' '.join(ngram) for ngram, _ in top_ngrams]
        counts = [count for _, count in top_ngrams]
        
        axes[idx].bar(range(len(ngram_strs)), counts)
        axes[idx].set_title(f'Top {n}-grams')
        axes[idx].set_xlabel('N-grams')
        axes[idx].set_ylabel('Count')
        axes[idx].set_xticks(range(len(ngram_strs)))
        axes[idx].set_xticklabels(ngram_strs, rotation=45, ha='right')
    
    plt.tight_layout()
    plt.show()

demonstrate_ngram_models()
```

## 🎯 Practical NLP Applications

### 1. Sentiment Analysis

```python
class SentimentAnalyzer:
    """Simple sentiment analysis using TF-IDF and Naive Bayes"""
    
    def __init__(self):
        self.vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')
        self.classifier = MultinomialNB()
        self.nlp_pipeline = NLPPipeline()
        
    def preprocess_texts(self, texts):
        """Preprocess texts for sentiment analysis"""
        processed = []
        for text in texts:
            tokens = self.nlp_pipeline.process_text(text)
            processed.append(' '.join(tokens))
        return processed
    
    def train(self, texts, labels):
        """Train the sentiment classifier"""
        # Preprocess texts
        processed_texts = self.preprocess_texts(texts)
        
        # Vectorize
        X = self.vectorizer.fit_transform(processed_texts)
        
        # Train classifier
        self.classifier.fit(X, labels)
        
        return self
    
    def predict(self, texts):
        """Predict sentiment for new texts"""
        processed_texts = self.preprocess_texts(texts)
        X = self.vectorizer.transform(processed_texts)
        predictions = self.classifier.predict(X)
        probabilities = self.classifier.predict_proba(X)
        
        return predictions, probabilities
    
    def get_feature_importance(self, top_n=20):
        """Get most important features for each class"""
        feature_names = self.vectorizer.get_feature_names_out()
        
        # Get feature log probabilities for each class
        feature_log_probs = self.classifier.feature_log_prob_
        
        results = {}
        for i, class_name in enumerate(self.classifier.classes_):
            # Get top features for this class
            top_indices = np.argsort(feature_log_probs[i])[-top_n:][::-1]
            top_features = [(feature_names[idx], feature_log_probs[i][idx]) 
                           for idx in top_indices]
            results[class_name] = top_features
        
        return results

def demonstrate_sentiment_analysis():
    """Demonstrate sentiment analysis"""
    
    # Sample data (in practice, you'd use a larger dataset)
    positive_texts = [
        "I love this product! It's amazing!",
        "This movie is fantastic, highly recommended!",
        "Great service, very satisfied!",
        "Excellent quality, worth every penny!",
        "Outstanding performance, exceeded expectations!",
        "Wonderful experience, will definitely return!",
        "Perfect solution to my problem!",
        "Brilliant idea, very innovative!",
        "Superb customer support!",
        "Incredible value for money!"
    ]
    
    negative_texts = [
        "This product is terrible, waste of money!",
        "Horrible movie, completely boring!",
        "Poor service, very disappointed!",
        "Low quality, not worth it!",
        "Awful performance, below expectations!",
        "Bad experience, won't recommend!",
        "Useless product, doesn't work!",
        "Terrible idea, very poorly executed!",
        "Worst customer service ever!",
        "Overpriced and low quality!"
    ]
    
    # Prepare training data
    texts = positive_texts + negative_texts
    labels = ['positive'] * len(positive_texts) + ['negative'] * len(negative_texts)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.3, random_state=42, stratify=labels
    )
    
    # Train model
    sentiment_analyzer = SentimentAnalyzer()
    sentiment_analyzer.train(X_train, y_train)
    
    # Test model
    predictions, probabilities = sentiment_analyzer.predict(X_test)
    
    print("🎭 Sentiment Analysis Results")
    print("=" * 40)
    
    # Show test results
    for text, true_label, pred_label, probs in zip(X_test, y_test, predictions, probabilities):
        confidence = max(probs)
        print(f"Text: '{text[:50]}...'")
        print(f"True: {true_label}, Predicted: {pred_label}, Confidence: {confidence:.3f}")
        print()
    
    # Classification report
    print("Classification Report:")
    print(classification_report(y_test, predictions))
    
    # Confusion matrix
    cm = confusion_matrix(y_test, predictions)
    
    plt.figure(figsize=(12, 5))
    
    # Confusion matrix plot
    plt.subplot(1, 2, 1)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Negative', 'Positive'],
                yticklabels=['Negative', 'Positive'])
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    
    # Feature importance
    feature_importance = sentiment_analyzer.get_feature_importance(top_n=10)
    
    plt.subplot(1, 2, 2)
    pos_features = [feat for feat, _ in feature_importance['positive']]
    pos_scores = [score for _, score in feature_importance['positive']]
    
    y_pos = np.arange(len(pos_features))
    plt.barh(y_pos, pos_scores, color='green', alpha=0.7)
    plt.yticks(y_pos, pos_features)
    plt.xlabel('Log Probability')
    plt.title('Top Positive Features')
    plt.gca().invert_yaxis()
    
    plt.tight_layout()
    plt.show()
    
    # Test on new examples
    test_examples = [
        "This is an awesome product!",
        "I hate this terrible service.",
        "The movie was okay, nothing special.",
        "Absolutely fantastic experience!"
    ]
    
    print("\n🧪 Testing on New Examples:")
    new_predictions, new_probabilities = sentiment_analyzer.predict(test_examples)
    
    for text, pred, probs in zip(test_examples, new_predictions, new_probabilities):
        confidence = max(probs)
        print(f"'{text}' → {pred} (confidence: {confidence:.3f})")

demonstrate_sentiment_analysis()
```

## 🌟 Advanced NLP Concepts

### Word Embeddings (Simple Implementation)

```python
class SimpleWordEmbeddings:
    """Simple word embeddings using co-occurrence matrix"""
    
    def __init__(self, window_size=2, embedding_dim=50):
        self.window_size = window_size
        self.embedding_dim = embedding_dim
        self.word_to_id = {}
        self.id_to_word = {}
        self.embeddings = None
        
    def build_vocabulary(self, texts):
        """Build vocabulary from texts"""
        vocab = set()
        for text in texts:
            words = text.lower().split()
            vocab.update(words)
        
        self.word_to_id = {word: i for i, word in enumerate(sorted(vocab))}
        self.id_to_word = {i: word for word, i in self.word_to_id.items()}
        
        return self
    
    def build_cooccurrence_matrix(self, texts):
        """Build word co-occurrence matrix"""
        vocab_size = len(self.word_to_id)
        cooccurrence = np.zeros((vocab_size, vocab_size))
        
        for text in texts:
            words = text.lower().split()
            
            for i, word in enumerate(words):
                if word in self.word_to_id:
                    word_id = self.word_to_id[word]
                    
                    # Look at words in the window
                    start = max(0, i - self.window_size)
                    end = min(len(words), i + self.window_size + 1)
                    
                    for j in range(start, end):
                        if j != i and words[j] in self.word_to_id:
                            context_id = self.word_to_id[words[j]]
                            cooccurrence[word_id, context_id] += 1
        
        return cooccurrence
    
    def fit(self, texts):
        """Fit embeddings using SVD on co-occurrence matrix"""
        self.build_vocabulary(texts)
        cooccurrence = self.build_cooccurrence_matrix(texts)
        
        # Apply SVD for dimensionality reduction
        U, s, Vt = np.linalg.svd(cooccurrence)
        
        # Take first embedding_dim dimensions
        self.embeddings = U[:, :self.embedding_dim] * np.sqrt(s[:self.embedding_dim])
        
        return self
    
    def get_embedding(self, word):
        """Get embedding for a word"""
        if word in self.word_to_id:
            word_id = self.word_to_id[word]
            return self.embeddings[word_id]
        else:
            return np.zeros(self.embedding_dim)
    
    def similarity(self, word1, word2):
        """Calculate cosine similarity between two words"""
        emb1 = self.get_embedding(word1)
        emb2 = self.get_embedding(word2)
        
        norm1 = np.linalg.norm(emb1)
        norm2 = np.linalg.norm(emb2)
        
        if norm1 == 0 or norm2 == 0:
            return 0
        
        return np.dot(emb1, emb2) / (norm1 * norm2)
    
    def most_similar(self, word, top_n=5):
        """Find most similar words"""
        if word not in self.word_to_id:
            return []
        
        word_emb = self.get_embedding(word)
        similarities = []
        
        for other_word in self.word_to_id:
            if other_word != word:
                sim = self.similarity(word, other_word)
                similarities.append((other_word, sim))
        
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_n]

def demonstrate_word_embeddings():
    """Demonstrate simple word embeddings"""
    
    # Sample texts for training embeddings
    texts = [
        "the cat sat on the mat",
        "the dog ran in the park",
        "cats like to sit in the sun",
        "dogs love to run and play",
        "the sun is shining bright",
        "cats and dogs are pets",
        "pets need love and care",
        "the park has many trees",
        "trees provide shade from the sun",
        "animals love to play outside"
    ]
    
    # Train embeddings
    embeddings = SimpleWordEmbeddings(window_size=2, embedding_dim=10)
    embeddings.fit(texts)
    
    print("🔤 Word Embeddings Demonstration")
    print("=" * 40)
    print(f"Vocabulary size: {len(embeddings.word_to_id)}")
    print(f"Embedding dimension: {embeddings.embedding_dim}")
    print()
    
    # Test word similarities
    test_words = ['cat', 'dog', 'sun', 'park']
    
    for word in test_words:
        if word in embeddings.word_to_id:
            print(f"Most similar to '{word}':")
            similar_words = embeddings.most_similar(word, top_n=3)
            for similar_word, similarity in similar_words:
                print(f"  {similar_word}: {similarity:.3f}")
            print()
    
    # Visualize embeddings using t-SNE
    try:
        from sklearn.manifold import TSNE
        
        # Get embeddings for visualization
        words = list(embeddings.word_to_id.keys())[:20]  # First 20 words
        word_embeddings = np.array([embeddings.get_embedding(word) for word in words])
        
        # Apply t-SNE
        tsne = TSNE(n_components=2, random_state=42, perplexity=5)
        embeddings_2d = tsne.fit_transform(word_embeddings)
        
        # Plot
        plt.figure(figsize=(12, 8))
        plt.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], alpha=0.7)
        
        for i, word in enumerate(words):
            plt.annotate(word, (embeddings_2d[i, 0], embeddings_2d[i, 1]), 
                        xytext=(5, 5), textcoords='offset points', fontsize=10)
        
        plt.title('Word Embeddings Visualization (t-SNE)')
        plt.xlabel('t-SNE Dimension 1')
        plt.ylabel('t-SNE Dimension 2')
        plt.grid(True, alpha=0.3)
        plt.show()
        
    except ImportError:
        print("t-SNE visualization requires scikit-learn")

demonstrate_word_embeddings()
```

## 🚀 Next Steps in NLP

### Modern NLP Landscape

```python
def nlp_roadmap():
    """Outline the modern NLP learning path"""
    
    print("🗺️ NLP Learning Roadmap")
    print("=" * 40)
    
    roadmap = {
        "Foundation (Covered)": [
            "Text preprocessing and tokenization",
            "Feature extraction (BoW, TF-IDF)",
            "N-gram language models",
            "Basic sentiment analysis",
            "Simple word embeddings"
        ],
        
        "Intermediate": [
            "Advanced word embeddings (Word2Vec, GloVe)",
            "Sequence models (RNNs, LSTMs)",
            "Attention mechanisms",
            "Named Entity Recognition (NER)",
            "Part-of-speech tagging"
        ],
        
        "Advanced": [
            "Transformer architecture",
            "BERT and variants",
            "GPT models",
            "Fine-tuning pre-trained models",
            "Multi-modal NLP"
        ],
        
        "Applications": [
            "Machine translation",
            "Question answering",
            "Text summarization",
            "Dialogue systems",
            "Information extraction"
        ]
    }
    
    for category, topics in roadmap.items():
        print(f"\n📚 {category}:")
        for topic in topics:
            print(f"  • {topic}")
    
    print("\n🛠️ Recommended Tools and Libraries:")
    tools = {
        "Basic NLP": ["NLTK", "spaCy", "TextBlob"],
        "Machine Learning": ["scikit-learn", "Gensim"],
        "Deep Learning": ["PyTorch", "TensorFlow", "Hugging Face Transformers"],
        "Data Processing": ["pandas", "NumPy", "matplotlib"]
    }
    
    for category, tool_list in tools.items():
        print(f"\n{category}: {', '.join(tool_list)}")

nlp_roadmap()
```

## 📚 Summary

We've covered the fundamental concepts of Natural Language Processing:

### Key Concepts Learned

1. **Text Preprocessing**: Cleaning, tokenization, stemming, lemmatization
2. **Feature Extraction**: Bag of Words, TF-IDF, word embeddings
3. **Language Models**: N-gram models for text generation
4. **Applications**: Sentiment analysis and practical implementations
5. **Foundation for Advanced Topics**: Understanding the building blocks

### Practical Skills Developed

- Text cleaning and preprocessing pipelines
- Feature extraction from text data
- Building and evaluating classification models
- Understanding language model fundamentals
- Implementing basic NLP algorithms from scratch

### Ready for Next Steps

This foundation prepares you for:
- Deep learning approaches to NLP
- Pre-trained language models
- Advanced applications like machine translation
- Modern transformer architectures

---

**Ready to process natural language? Let's understand text! 🗣️**