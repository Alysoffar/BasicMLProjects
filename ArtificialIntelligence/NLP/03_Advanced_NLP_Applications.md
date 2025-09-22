# 🔍 Advanced NLP Applications

## 📋 Overview

This section covers advanced NLP applications including Named Entity Recognition (NER), Part-of-Speech (POS) tagging, text classification, and information extraction. We'll implement these systems from scratch and explore real-world applications.

## 🎯 Learning Objectives

- **Master** Named Entity Recognition techniques and implementation
- **Build** Part-of-Speech taggers using HMMs and neural approaches
- **Develop** advanced text classification systems
- **Explore** information extraction and relation extraction
- **Apply** sequence labeling techniques to real problems

## 🏷️ Named Entity Recognition (NER)

### Understanding Named Entities

Named Entity Recognition identifies and classifies named entities in text into predefined categories such as:

- **PERSON**: Names of people
- **ORGANIZATION**: Companies, institutions
- **LOCATION**: Countries, cities, landmarks
- **MISCELLANEOUS**: Products, events, etc.

### Rule-Based NER System

```python
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict, Counter
import string
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import warnings
warnings.filterwarnings('ignore')

class RuleBasedNER:
    """Rule-based Named Entity Recognition system"""
    
    def __init__(self):
        # Define patterns for different entity types
        self.patterns = {
            'PERSON': [
                r'\b[A-Z][a-z]+\s+[A-Z][a-z]+\b',  # FirstName LastName
                r'\b(?:Mr|Ms|Mrs|Dr|Prof)\.?\s+[A-Z][a-z]+\b',  # Title + Name
            ],
            'ORGANIZATION': [
                r'\b[A-Z][a-z]+\s+(?:Inc|Corp|LLC|Ltd|Company|University|College)\b',
                r'\b(?:Apple|Google|Microsoft|Facebook|Amazon|Tesla)\b',
            ],
            'LOCATION': [
                r'\b[A-Z][a-z]+\s+(?:City|State|Country|Street|Avenue|Road)\b',
                r'\b(?:USA|UK|Canada|France|Germany|Japan|China|India)\b',
                r'\b(?:New York|Los Angeles|Chicago|Houston|Phoenix)\b',
            ],
            'MONEY': [
                r'\$\d+(?:,\d{3})*(?:\.\d{2})?',  # $1,000.00
                r'\b\d+\s+(?:dollars?|euros?|pounds?)\b',
            ],
            'DATE': [
                r'\b\d{1,2}/\d{1,2}/\d{4}\b',  # MM/DD/YYYY
                r'\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+\d{4}\b',
            ]
        }
        
        # Gazetteer lists (in practice, these would be much larger)
        self.gazetteers = {
            'PERSON': {
                'john', 'mary', 'james', 'sarah', 'michael', 'jessica',
                'david', 'emily', 'robert', 'ashley', 'william', 'amanda'
            },
            'LOCATION': {
                'paris', 'london', 'tokyo', 'berlin', 'sydney', 'toronto',
                'mumbai', 'shanghai', 'moscow', 'cairo', 'madrid', 'rome'
            },
            'ORGANIZATION': {
                'apple', 'google', 'microsoft', 'facebook', 'amazon',
                'tesla', 'netflix', 'spotify', 'twitter', 'instagram'
            }
        }
    
    def extract_entities(self, text):
        """Extract entities using rules and gazetteers"""
        entities = []
        
        # Pattern-based extraction
        for entity_type, patterns in self.patterns.items():
            for pattern in patterns:
                matches = re.finditer(pattern, text, re.IGNORECASE)
                for match in matches:
                    entities.append({
                        'text': match.group(),
                        'start': match.start(),
                        'end': match.end(),
                        'label': entity_type,
                        'method': 'pattern'
                    })
        
        # Gazetteer-based extraction
        words = re.findall(r'\b\w+\b', text.lower())
        word_positions = [(m.start(), m.end()) for m in re.finditer(r'\b\w+\b', text)]
        
        for i, word in enumerate(words):
            for entity_type, gazetteer in self.gazetteers.items():
                if word in gazetteer:
                    start, end = word_positions[i]
                    entities.append({
                        'text': text[start:end],
                        'start': start,
                        'end': end,
                        'label': entity_type,
                        'method': 'gazetteer'
                    })
        
        # Remove duplicates and overlaps
        entities = self._remove_overlaps(entities)
        
        return entities
    
    def _remove_overlaps(self, entities):
        """Remove overlapping entities, keeping the longer ones"""
        entities.sort(key=lambda x: (x['start'], -(x['end'] - x['start'])))
        
        filtered = []
        for entity in entities:
            overlap = False
            for existing in filtered:
                if (entity['start'] < existing['end'] and 
                    entity['end'] > existing['start']):
                    overlap = True
                    break
            
            if not overlap:
                filtered.append(entity)
        
        return filtered
    
    def annotate_text(self, text):
        """Annotate text with entity labels"""
        entities = self.extract_entities(text)
        
        # Sort by start position
        entities.sort(key=lambda x: x['start'])
        
        annotated = ""
        last_end = 0
        
        for entity in entities:
            # Add text before entity
            annotated += text[last_end:entity['start']]
            
            # Add annotated entity
            annotated += f"[{entity['text']}|{entity['label']}]"
            
            last_end = entity['end']
        
        # Add remaining text
        annotated += text[last_end:]
        
        return annotated, entities

def demonstrate_rule_based_ner():
    """Demonstrate rule-based NER"""
    
    ner = RuleBasedNER()
    
    # Test sentences
    test_sentences = [
        "John Smith works at Apple Inc in New York.",
        "Dr. Sarah Johnson visited Google headquarters in California on January 15, 2023.",
        "The meeting with Microsoft Corp is scheduled for $1,500 budget.",
        "James Brown from Tesla Inc will speak at the conference in London.",
        "Mary Davis earned $50,000 working at Amazon in Seattle."
    ]
    
    print("🏷️ Rule-Based Named Entity Recognition")
    print("=" * 50)
    
    for i, sentence in enumerate(test_sentences, 1):
        print(f"\nExample {i}:")
        print(f"Original: {sentence}")
        
        annotated, entities = ner.annotate_text(sentence)
        print(f"Annotated: {annotated}")
        
        if entities:
            print("Entities found:")
            for entity in entities:
                print(f"  {entity['text']} → {entity['label']} ({entity['method']})")
        print("-" * 40)

demonstrate_rule_based_ner()
```

### Machine Learning-Based NER

```python
class MLBasedNER:
    """Machine Learning-based NER using sequence labeling"""
    
    def __init__(self):
        self.vectorizer = DictVectorizer()
        self.classifier = LogisticRegression(max_iter=1000)
        self.label_encoder = {}
        self.reverse_label_encoder = {}
        
    def extract_features(self, tokens, i):
        """Extract features for token at position i"""
        features = {}
        word = tokens[i]
        
        # Word features
        features['word'] = word.lower()
        features['word_length'] = len(word)
        features['is_capitalized'] = word[0].isupper()
        features['is_all_caps'] = word.isupper()
        features['is_title_case'] = word.istitle()
        features['is_numeric'] = word.isdigit()
        features['is_alphanumeric'] = word.isalnum()
        features['has_hyphen'] = '-' in word
        features['has_punctuation'] = any(c in string.punctuation for c in word)
        
        # Character-level features
        features['prefix_1'] = word[0] if len(word) > 0 else ''
        features['prefix_2'] = word[:2] if len(word) > 1 else ''
        features['prefix_3'] = word[:3] if len(word) > 2 else ''
        features['suffix_1'] = word[-1] if len(word) > 0 else ''
        features['suffix_2'] = word[-2:] if len(word) > 1 else ''
        features['suffix_3'] = word[-3:] if len(word) > 2 else ''
        
        # Context features
        if i > 0:
            prev_word = tokens[i-1]
            features['prev_word'] = prev_word.lower()
            features['prev_is_capitalized'] = prev_word[0].isupper()
            features['prev_is_title_case'] = prev_word.istitle()
        else:
            features['prev_word'] = '<START>'
            features['prev_is_capitalized'] = False
            features['prev_is_title_case'] = False
        
        if i < len(tokens) - 1:
            next_word = tokens[i+1]
            features['next_word'] = next_word.lower()
            features['next_is_capitalized'] = next_word[0].isupper()
            features['next_is_title_case'] = next_word.istitle()
        else:
            features['next_word'] = '<END>'
            features['next_is_capitalized'] = False
            features['next_is_title_case'] = False
        
        # Position features
        features['position'] = i
        features['relative_position'] = i / len(tokens)
        
        return features
    
    def prepare_training_data(self, annotated_sentences):
        """Convert annotated sentences to feature vectors and labels"""
        X = []
        y = []
        
        for sentence_data in annotated_sentences:
            tokens = sentence_data['tokens']
            labels = sentence_data['labels']
            
            for i in range(len(tokens)):
                features = self.extract_features(tokens, i)
                X.append(features)
                y.append(labels[i])
        
        return X, y
    
    def encode_labels(self, labels):
        """Encode string labels to integers"""
        unique_labels = sorted(set(labels))
        self.label_encoder = {label: i for i, label in enumerate(unique_labels)}
        self.reverse_label_encoder = {i: label for label, i in self.label_encoder.items()}
        
        return [self.label_encoder[label] for label in labels]
    
    def train(self, annotated_sentences):
        """Train the NER model"""
        # Prepare training data
        X, y = self.prepare_training_data(annotated_sentences)
        
        # Encode labels
        y_encoded = self.encode_labels(y)
        
        # Vectorize features
        X_vectorized = self.vectorizer.fit_transform(X)
        
        # Train classifier
        self.classifier.fit(X_vectorized, y_encoded)
        
        print(f"Trained NER model with {len(set(y))} entity types")
        return self
    
    def predict(self, tokens):
        """Predict entity labels for tokens"""
        X = []
        for i in range(len(tokens)):
            features = self.extract_features(tokens, i)
            X.append(features)
        
        X_vectorized = self.vectorizer.transform(X)
        y_pred_encoded = self.classifier.predict(X_vectorized)
        
        # Decode labels
        y_pred = [self.reverse_label_encoder[label] for label in y_pred_encoded]
        
        return y_pred
    
    def extract_entities_from_tokens(self, tokens, labels):
        """Extract entities from tokens and their predicted labels"""
        entities = []
        current_entity = None
        
        for i, (token, label) in enumerate(zip(tokens, labels)):
            if label.startswith('B-'):  # Beginning of entity
                if current_entity:
                    entities.append(current_entity)
                
                current_entity = {
                    'text': token,
                    'label': label[2:],
                    'start': i,
                    'end': i + 1
                }
            
            elif label.startswith('I-') and current_entity:  # Inside entity
                current_entity['text'] += ' ' + token
                current_entity['end'] = i + 1
            
            else:  # Outside entity
                if current_entity:
                    entities.append(current_entity)
                    current_entity = None
        
        if current_entity:
            entities.append(current_entity)
        
        return entities

def demonstrate_ml_ner():
    """Demonstrate ML-based NER"""
    
    # Sample training data in BIO format
    training_data = [
        {
            'tokens': ['John', 'Smith', 'works', 'at', 'Apple', 'Inc'],
            'labels': ['B-PERSON', 'I-PERSON', 'O', 'O', 'B-ORG', 'I-ORG']
        },
        {
            'tokens': ['Mary', 'Johnson', 'visited', 'New', 'York'],
            'labels': ['B-PERSON', 'I-PERSON', 'O', 'B-LOC', 'I-LOC']
        },
        {
            'tokens': ['Dr.', 'Brown', 'from', 'Google', 'LLC'],
            'labels': ['O', 'B-PERSON', 'O', 'B-ORG', 'I-ORG']
        },
        {
            'tokens': ['Sarah', 'Davis', 'lives', 'in', 'California'],
            'labels': ['B-PERSON', 'I-PERSON', 'O', 'O', 'B-LOC']
        },
        {
            'tokens': ['Microsoft', 'Corporation', 'headquarters', 'in', 'Seattle'],
            'labels': ['B-ORG', 'I-ORG', 'O', 'O', 'B-LOC']
        }
    ]
    
    print("\n🤖 Machine Learning-Based NER")
    print("=" * 40)
    
    # Train model
    ner_model = MLBasedNER()
    ner_model.train(training_data)
    
    # Test on new sentences
    test_sentences = [
        "James Wilson works at Tesla Motors in Austin".split(),
        "Dr. Emily Chen from Stanford University visited Boston".split(),
        "Amazon Inc is located in Seattle Washington".split()
    ]
    
    print("\nTesting on new sentences:")
    for i, tokens in enumerate(test_sentences, 1):
        predicted_labels = ner_model.predict(tokens)
        entities = ner_model.extract_entities_from_tokens(tokens, predicted_labels)
        
        print(f"\nTest {i}: {' '.join(tokens)}")
        print(f"Labels: {predicted_labels}")
        
        if entities:
            print("Entities:")
            for entity in entities:
                print(f"  {entity['text']} → {entity['label']}")
        print("-" * 30)

demonstrate_ml_ner()
```

## 📝 Part-of-Speech (POS) Tagging

### Hidden Markov Model POS Tagger

```python
class HMM_POS_Tagger:
    """Hidden Markov Model for POS Tagging"""
    
    def __init__(self):
        self.transition_probs = {}  # P(tag_i | tag_{i-1})
        self.emission_probs = {}    # P(word | tag)
        self.tag_counts = Counter()
        self.word_tag_counts = defaultdict(Counter)
        self.tag_transition_counts = defaultdict(Counter)
        self.tags = set()
        self.vocabulary = set()
        
    def train(self, tagged_sentences):
        """Train HMM on tagged sentences"""
        print("Training HMM POS Tagger...")
        
        for sentence in tagged_sentences:
            prev_tag = '<START>'
            
            for word, tag in sentence:
                # Count emissions
                self.word_tag_counts[word][tag] += 1
                self.tag_counts[tag] += 1
                
                # Count transitions
                self.tag_transition_counts[prev_tag][tag] += 1
                
                # Update vocabularies
                self.tags.add(tag)
                self.vocabulary.add(word)
                
                prev_tag = tag
            
            # End of sentence transition
            self.tag_transition_counts[prev_tag]['<END>'] += 1
        
        # Calculate probabilities
        self._calculate_probabilities()
        
        print(f"Trained on {len(tagged_sentences)} sentences")
        print(f"Vocabulary size: {len(self.vocabulary)}")
        print(f"Tag set size: {len(self.tags)}")
        
    def _calculate_probabilities(self):
        """Calculate transition and emission probabilities"""
        # Transition probabilities: P(tag_i | tag_{i-1})
        for prev_tag, next_tags in self.tag_transition_counts.items():
            total_count = sum(next_tags.values())
            self.transition_probs[prev_tag] = {}
            
            for next_tag, count in next_tags.items():
                self.transition_probs[prev_tag][next_tag] = count / total_count
        
        # Emission probabilities: P(word | tag)
        for word, tag_counts in self.word_tag_counts.items():
            self.emission_probs[word] = {}
            
            for tag, count in tag_counts.items():
                self.emission_probs[word][tag] = count / self.tag_counts[tag]
    
    def viterbi_decode(self, sentence):
        """Use Viterbi algorithm to find most likely tag sequence"""
        n = len(sentence)
        
        # Initialize Viterbi tables
        viterbi = [{} for _ in range(n)]
        backpointer = [{} for _ in range(n)]
        
        # Initialize first word
        word = sentence[0]
        for tag in self.tags:
            # P(tag | <START>) * P(word | tag)
            transition_prob = self.transition_probs.get('<START>', {}).get(tag, 1e-10)
            emission_prob = self.emission_probs.get(word, {}).get(tag, 1e-10)
            
            viterbi[0][tag] = transition_prob * emission_prob
            backpointer[0][tag] = None
        
        # Forward pass
        for i in range(1, n):
            word = sentence[i]
            
            for curr_tag in self.tags:
                max_prob = 0
                best_prev_tag = None
                
                for prev_tag in self.tags:
                    # P(prev_state) * P(curr_tag | prev_tag) * P(word | curr_tag)
                    prev_prob = viterbi[i-1].get(prev_tag, 0)
                    transition_prob = self.transition_probs.get(prev_tag, {}).get(curr_tag, 1e-10)
                    emission_prob = self.emission_probs.get(word, {}).get(curr_tag, 1e-10)
                    
                    prob = prev_prob * transition_prob * emission_prob
                    
                    if prob > max_prob:
                        max_prob = prob
                        best_prev_tag = prev_tag
                
                viterbi[i][curr_tag] = max_prob
                backpointer[i][curr_tag] = best_prev_tag
        
        # Find best final state
        max_final_prob = 0
        best_final_tag = None
        
        for tag in self.tags:
            final_prob = viterbi[n-1].get(tag, 0)
            if final_prob > max_final_prob:
                max_final_prob = final_prob
                best_final_tag = tag
        
        # Backtrack to find best path
        best_path = [None] * n
        best_path[n-1] = best_final_tag
        
        for i in range(n-2, -1, -1):
            best_path[i] = backpointer[i+1][best_path[i+1]]
        
        return best_path
    
    def tag_sentence(self, words):
        """Tag a sentence with POS tags"""
        if not words:
            return []
        
        predicted_tags = self.viterbi_decode(words)
        return list(zip(words, predicted_tags))

def create_sample_pos_data():
    """Create sample POS tagged data"""
    # Simplified POS tag set
    # NN: Noun, VB: Verb, JJ: Adjective, DT: Determiner, IN: Preposition
    # CC: Conjunction, PRP: Pronoun, RB: Adverb
    
    tagged_sentences = [
        [('The', 'DT'), ('cat', 'NN'), ('sits', 'VB'), ('on', 'IN'), ('the', 'DT'), ('mat', 'NN')],
        [('A', 'DT'), ('dog', 'NN'), ('runs', 'VB'), ('fast', 'RB')],
        [('She', 'PRP'), ('likes', 'VB'), ('big', 'JJ'), ('cats', 'NN')],
        [('The', 'DT'), ('big', 'JJ'), ('dog', 'NN'), ('and', 'CC'), ('small', 'JJ'), ('cat', 'NN'), ('play', 'VB')],
        [('He', 'PRP'), ('runs', 'VB'), ('quickly', 'RB'), ('to', 'IN'), ('the', 'DT'), ('store', 'NN')],
        [('Beautiful', 'JJ'), ('flowers', 'NN'), ('bloom', 'VB'), ('in', 'IN'), ('spring', 'NN')],
        [('They', 'PRP'), ('walk', 'VB'), ('slowly', 'RB'), ('through', 'IN'), ('the', 'DT'), ('park', 'NN')],
        [('Smart', 'JJ'), ('students', 'NN'), ('study', 'VB'), ('hard', 'RB')],
        [('The', 'DT'), ('happy', 'JJ'), ('child', 'NN'), ('plays', 'VB'), ('outside', 'RB')],
        [('Birds', 'NN'), ('fly', 'VB'), ('high', 'RB'), ('in', 'IN'), ('the', 'DT'), ('sky', 'NN')]
    ]
    
    return tagged_sentences

def demonstrate_hmm_pos():
    """Demonstrate HMM POS Tagging"""
    
    print("\n📝 Hidden Markov Model POS Tagging")
    print("=" * 45)
    
    # Create training data
    training_data = create_sample_pos_data()
    
    # Train HMM
    hmm_tagger = HMM_POS_Tagger()
    hmm_tagger.train(training_data)
    
    # Test sentences
    test_sentences = [
        ['The', 'small', 'cat', 'runs'],
        ['She', 'walks', 'slowly'],
        ['Big', 'dogs', 'play', 'outside'],
        ['They', 'study', 'hard', 'in', 'school']
    ]
    
    print("\nTesting POS Tagging:")
    for i, sentence in enumerate(test_sentences, 1):
        tagged = hmm_tagger.tag_sentence(sentence)
        
        print(f"\nTest {i}: {' '.join(sentence)}")
        print(f"Tagged: {tagged}")
        
        # Show word-tag pairs
        for word, tag in tagged:
            print(f"  {word} → {tag}")
    
    # Analyze transition probabilities
    print("\n📊 Top Transition Probabilities:")
    for prev_tag, transitions in list(hmm_tagger.transition_probs.items())[:5]:
        print(f"\nFrom {prev_tag}:")
        sorted_transitions = sorted(transitions.items(), key=lambda x: x[1], reverse=True)[:3]
        for next_tag, prob in sorted_transitions:
            print(f"  → {next_tag}: {prob:.3f}")

demonstrate_hmm_pos()
```

## 📊 Text Classification

### Advanced Text Classification with Feature Engineering

```python
class AdvancedTextClassifier:
    """Advanced text classifier with multiple feature types"""
    
    def __init__(self):
        self.tfidf_vectorizer = None
        self.feature_vectorizer = DictVectorizer()
        self.classifier = RandomForestClassifier(n_estimators=100, random_state=42)
        self.nlp_pipeline = None
        
    def extract_linguistic_features(self, text):
        """Extract linguistic features from text"""
        features = {}
        
        # Basic text statistics
        features['text_length'] = len(text)
        features['word_count'] = len(text.split())
        features['sentence_count'] = len([s for s in text.split('.') if s.strip()])
        features['avg_word_length'] = np.mean([len(word) for word in text.split()])
        
        # Character-level features
        features['exclamation_count'] = text.count('!')
        features['question_count'] = text.count('?')
        features['uppercase_ratio'] = sum(1 for c in text if c.isupper()) / len(text) if text else 0
        features['digit_ratio'] = sum(1 for c in text if c.isdigit()) / len(text) if text else 0
        
        # Lexical diversity
        words = text.lower().split()
        unique_words = set(words)
        features['lexical_diversity'] = len(unique_words) / len(words) if words else 0
        
        # Punctuation features
        punctuation_count = sum(1 for c in text if c in string.punctuation)
        features['punctuation_ratio'] = punctuation_count / len(text) if text else 0
        
        # Readability approximation (simplified)
        if words:
            avg_sentence_length = len(words) / max(1, features['sentence_count'])
            features['avg_sentence_length'] = avg_sentence_length
        else:
            features['avg_sentence_length'] = 0
        
        return features
    
    def extract_ngram_features(self, text, n=2):
        """Extract character n-gram features"""
        features = {}
        
        # Character n-grams
        text_clean = ''.join(c.lower() for c in text if c.isalnum() or c.isspace())
        
        for i in range(len(text_clean) - n + 1):
            ngram = text_clean[i:i+n]
            feature_name = f'char_ngram_{ngram}'
            features[feature_name] = features.get(feature_name, 0) + 1
        
        return features
    
    def combine_features(self, texts):
        """Combine different types of features"""
        combined_features = []
        
        for text in texts:
            features = {}
            
            # Add linguistic features
            ling_features = self.extract_linguistic_features(text)
            features.update(ling_features)
            
            # Add character n-gram features (limit to most common)
            ngram_features = self.extract_ngram_features(text)
            # Keep only top 50 n-grams to avoid overfitting
            sorted_ngrams = sorted(ngram_features.items(), key=lambda x: x[1], reverse=True)[:50]
            features.update(dict(sorted_ngrams))
            
            combined_features.append(features)
        
        return combined_features
    
    def train(self, texts, labels):
        """Train the advanced text classifier"""
        print("Training advanced text classifier...")
        
        # Extract combined features
        combined_features = self.combine_features(texts)
        
        # Vectorize features
        X_features = self.feature_vectorizer.fit_transform(combined_features)
        
        # Train classifier
        self.classifier.fit(X_features, labels)
        
        print(f"Training completed with {X_features.shape[1]} features")
        return self
    
    def predict(self, texts):
        """Predict labels for new texts"""
        combined_features = self.combine_features(texts)
        X_features = self.feature_vectorizer.transform(combined_features)
        
        predictions = self.classifier.predict(X_features)
        probabilities = self.classifier.predict_proba(X_features)
        
        return predictions, probabilities
    
    def get_feature_importance(self, top_n=20):
        """Get most important features"""
        feature_names = self.feature_vectorizer.get_feature_names_out()
        importances = self.classifier.feature_importances_
        
        feature_importance = list(zip(feature_names, importances))
        feature_importance.sort(key=lambda x: x[1], reverse=True)
        
        return feature_importance[:top_n]

def demonstrate_advanced_classification():
    """Demonstrate advanced text classification"""
    
    # Sample dataset: Product reviews
    reviews = [
        # Positive reviews
        "This product is absolutely amazing! I love it so much!",
        "Excellent quality and fast shipping. Highly recommended!",
        "Perfect! Exactly what I was looking for. Great value!",
        "Outstanding service and product quality. Will buy again!",
        "Fantastic! Exceeded my expectations in every way!",
        "Great product, works perfectly as described. Very happy!",
        "Superb quality and quick delivery. Excellent seller!",
        "Amazing! This is the best purchase I've made this year!",
        
        # Negative reviews  
        "Terrible quality! Broke after one day. Waste of money!",
        "Horrible! Nothing like the description. Very disappointed.",
        "Poor quality and late delivery. Would not recommend.",
        "Awful product! Doesn't work at all. Want my money back!",
        "Bad experience. Product is cheaply made and useless.",
        "Disappointing! Not worth the price. Poor customer service.",
        "Terrible! Arrived damaged and seller won't respond.",
        "Worst purchase ever! Complete waste of time and money!"
    ]
    
    labels = ['positive'] * 8 + ['negative'] * 8
    
    print("\n📊 Advanced Text Classification")
    print("=" * 40)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        reviews, labels, test_size=0.3, random_state=42, stratify=labels
    )
    
    # Train classifier
    classifier = AdvancedTextClassifier()
    classifier.train(X_train, y_train)
    
    # Test classifier
    predictions, probabilities = classifier.predict(X_test)
    
    print("Test Results:")
    for text, true_label, pred_label, probs in zip(X_test, y_test, predictions, probabilities):
        confidence = max(probs)
        print(f"\nText: '{text[:40]}...'")
        print(f"True: {true_label}, Predicted: {pred_label}")
        print(f"Confidence: {confidence:.3f}")
    
    # Feature importance
    important_features = classifier.get_feature_importance(top_n=15)
    
    print("\n🔍 Most Important Features:")
    for feature, importance in important_features:
        print(f"  {feature}: {importance:.4f}")
    
    # Visualize feature importance
    features, importances = zip(*important_features)
    
    plt.figure(figsize=(12, 8))
    plt.barh(range(len(features)), importances)
    plt.yticks(range(len(features)), features)
    plt.xlabel('Feature Importance')
    plt.title('Top Features for Text Classification')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.show()
    
    return classifier

advanced_classifier = demonstrate_advanced_classification()
```

## 🔍 Information Extraction

### Relation Extraction

```python
class RelationExtractor:
    """Extract relations between entities"""
    
    def __init__(self):
        self.relation_patterns = {
            'WORKS_AT': [
                r'(.+?)\s+(?:works|worked|employed)\s+(?:at|for|with)\s+(.+)',
                r'(.+?)\s+(?:is|was)\s+(?:a|an)\s+(?:employee|worker|staff)\s+(?:at|of)\s+(.+)',
            ],
            'LOCATED_IN': [
                r'(.+?)\s+(?:is|are|was|were)\s+(?:located|situated|based)\s+in\s+(.+)',
                r'(.+?)\s+in\s+(.+?)\s+(?:city|state|country)',
            ],
            'CEO_OF': [
                r'(.+?)\s+(?:is|was)\s+(?:the\s+)?(?:CEO|chief executive officer)\s+of\s+(.+)',
                r'(.+?),?\s+CEO\s+of\s+(.+)',
            ],
            'FOUNDED': [
                r'(.+?)\s+(?:founded|established|created)\s+(.+)',
                r'(.+?)\s+was\s+founded\s+by\s+(.+)',
            ]
        }
    
    def extract_relations(self, text, entities=None):
        """Extract relations from text"""
        relations = []
        
        for relation_type, patterns in self.relation_patterns.items():
            for pattern in patterns:
                matches = re.finditer(pattern, text, re.IGNORECASE)
                
                for match in matches:
                    entity1 = match.group(1).strip()
                    entity2 = match.group(2).strip()
                    
                    # Clean entities
                    entity1 = self._clean_entity(entity1)
                    entity2 = self._clean_entity(entity2)
                    
                    if entity1 and entity2:
                        relations.append({
                            'entity1': entity1,
                            'relation': relation_type,
                            'entity2': entity2,
                            'text_span': match.group(0),
                            'confidence': 0.8  # Rule-based confidence
                        })
        
        return relations
    
    def _clean_entity(self, entity):
        """Clean extracted entity text"""
        # Remove articles and common words
        stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by'}
        
        words = entity.split()
        cleaned_words = []
        
        for word in words:
            # Remove punctuation
            word = word.strip(string.punctuation)
            # Skip stop words
            if word.lower() not in stop_words and word:
                cleaned_words.append(word)
        
        return ' '.join(cleaned_words)
    
    def extract_knowledge_base(self, texts):
        """Extract knowledge base from multiple texts"""
        knowledge_base = defaultdict(list)
        
        for text in texts:
            relations = self.extract_relations(text)
            
            for relation in relations:
                key = (relation['entity1'], relation['relation'], relation['entity2'])
                knowledge_base[key].append({
                    'text': text,
                    'confidence': relation['confidence'],
                    'span': relation['text_span']
                })
        
        return dict(knowledge_base)

def demonstrate_relation_extraction():
    """Demonstrate relation extraction"""
    
    # Sample texts with relations
    texts = [
        "John Smith works at Apple Inc as a software engineer.",
        "Apple Inc is located in Cupertino, California.",
        "Tim Cook is the CEO of Apple Inc.",
        "Steve Jobs founded Apple Inc in 1976.",
        "Microsoft Corporation is based in Redmond, Washington.",
        "Satya Nadella is CEO of Microsoft Corporation.",
        "Bill Gates founded Microsoft with Paul Allen.",
        "Google was founded by Larry Page and Sergey Brin.",
        "Sundar Pichai is the CEO of Google Inc.",
        "Google Inc is located in Mountain View, California."
    ]
    
    print("\n🔍 Relation Extraction")
    print("=" * 30)
    
    extractor = RelationExtractor()
    
    # Extract relations from each text
    print("Relations found in texts:")
    for i, text in enumerate(texts, 1):
        relations = extractor.extract_relations(text)
        
        print(f"\nText {i}: {text}")
        if relations:
            for relation in relations:
                print(f"  {relation['entity1']} → {relation['relation']} → {relation['entity2']}")
        else:
            print("  No relations found")
    
    # Build knowledge base
    knowledge_base = extractor.extract_knowledge_base(texts)
    
    print("\n📚 Extracted Knowledge Base:")
    for (entity1, relation, entity2), evidences in knowledge_base.items():
        print(f"\n{entity1} → {relation} → {entity2}")
        print(f"  Evidence count: {len(evidences)}")
        for evidence in evidences[:2]:  # Show first 2 evidences
            print(f"    '{evidence['span']}' (confidence: {evidence['confidence']})")
    
    # Visualize knowledge graph
    print("\n🕸️ Knowledge Graph Structure:")
    entities = set()
    edges = []
    
    for (entity1, relation, entity2), evidences in knowledge_base.items():
        entities.add(entity1)
        entities.add(entity2)
        edges.append((entity1, entity2, relation, len(evidences)))
    
    print(f"Entities: {len(entities)}")
    print(f"Relations: {len(edges)}")
    
    # Simple visualization
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Position entities randomly for visualization
    entity_positions = {}
    np.random.seed(42)
    
    for i, entity in enumerate(entities):
        angle = 2 * np.pi * i / len(entities)
        x = np.cos(angle) * (1 + 0.3 * np.random.random())
        y = np.sin(angle) * (1 + 0.3 * np.random.random())
        entity_positions[entity] = (x, y)
    
    # Draw entities
    for entity, (x, y) in entity_positions.items():
        ax.scatter(x, y, s=500, alpha=0.7)
        ax.annotate(entity, (x, y), xytext=(5, 5), textcoords='offset points', 
                   fontsize=8, ha='left')
    
    # Draw relations
    for entity1, entity2, relation, count in edges:
        x1, y1 = entity_positions[entity1]
        x2, y2 = entity_positions[entity2]
        
        ax.arrow(x1, y1, x2-x1, y2-y1, head_width=0.05, head_length=0.05,
                fc='red', ec='red', alpha=0.6, length_includes_head=True)
        
        # Add relation label
        mid_x, mid_y = (x1 + x2) / 2, (y1 + y2) / 2
        ax.annotate(f"{relation}\n({count})", (mid_x, mid_y), 
                   fontsize=6, ha='center', va='center',
                   bbox=dict(boxstyle='round,pad=0.2', facecolor='yellow', alpha=0.7))
    
    ax.set_xlim(-2, 2)
    ax.set_ylim(-2, 2)
    ax.set_title('Extracted Knowledge Graph')
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

demonstrate_relation_extraction()
```

## 🎯 Evaluation Metrics for NLP Tasks

### Comprehensive Evaluation Framework

```python
class NLPEvaluator:
    """Comprehensive evaluation for NLP tasks"""
    
    def __init__(self):
        pass
    
    def evaluate_sequence_labeling(self, true_labels, pred_labels, label_type='BIO'):
        """Evaluate sequence labeling tasks (NER, POS)"""
        from sklearn.metrics import classification_report, precision_recall_fscore_support
        
        # Flatten sequences if needed
        if isinstance(true_labels[0], list):
            true_flat = [label for seq in true_labels for label in seq]
            pred_flat = [label for seq in pred_labels for label in seq]
        else:
            true_flat = true_labels
            pred_flat = pred_labels
        
        # Overall metrics
        precision, recall, f1, support = precision_recall_fscore_support(
            true_flat, pred_flat, average='weighted'
        )
        
        # Per-class metrics
        report = classification_report(true_flat, pred_flat, output_dict=True)
        
        # Entity-level evaluation for BIO format
        entity_metrics = None
        if label_type == 'BIO':
            entity_metrics = self._evaluate_entities(true_labels, pred_labels)
        
        return {
            'overall': {
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'accuracy': sum(t == p for t, p in zip(true_flat, pred_flat)) / len(true_flat)
            },
            'per_class': report,
            'entity_level': entity_metrics
        }
    
    def _evaluate_entities(self, true_sequences, pred_sequences):
        """Evaluate at entity level for BIO sequences"""
        true_entities = set()
        pred_entities = set()
        
        for seq_idx, (true_seq, pred_seq) in enumerate(zip(true_sequences, pred_sequences)):
            true_entities.update(self._extract_entities_from_bio(true_seq, seq_idx))
            pred_entities.update(self._extract_entities_from_bio(pred_seq, seq_idx))
        
        # Calculate precision, recall, F1
        correct = len(true_entities & pred_entities)
        precision = correct / len(pred_entities) if pred_entities else 0
        recall = correct / len(true_entities) if true_entities else 0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0
        
        return {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'true_entities': len(true_entities),
            'pred_entities': len(pred_entities),
            'correct_entities': correct
        }
    
    def _extract_entities_from_bio(self, bio_sequence, sequence_id):
        """Extract entities from BIO sequence"""
        entities = set()
        current_entity = None
        
        for pos, label in enumerate(bio_sequence):
            if label.startswith('B-'):
                if current_entity:
                    entities.add(current_entity)
                current_entity = (sequence_id, current_entity[1] if current_entity else pos, pos + 1, label[2:])
            
            elif label.startswith('I-') and current_entity and label[2:] == current_entity[3]:
                current_entity = (sequence_id, current_entity[1], pos + 1, current_entity[3])
            
            else:
                if current_entity:
                    entities.add(current_entity)
                current_entity = None
        
        if current_entity:
            entities.add(current_entity)
        
        return entities
    
    def evaluate_text_classification(self, true_labels, pred_labels, pred_probs=None):
        """Evaluate text classification"""
        from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                                   classification_report, confusion_matrix,
                                   roc_auc_score, roc_curve)
        
        metrics = {}
        
        # Basic metrics
        metrics['accuracy'] = accuracy_score(true_labels, pred_labels)
        
        precision, recall, f1, support = precision_recall_fscore_support(
            true_labels, pred_labels, average='weighted'
        )
        
        metrics['precision'] = precision
        metrics['recall'] = recall
        metrics['f1'] = f1
        
        # Confusion matrix
        cm = confusion_matrix(true_labels, pred_labels)
        metrics['confusion_matrix'] = cm
        
        # Classification report
        metrics['classification_report'] = classification_report(true_labels, pred_labels, output_dict=True)
        
        # AUC if probabilities provided
        if pred_probs is not None:
            unique_labels = sorted(set(true_labels))
            if len(unique_labels) == 2:
                # Binary classification
                metrics['auc'] = roc_auc_score(true_labels, pred_probs[:, 1])
            else:
                # Multi-class classification
                metrics['auc'] = roc_auc_score(true_labels, pred_probs, multi_class='ovr')
        
        return metrics

def demonstrate_nlp_evaluation():
    """Demonstrate NLP evaluation metrics"""
    
    print("\n📊 NLP Evaluation Metrics")
    print("=" * 35)
    
    evaluator = NLPEvaluator()
    
    # Example 1: NER Evaluation
    print("1. Named Entity Recognition Evaluation:")
    
    true_ner = [
        ['B-PER', 'I-PER', 'O', 'O', 'B-ORG', 'I-ORG'],
        ['O', 'B-PER', 'O', 'B-LOC', 'I-LOC']
    ]
    
    pred_ner = [
        ['B-PER', 'I-PER', 'O', 'O', 'B-ORG', 'O'],  # Missed I-ORG
        ['O', 'B-PER', 'O', 'B-LOC', 'I-LOC']        # Perfect
    ]
    
    ner_metrics = evaluator.evaluate_sequence_labeling(true_ner, pred_ner)
    
    print(f"  Overall F1: {ner_metrics['overall']['f1']:.3f}")
    print(f"  Entity-level F1: {ner_metrics['entity_level']['f1']:.3f}")
    print(f"  Correct entities: {ner_metrics['entity_level']['correct_entities']}")
    print(f"  Total true entities: {ner_metrics['entity_level']['true_entities']}")
    
    # Example 2: Text Classification Evaluation
    print("\n2. Text Classification Evaluation:")
    
    true_class = ['positive', 'negative', 'positive', 'negative', 'positive']
    pred_class = ['positive', 'negative', 'negative', 'negative', 'positive']  # One error
    pred_probs = np.array([
        [0.1, 0.9],  # positive (correct)
        [0.8, 0.2],  # negative (correct) 
        [0.7, 0.3],  # negative (wrong, should be positive)
        [0.9, 0.1],  # negative (correct)
        [0.2, 0.8]   # positive (correct)
    ])
    
    class_metrics = evaluator.evaluate_text_classification(true_class, pred_class, pred_probs)
    
    print(f"  Accuracy: {class_metrics['accuracy']:.3f}")
    print(f"  F1-score: {class_metrics['f1']:.3f}")
    print(f"  AUC: {class_metrics['auc']:.3f}")
    
    # Visualize confusion matrix
    cm = class_metrics['confusion_matrix']
    labels = sorted(set(true_class))
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=labels, yticklabels=labels)
    plt.title('Confusion Matrix - Text Classification')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    plt.show()
    
    # Example 3: Error Analysis
    print("\n3. Error Analysis:")
    
    errors = []
    for i, (true_label, pred_label) in enumerate(zip(true_class, pred_class)):
        if true_label != pred_label:
            confidence = max(pred_probs[i])
            errors.append({
                'index': i,
                'true': true_label,
                'predicted': pred_label,
                'confidence': confidence
            })
    
    print(f"  Total errors: {len(errors)}")
    for error in errors:
        print(f"    Sample {error['index']}: {error['true']} → {error['predicted']} "
              f"(confidence: {error['confidence']:.3f})")

demonstrate_nlp_evaluation()
```

## 📚 Summary

We've covered advanced NLP applications and techniques:

### Key Applications Mastered

1. **Named Entity Recognition**: Rule-based and ML approaches
2. **Part-of-Speech Tagging**: Hidden Markov Models and Viterbi decoding
3. **Text Classification**: Advanced feature engineering and ensemble methods
4. **Information Extraction**: Relation extraction and knowledge base construction
5. **Evaluation Metrics**: Comprehensive evaluation frameworks for NLP tasks

### Technical Skills Developed

- Implementing sequence labeling algorithms from scratch
- Building feature-rich text classifiers
- Extracting structured information from unstructured text
- Evaluating NLP systems with appropriate metrics
- Understanding the pipeline from text to knowledge

### Real-World Applications

This knowledge enables you to:
- Build production NLP systems
- Extract insights from text data
- Create knowledge graphs from documents
- Evaluate and improve NLP models
- Tackle complex text understanding problems

---

**Ready to extract meaning from text? Let's build intelligent NLP systems! 🔍**