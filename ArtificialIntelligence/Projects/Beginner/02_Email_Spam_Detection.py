#!/usr/bin/env python3
"""
Email Spam Detection with NLP - Beginner AI Project

This project demonstrates text classification using natural language processing
techniques to build an email spam detection system.

Author: AI Learning Assistant
Project: Beginner AI Projects Series
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
import re
import string
import warnings
warnings.filterwarnings('ignore')

# Try to import NLTK components (install if needed)
try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import PorterStemmer
    from nltk.tokenize import word_tokenize
    
    # Download required NLTK data
    nltk.download('stopwords', quiet=True)
    nltk.download('punkt', quiet=True)
    NLTK_AVAILABLE = True
except ImportError:
    print("⚠️ NLTK not available. Using basic text processing.")
    NLTK_AVAILABLE = False

# Set style for better plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class EmailSpamDetector:
    """
    Email Spam Detection System using NLP and Machine Learning
    
    This class implements a complete spam detection pipeline including:
    - Text preprocessing and feature extraction
    - Multiple classification algorithms
    - Model evaluation and comparison
    - Feature analysis and visualization
    """
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        np.random.seed(random_state)
        
        self.data = None
        self.models = {}
        self.vectorizers = {}
        self.best_model = None
        self.feature_names = None
        
        # Initialize text processing tools
        if NLTK_AVAILABLE:
            self.stop_words = set(stopwords.words('english'))
            self.stemmer = PorterStemmer()
        else:
            # Basic stop words if NLTK not available
            self.stop_words = {
                'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', 'your', 'yours',
                'yourself', 'yourselves', 'he', 'him', 'his', 'himself', 'she', 'her', 'hers',
                'herself', 'it', 'its', 'itself', 'they', 'them', 'their', 'theirs', 'themselves',
                'what', 'which', 'who', 'whom', 'this', 'that', 'these', 'those', 'am', 'is', 'are',
                'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'having', 'do', 'does',
                'did', 'doing', 'a', 'an', 'the', 'and', 'but', 'if', 'or', 'because', 'as', 'until',
                'while', 'of', 'at', 'by', 'for', 'with', 'through', 'during', 'before', 'after',
                'above', 'below', 'up', 'down', 'in', 'out', 'on', 'off', 'over', 'under', 'again',
                'further', 'then', 'once'
            }
            self.stemmer = None
    
    def generate_email_data(self, n_emails=2000):
        """Generate realistic email data for spam detection"""
        
        print("📧 Generating Email Dataset...")
        print("=" * 30)
        
        # Define spam patterns and templates
        spam_templates = [
            "URGENT: Claim your ${amount} prize NOW! Click {link} to collect your winnings!",
            "CONGRATULATIONS! You've won ${amount}! Reply with your bank details to claim.",
            "AMAZING OFFER! Get {percent}% OFF on {product}! Limited time only! Buy now!",
            "MAKE MONEY FAST! Earn ${amount} from home! No experience required! Call {phone}!",
            "CHEAP {product}! Best prices guaranteed! Order now and save {percent}%!",
            "WEIGHT LOSS MIRACLE! Lose {amount} pounds in {days} days! Doctor approved!",
            "LOAN APPROVED! Get ${amount} instantly! Bad credit OK! Apply now!",
            "SINGLES IN YOUR AREA! Meet {number} hot singles! Join free now!",
            "VIAGRA CHEAP! Best prices online! Discreet shipping! Order now!",
            "INHERITANCE SCAM: You've inherited ${amount} from unknown relative. Contact us!"
        ]
        
        ham_templates = [
            "Hi {name}, can we schedule a meeting for next {day}? Let me know what works.",
            "Thanks for your email. I'll review the document and get back to you by {day}.",
            "Team meeting tomorrow at {time} in conference room {room}. Please bring your laptops.",
            "Happy birthday! Hope you have a wonderful day. See you at the party tonight.",
            "Flight confirmation for {destination} on {date}. Check-in opens 24 hours before.",
            "Your order #{number} has shipped. Tracking number: {tracking}. Delivery in {days} days.",
            "Reminder: Doctor appointment on {date} at {time}. Please arrive 15 minutes early.",
            "Monthly report attached. Let me know if you need any clarification on the numbers.",
            "Great presentation today! The client was impressed. Let's discuss next steps.",
            "Movie tonight at {time}? I heard {title} is really good. Let me know!"
        ]
        
        emails = []
        
        # Generate spam emails (40% of total)
        n_spam = int(n_emails * 0.4)
        for i in range(n_spam):
            template = np.random.choice(spam_templates)
            
            # Fill in placeholders with random values
            content = template.format(
                amount=np.random.choice([1000, 5000, 10000, 50000, 100000]),
                link=f"www.spam{np.random.randint(1, 100)}.com",
                percent=np.random.choice([50, 70, 80, 90]),
                product=np.random.choice(["electronics", "medications", "software", "watches"]),
                phone=f"{np.random.randint(100,999)}-{np.random.randint(100,999)}-{np.random.randint(1000,9999)}",
                days=np.random.choice([7, 14, 30]),
                number=np.random.choice([10, 20, 50])
            )
            
            # Add spam characteristics
            content = content.upper() if np.random.random() < 0.3 else content
            content += "!!!" if np.random.random() < 0.4 else ""
            content += " FREE!" if np.random.random() < 0.3 else ""
            
            emails.append({
                'email_id': f'spam_{i+1}',
                'subject': self._generate_spam_subject(),
                'sender': f'spam{np.random.randint(1,1000)}@{np.random.choice(["offer", "deals", "prize", "winner"])}.com',
                'content': content,
                'label': 'spam',
                'length': len(content),
                'num_caps': sum(1 for c in content if c.isupper()),
                'num_exclamation': content.count('!'),
                'num_dollar': content.count('$'),
                'has_link': 'http' in content.lower() or 'www' in content.lower()
            })
        
        # Generate ham (legitimate) emails (60% of total)
        n_ham = n_emails - n_spam
        names = ['John', 'Sarah', 'Mike', 'Lisa', 'David', 'Emma', 'Chris', 'Anna']
        
        for i in range(n_ham):
            template = np.random.choice(ham_templates)
            
            # Fill in placeholders with random values
            content = template.format(
                name=np.random.choice(names),
                day=np.random.choice(['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday']),
                time=f"{np.random.randint(9,17)}:{np.random.choice(['00', '30'])}",
                room=f"{np.random.choice(['A', 'B', 'C'])}{np.random.randint(1,10)}",
                destination=np.random.choice(['New York', 'London', 'Tokyo', 'Paris']),
                date=f"{np.random.randint(1,28)}/{np.random.randint(1,13)}/2024",
                number=np.random.randint(1000, 9999),
                tracking=f"TR{np.random.randint(100000, 999999)}",
                days=np.random.choice([2, 3, 5, 7]),
                title=np.random.choice(['Avatar 3', 'The Matrix 5', 'Star Wars IX'])
            )
            
            emails.append({
                'email_id': f'ham_{i+1}',
                'subject': self._generate_ham_subject(),
                'sender': f'{np.random.choice(names).lower()}@{np.random.choice(["company", "gmail", "yahoo", "outlook"])}.com',
                'content': content,
                'label': 'ham',
                'length': len(content),
                'num_caps': sum(1 for c in content if c.isupper()),
                'num_exclamation': content.count('!'),
                'num_dollar': content.count('$'),
                'has_link': 'http' in content.lower() or 'www' in content.lower()
            })
        
        self.data = pd.DataFrame(emails)
        
        print(f"✅ Generated {len(self.data)} emails")
        print(f"   Spam emails: {len(self.data[self.data['label'] == 'spam'])} ({len(self.data[self.data['label'] == 'spam'])/len(self.data)*100:.1f}%)")
        print(f"   Ham emails: {len(self.data[self.data['label'] == 'ham'])} ({len(self.data[self.data['label'] == 'ham'])/len(self.data)*100:.1f}%)")
        
        return self.data
    
    def _generate_spam_subject(self):
        """Generate realistic spam email subjects"""
        spam_subjects = [
            "URGENT: Claim Your Prize!",
            "Congratulations Winner!",
            "Amazing Offer Inside!",
            "Make Money Fast!",
            "Cheap Medications!",
            "Weight Loss Miracle!",
            "Loan Approved!",
            "Hot Singles Near You!",
            "Free Gift Inside!",
            "Last Chance!"
        ]
        return np.random.choice(spam_subjects)
    
    def _generate_ham_subject(self):
        """Generate realistic legitimate email subjects"""
        ham_subjects = [
            "Meeting Reminder",
            "Project Update",
            "Flight Confirmation",
            "Happy Birthday!",
            "Order Confirmation",
            "Monthly Report",
            "Team Lunch",
            "Quick Question",
            "Thank You",
            "Weekend Plans"
        ]
        return np.random.choice(ham_subjects)
    
    def explore_data(self):
        """Perform exploratory data analysis on email data"""
        
        print("\n📊 Email Dataset Analysis")
        print("=" * 30)
        
        # Basic statistics
        print(f"\nDataset Overview:")
        print(f"  Total emails: {len(self.data)}")
        print(f"  Features: {list(self.data.columns)}")
        print(f"  Missing values: {self.data.isnull().sum().sum()}")
        
        # Class distribution
        class_counts = self.data['label'].value_counts()
        print(f"\nClass Distribution:")
        for label, count in class_counts.items():
            percentage = count / len(self.data) * 100
            print(f"  {label.title()}: {count} emails ({percentage:.1f}%)")
        
        # Text statistics
        print(f"\nText Statistics:")
        for label in ['spam', 'ham']:
            subset = self.data[self.data['label'] == label]
            print(f"  {label.title()} emails:")
            print(f"    Average length: {subset['length'].mean():.1f} characters")
            print(f"    Average capitals: {subset['num_caps'].mean():.1f}")
            print(f"    Average exclamations: {subset['num_exclamation'].mean():.1f}")
            print(f"    Average dollar signs: {subset['num_dollar'].mean():.1f}")
            print(f"    Contains links: {subset['has_link'].sum()} ({subset['has_link'].mean()*100:.1f}%)")
        
        # Create visualizations
        self._create_eda_plots()
        
        return self.data.describe()
    
    def _create_eda_plots(self):
        """Create exploratory data analysis plots"""
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.ravel()
        
        # 1. Class distribution
        class_counts = self.data['label'].value_counts()
        colors = ['lightcoral', 'lightblue']
        axes[0].bar(class_counts.index, class_counts.values, color=colors)
        axes[0].set_title('Email Class Distribution')
        axes[0].set_xlabel('Email Type')
        axes[0].set_ylabel('Count')
        
        # Add value labels
        for i, v in enumerate(class_counts.values):
            axes[0].text(i, v + 10, str(v), ha='center', va='bottom')
        
        # 2. Email length distribution by class
        for label, color in zip(['spam', 'ham'], ['red', 'blue']):
            subset = self.data[self.data['label'] == label]
            axes[1].hist(subset['length'], bins=20, alpha=0.6, label=label.title(), color=color)
        
        axes[1].set_xlabel('Email Length (characters)')
        axes[1].set_ylabel('Frequency')
        axes[1].set_title('Email Length Distribution')
        axes[1].legend()
        
        # 3. Number of capital letters
        spam_data = self.data[self.data['label'] == 'spam']['num_caps']
        ham_data = self.data[self.data['label'] == 'ham']['num_caps']
        
        axes[2].boxplot([spam_data, ham_data], labels=['Spam', 'Ham'])
        axes[2].set_title('Capital Letters Distribution')
        axes[2].set_ylabel('Number of Capital Letters')
        
        # 4. Exclamation marks
        spam_excl = self.data[self.data['label'] == 'spam']['num_exclamation']
        ham_excl = self.data[self.data['label'] == 'ham']['num_exclamation']
        
        axes[3].boxplot([spam_excl, ham_excl], labels=['Spam', 'Ham'])
        axes[3].set_title('Exclamation Marks Distribution')
        axes[3].set_ylabel('Number of Exclamation Marks')
        
        # 5. Dollar signs
        spam_dollar = self.data[self.data['label'] == 'spam']['num_dollar']
        ham_dollar = self.data[self.data['label'] == 'ham']['num_dollar']
        
        axes[4].boxplot([spam_dollar, ham_dollar], labels=['Spam', 'Ham'])
        axes[4].set_title('Dollar Signs Distribution')
        axes[4].set_ylabel('Number of Dollar Signs')
        
        # 6. Links presence
        link_stats = self.data.groupby('label')['has_link'].mean()
        axes[5].bar(link_stats.index, link_stats.values, color=['lightcoral', 'lightblue'])
        axes[5].set_title('Percentage of Emails with Links')
        axes[5].set_xlabel('Email Type')
        axes[5].set_ylabel('Percentage with Links')
        
        # Add percentage labels
        for i, v in enumerate(link_stats.values):
            axes[5].text(i, v + 0.01, f'{v:.1%}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.show()
    
    def preprocess_text(self, text):
        """Preprocess text for NLP analysis"""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove special characters and digits
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        if NLTK_AVAILABLE:
            # Tokenize
            tokens = word_tokenize(text)
            
            # Remove stop words and apply stemming
            tokens = [self.stemmer.stem(token) for token in tokens 
                     if token not in self.stop_words and len(token) > 2]
        else:
            # Basic tokenization
            tokens = text.split()
            tokens = [token for token in tokens 
                     if token not in self.stop_words and len(token) > 2]
        
        return ' '.join(tokens)
    
    def prepare_features(self):
        """Prepare features for machine learning"""
        
        print("\n🔧 Feature Engineering")
        print("=" * 25)
        
        # Preprocess text
        print("  Preprocessing email content...")
        self.data['processed_content'] = self.data['content'].apply(self.preprocess_text)
        self.data['processed_subject'] = self.data['subject'].apply(self.preprocess_text)
        
        # Combine subject and content
        self.data['combined_text'] = self.data['processed_subject'] + ' ' + self.data['processed_content']
        
        # Create additional features
        print("  Creating additional features...")
        self.data['has_urgent'] = self.data['content'].str.contains('urgent|URGENT', case=False)
        self.data['has_free'] = self.data['content'].str.contains('free|FREE', case=False)
        self.data['has_money'] = self.data['content'].str.contains('money|cash|prize|win|$', case=False)
        self.data['has_caps_subject'] = self.data['subject'].apply(lambda x: any(c.isupper() for c in x))
        
        # Numerical features
        numerical_features = [
            'length', 'num_caps', 'num_exclamation', 'num_dollar', 
            'has_link', 'has_urgent', 'has_free', 'has_money', 'has_caps_subject'
        ]
        
        print(f"✅ Created {len(numerical_features)} numerical features")
        print(f"   Text features: combined_text (preprocessed)")
        
        return numerical_features
    
    def create_vectorizers(self):
        """Create different text vectorizers"""
        
        print("\n📝 Creating Text Vectorizers")
        print("=" * 30)
        
        # Bag of Words
        self.vectorizers['bow'] = CountVectorizer(
            max_features=1000,
            ngram_range=(1, 2),  # unigrams and bigrams
            stop_words='english'
        )
        
        # TF-IDF
        self.vectorizers['tfidf'] = TfidfVectorizer(
            max_features=1000,
            ngram_range=(1, 2),
            stop_words='english',
            sublinear_tf=True
        )
        
        print("✅ Created vectorizers:")
        print("   • Bag of Words (CountVectorizer)")
        print("   • TF-IDF (TfidfVectorizer)")
        
        return self.vectorizers
    
    def train_models(self):
        """Train multiple classification models"""
        
        print("\n🤖 Training Classification Models")
        print("=" * 35)
        
        # Prepare features if not already done
        if 'combined_text' not in self.data.columns:
            self.prepare_features()
        
        if not self.vectorizers:
            self.create_vectorizers()
        
        # Prepare target variable
        y = (self.data['label'] == 'spam').astype(int)
        
        # Split data
        X_text = self.data['combined_text']
        X_train_text, X_test_text, y_train, y_test = train_test_split(
            X_text, y, test_size=0.2, random_state=self.random_state, stratify=y
        )
        
        # Define models to train
        models_config = {
            'Naive Bayes': MultinomialNB(),
            'Logistic Regression': LogisticRegression(random_state=self.random_state),
            'SVM': SVC(random_state=self.random_state, probability=True),
            'Random Forest': RandomForestClassifier(random_state=self.random_state)
        }
        
        results = {}
        
        # Train models with different vectorizers
        for vec_name, vectorizer in self.vectorizers.items():
            print(f"\n📊 Training with {vec_name.upper()} vectorizer:")
            
            # Fit vectorizer on training data
            X_train_vec = vectorizer.fit_transform(X_train_text)
            X_test_vec = vectorizer.transform(X_test_text)
            
            vec_results = {}
            
            for model_name, model in models_config.items():
                print(f"  Training {model_name}...")
                
                # Train model
                model.fit(X_train_vec, y_train)
                
                # Make predictions
                y_pred = model.predict(X_test_vec)
                y_pred_proba = model.predict_proba(X_test_vec)[:, 1] if hasattr(model, 'predict_proba') else None
                
                # Calculate metrics
                accuracy = accuracy_score(y_test, y_pred)
                
                # Cross-validation
                cv_scores = cross_val_score(model, X_train_vec, y_train, cv=5, scoring='accuracy')
                
                vec_results[model_name] = {
                    'model': model,
                    'accuracy': accuracy,
                    'cv_mean': cv_scores.mean(),
                    'cv_std': cv_scores.std(),
                    'predictions': y_pred,
                    'probabilities': y_pred_proba,
                    'test_indices': X_test_text.index
                }
                
                print(f"    Accuracy: {accuracy:.3f}")
                print(f"    CV Score: {cv_scores.mean():.3f} (±{cv_scores.std():.3f})")
            
            results[vec_name] = vec_results
        
        self.models = results
        self.y_test = y_test
        
        # Find best model
        best_score = 0
        best_combination = None
        
        for vec_name, vec_results in results.items():
            for model_name, model_results in vec_results.items():
                if model_results['cv_mean'] > best_score:
                    best_score = model_results['cv_mean']
                    best_combination = (vec_name, model_name)
        
        self.best_model = best_combination
        print(f"\n🏆 Best Model: {best_combination[1]} with {best_combination[0].upper()}")
        print(f"   Cross-validation score: {best_score:.3f}")
        
        return results
    
    def evaluate_models(self):
        """Evaluate and compare model performance"""
        
        print("\n📈 Model Evaluation and Comparison")
        print("=" * 40)
        
        if not self.models:
            self.train_models()
        
        # Create comparison plots
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # 1. Accuracy comparison
        model_names = []
        accuracies = []
        cv_scores = []
        
        for vec_name, vec_results in self.models.items():
            for model_name, results in vec_results.items():
                model_names.append(f"{model_name}\n({vec_name.upper()})")
                accuracies.append(results['accuracy'])
                cv_scores.append(results['cv_mean'])
        
        x_pos = np.arange(len(model_names))
        
        axes[0, 0].bar(x_pos, accuracies, alpha=0.7, color='skyblue', label='Test Accuracy')
        axes[0, 0].bar(x_pos, cv_scores, alpha=0.7, color='orange', label='CV Score')
        axes[0, 0].set_xlabel('Model')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].set_title('Model Performance Comparison')
        axes[0, 0].set_xticks(x_pos)
        axes[0, 0].set_xticklabels(model_names, rotation=45, ha='right')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Add value labels
        for i, (acc, cv) in enumerate(zip(accuracies, cv_scores)):
            axes[0, 0].text(i, acc + 0.01, f'{acc:.3f}', ha='center', va='bottom', fontsize=8)
        
        # 2. Confusion Matrix for best model
        vec_name, model_name = self.best_model
        best_predictions = self.models[vec_name][model_name]['predictions']
        
        cm = confusion_matrix(self.y_test, best_predictions)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 1])
        axes[0, 1].set_title(f'Confusion Matrix: {model_name} ({vec_name.upper()})')
        axes[0, 1].set_xlabel('Predicted')
        axes[0, 1].set_ylabel('Actual')
        axes[0, 1].set_xticklabels(['Ham', 'Spam'])
        axes[0, 1].set_yticklabels(['Ham', 'Spam'])
        
        # 3. Feature importance (for Random Forest with TF-IDF)
        if 'tfidf' in self.models and 'Random Forest' in self.models['tfidf']:
            rf_model = self.models['tfidf']['Random Forest']['model']
            tfidf_vectorizer = self.vectorizers['tfidf']
            
            # Get feature names and importance
            feature_names = tfidf_vectorizer.get_feature_names_out()
            importances = rf_model.feature_importances_
            
            # Get top 15 features
            top_indices = np.argsort(importances)[-15:]
            top_features = [feature_names[i] for i in top_indices]
            top_importances = importances[top_indices]
            
            axes[1, 0].barh(range(len(top_features)), top_importances, color='lightgreen')
            axes[1, 0].set_yticks(range(len(top_features)))
            axes[1, 0].set_yticklabels(top_features)
            axes[1, 0].set_xlabel('Feature Importance')
            axes[1, 0].set_title('Top 15 Most Important Features (Random Forest)')
        
        # 4. ROC Curve comparison (if probabilities available)
        from sklearn.metrics import roc_curve, auc
        
        for vec_name, vec_results in self.models.items():
            for model_name, results in vec_results.items():
                if results['probabilities'] is not None:
                    fpr, tpr, _ = roc_curve(self.y_test, results['probabilities'])
                    roc_auc = auc(fpr, tpr)
                    
                    axes[1, 1].plot(fpr, tpr, linewidth=2, 
                                  label=f'{model_name} ({vec_name}) AUC={roc_auc:.3f}')
        
        axes[1, 1].plot([0, 1], [0, 1], 'k--', linewidth=1)
        axes[1, 1].set_xlim([0.0, 1.0])
        axes[1, 1].set_ylim([0.0, 1.05])
        axes[1, 1].set_xlabel('False Positive Rate')
        axes[1, 1].set_ylabel('True Positive Rate')
        axes[1, 1].set_title('ROC Curves')
        axes[1, 1].legend(loc="lower right", fontsize=8)
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        # Print detailed classification report for best model
        print(f"\n📊 Detailed Report for Best Model: {model_name} ({vec_name.upper()})")
        print("=" * 60)
        print(classification_report(self.y_test, best_predictions, 
                                  target_names=['Ham', 'Spam']))
        
        return self.models
    
    def analyze_predictions(self):
        """Analyze model predictions and errors"""
        
        print("\n🔍 Prediction Analysis")
        print("=" * 25)
        
        if not self.models:
            self.train_models()
        
        # Get best model results
        vec_name, model_name = self.best_model
        predictions = self.models[vec_name][model_name]['predictions']
        test_indices = self.models[vec_name][model_name]['test_indices']
        
        # Create analysis dataframe
        test_data = self.data.loc[test_indices].copy()
        test_data['predicted'] = predictions
        test_data['actual'] = self.y_test
        
        # Find misclassified emails
        misclassified = test_data[test_data['predicted'] != test_data['actual']]
        
        print(f"Total test emails: {len(test_data)}")
        print(f"Correctly classified: {len(test_data) - len(misclassified)}")
        print(f"Misclassified: {len(misclassified)}")
        
        if len(misclassified) > 0:
            print(f"\n❌ Misclassification Analysis:")
            
            # False positives (ham classified as spam)
            false_positives = misclassified[(misclassified['actual'] == 0) & (misclassified['predicted'] == 1)]
            print(f"   False Positives (Ham → Spam): {len(false_positives)}")
            
            if len(false_positives) > 0:
                print(f"   Sample False Positive:")
                fp_sample = false_positives.iloc[0]
                print(f"     Subject: {fp_sample['subject']}")
                print(f"     Content: {fp_sample['content'][:100]}...")
            
            # False negatives (spam classified as ham)
            false_negatives = misclassified[(misclassified['actual'] == 1) & (misclassified['predicted'] == 0)]
            print(f"   False Negatives (Spam → Ham): {len(false_negatives)}")
            
            if len(false_negatives) > 0:
                print(f"   Sample False Negative:")
                fn_sample = false_negatives.iloc[0]
                print(f"     Subject: {fn_sample['subject']}")
                print(f"     Content: {fn_sample['content'][:100]}...")
        
        return test_data, misclassified
    
    def predict_new_email(self, subject, content, sender="unknown@email.com"):
        """Predict if a new email is spam or ham"""
        
        if not self.models:
            print("❌ No trained models available. Please train models first.")
            return None
        
        # Get best model
        vec_name, model_name = self.best_model
        model = self.models[vec_name][model_name]['model']
        vectorizer = self.vectorizers[vec_name]
        
        # Preprocess the email
        processed_subject = self.preprocess_text(subject)
        processed_content = self.preprocess_text(content)
        combined_text = processed_subject + ' ' + processed_content
        
        # Vectorize
        text_features = vectorizer.transform([combined_text])
        
        # Make prediction
        prediction = model.predict(text_features)[0]
        probability = model.predict_proba(text_features)[0] if hasattr(model, 'predict_proba') else None
        
        result = {
            'prediction': 'Spam' if prediction == 1 else 'Ham',
            'confidence': probability[prediction] if probability is not None else None,
            'spam_probability': probability[1] if probability is not None else None
        }
        
        print(f"\n📧 Email Classification:")
        print(f"   Subject: {subject}")
        print(f"   Sender: {sender}")
        print(f"   Prediction: {result['prediction']}")
        if result['confidence']:
            print(f"   Confidence: {result['confidence']:.3f}")
            print(f"   Spam Probability: {result['spam_probability']:.3f}")
        
        return result
    
    def run_complete_analysis(self):
        """Run the complete spam detection analysis"""
        
        print("📧 Email Spam Detection System")
        print("Complete NLP Classification Project")
        print("=" * 45)
        
        # Step 1: Generate and explore data
        self.generate_email_data()
        self.explore_data()
        
        # Step 2: Prepare features
        self.prepare_features()
        self.create_vectorizers()
        
        # Step 3: Train and evaluate models
        self.train_models()
        self.evaluate_models()
        
        # Step 4: Analyze predictions
        test_data, misclassified = self.analyze_predictions()
        
        # Step 5: Test with sample emails
        print(f"\n🧪 Testing with Sample Emails:")
        
        # Test spam email
        spam_result = self.predict_new_email(
            subject="URGENT: Claim Your $10,000 Prize NOW!",
            content="Congratulations! You've won $10,000! Click here to claim your prize immediately!"
        )
        
        # Test legitimate email
        ham_result = self.predict_new_email(
            subject="Meeting tomorrow",
            content="Hi team, just a reminder about our meeting tomorrow at 2 PM in conference room A."
        )
        
        print("\n✅ Email Spam Detection Analysis Complete!")
        print("   📊 Check the model performance comparisons above")
        print("   📈 Review the feature importance and error analysis")
        print("   🎯 Test the system with your own email examples")
        
        return {
            'data': self.data,
            'models': self.models,
            'best_model': self.best_model,
            'vectorizers': self.vectorizers,
            'test_data': test_data,
            'misclassified': misclassified
        }

def main():
    """Main function to run the email spam detection project"""
    
    print("🚀 Starting Email Spam Detection Project")
    print("Beginner AI Project - Natural Language Processing")
    print("=" * 55)
    
    # Initialize the spam detector
    detector = EmailSpamDetector(random_state=42)
    
    # Run complete analysis
    results = detector.run_complete_analysis()
    
    print(f"\n🎓 Project Learning Summary:")
    print(f"   ✅ Generated realistic email dataset with spam/ham labels")
    print(f"   ✅ Performed comprehensive text preprocessing and feature extraction")
    print(f"   ✅ Applied multiple NLP vectorization techniques (BoW, TF-IDF)")
    print(f"   ✅ Trained and compared various classification algorithms")
    print(f"   ✅ Evaluated model performance with multiple metrics")
    print(f"   ✅ Analyzed feature importance and prediction errors")
    print(f"   ✅ Built a working spam detection system")
    
    return detector, results

if __name__ == "__main__":
    spam_detector, analysis_results = main()