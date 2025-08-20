# ML Coursera Projects

This folder contains two basic machine learning projects completed as part of the Coursera ML course:

## 1. Spam Email Classifier

**Description:**
A machine learning model that classifies emails as 'spam' or 'ham' (not spam) using text data. The project demonstrates text preprocessing, feature extraction, model training, and prediction.

**Main Steps:**
- Load and clean the dataset (`spam.csv`)
- Preprocess text (lowercase, remove punctuation)
- Convert text to numeric features using `CountVectorizer` and `TfidfVectorizer`
- Train a `LogisticRegression` model
- Evaluate accuracy and predict new emails

**How to Run:**
1. Open `Spam_Email.ipynb` in Jupyter or VS Code.
2. Run all cells in order.
3. Enter an email in the input cell to classify it as spam or ham.

**Requirements:**
- pandas
- scikit-learn
- matplotlib

---

## 2. Student Score Prediction

**Description:**
A regression model that predicts student scores based on study hours. The project demonstrates data visualization, linear regression, polynomial regression, and model evaluation.

**Main Steps:**
- Load the dataset (`Student Study Hour V2.csv`)
- Visualize the relationship between hours and scores
- Train a `LinearRegression` model
- Apply polynomial feature engineering for improved predictions
- Evaluate model performance using MSE and R² score
- Predict scores for new input hours

**How to Run:**
1. Open `Score_orediction.ipynb` in Jupyter or VS Code.
2. Run all cells in order.
3. Enter the number of study hours to predict the score.

**Requirements:**
- pandas
- scikit-learn
- matplotlib

---

## Setup Instructions

1. Install required packages:
   ```bash
   pip install -r requirements.txt
   ```
2. Place the datasets (`spam.csv`, `Student Study Hour V2.csv`) in the project folder.
3. Open the notebooks and run the code.

---

## Files
- `Spam_Email.ipynb`: Spam email classification notebook
- `Score_orediction.ipynb`: Student score prediction notebook
- `requirements.txt`: List of required Python packages
- `README.md`: This documentation file
- `spam.csv`: Email dataset
- `Student Study Hour V2.csv`: Study hours and scores dataset
