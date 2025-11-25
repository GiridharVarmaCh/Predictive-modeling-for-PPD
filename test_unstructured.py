import pandas as pd
import numpy as np
import string
import re
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve, auc
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
from textblob import TextBlob
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sentence_transformers import SentenceTransformer

# Download NLTK stopwords and wordnet data (one-time setup)
nltk.download('stopwords')
nltk.download('wordnet')

# Load unstructured dataset
unstructured_df = pd.read_csv('unstructured.csv')

# Drop duplicate rows based on 'text' column
unstructured_df = unstructured_df.drop_duplicates(subset=['text'])

# Extract text column and fill missing, clarify mapping
texts = unstructured_df['text'].fillna('')

# Basic text cleaning function
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = text.lower()
    text = re.sub(f'[{string.punctuation}]', '', text)
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return ' '.join(tokens)

texts_cleaned = texts.apply(clean_text)

# Sentiment analysis for target mapping
sentiments = texts_cleaned.apply(lambda x: TextBlob(x).sentiment)
unstructured_df['polarity'] = sentiments.apply(lambda x: x.polarity)
unstructured_df['subjectivity'] = sentiments.apply(lambda x: x.subjectivity)
unstructured_df['sentiment_class'] = unstructured_df['polarity'].apply(
    lambda x: 'positive' if x > 0 else ('negative' if x < 0 else 'neutral')
)

# Use sentiment_class as target labels
y_unstr = unstructured_df['sentiment_class']

# SentenceTransformer embeddings (highly recommended for short texts)
embedder = SentenceTransformer('all-MiniLM-L6-v2')
X_text_emb = embedder.encode(list(texts_cleaned), show_progress_bar=True)

# Encode target labels
le_sent = LabelEncoder()
y_unstr_encoded = le_sent.fit_transform(y_unstr)

# Stratified train-test split by target class
indices = np.arange(len(unstructured_df))
train_indices, test_indices = train_test_split(
    indices, test_size=0.2, random_state=42, stratify=y_unstr_encoded
)
X_train_u = X_text_emb[train_indices]
X_test_u = X_text_emb[test_indices]
y_train_u = y_unstr_encoded[train_indices]
y_test_u = y_unstr_encoded[test_indices]

# Remove overlaps between train/test based on cleaned text (redundant after dropping duplicates)
train_texts = set(texts_cleaned.iloc[train_indices])
test_texts = set(texts_cleaned.iloc[test_indices])
overlap_texts = train_texts.intersection(test_texts)
if overlap_texts:
    test_mask = [text not in overlap_texts for text in texts_cleaned.iloc[test_indices]]
    X_test_u = X_test_u[test_mask]
    y_test_u = y_test_u[test_mask]

# Check class distribution after split (optional)
class_dist = pd.Series(le_sent.inverse_transform(y_test_u)).value_counts()
print("Test set class distribution:\n", class_dist)

# Train Random Forest classifier
clf_unstructured = RandomForestClassifier(n_estimators=100, random_state=42)
clf_unstructured.fit(X_train_u, y_train_u)
u_pred = clf_unstructured.predict(X_test_u)

# Print model performance metrics
print("Unstructured Text Sentiment Model Performance:")
print(classification_report(y_test_u, u_pred, target_names=le_sent.classes_))
print("Confusion Matrix:")
print(confusion_matrix(y_test_u, u_pred))

# ROC AUC evaluation
u_proba = clf_unstructured.predict_proba(X_test_u)
roc_auc_unstr = roc_auc_score(y_test_u, u_proba, multi_class='ovr')
print(f"ROC AUC Score: {roc_auc_unstr:.4f}")

# Prepare bar and ROC plot (as in structured model)
report_dict_u = classification_report(y_test_u, u_pred, target_names=le_sent.classes_, output_dict=True)
classes_u = le_sent.classes_
precision_u = [report_dict_u[c]['precision'] for c in classes_u]
recall_u = [report_dict_u[c]['recall'] for c in classes_u]
f1_u = [report_dict_u[c]['f1-score'] for c in classes_u]

fpr_u, tpr_u, roc_auc_per_class_u = dict(), dict(), dict()
for i, cls in enumerate(classes_u):
    fpr_u[i], tpr_u[i], _ = roc_curve(y_test_u == i, u_proba[:, i])
    roc_auc_per_class_u[i] = auc(fpr_u[i], tpr_u[i])

x = np.arange(len(classes_u))
width = 0.2
fig, ax = plt.subplots(1, 2, figsize=(14, 6))
# Bar chart for metrics
ax[0].bar(x - width, precision_u, width, label='Precision')
ax[0].bar(x, recall_u, width, label='Recall')
ax[0].bar(x + width, f1_u, width, label='F1 Score')
ax[0].set_xticks(x)
ax[0].set_xticklabels(classes_u, rotation=45)
ax[0].set_ylim([0, 1])
ax[0].set_title('Classification Report Metrics - Unstructured Data')
ax[0].legend()
# ROC curves per class
for i, cls in enumerate(classes_u):
    ax[1].plot(fpr_u[i], tpr_u[i], lw=2, label=f'{cls} (AUC = {roc_auc_per_class_u[i]:.2f})')
ax[1].plot([0, 1], [0, 1], 'k--', lw=2)
ax[1].set_xlim([0.0, 1.0])
ax[1].set_ylim([0.0, 1.05])
ax[1].set_xlabel('False Positive Rate')
ax[1].set_ylabel('True Positive Rate')
ax[1].set_title('ROC Curves - Unstructured Data')
ax[1].legend(loc='lower right')
plt.tight_layout()
plt.show()

# 5-fold CV ROC-AUC scores
scores_unstr = cross_val_score(clf_unstructured, X_text_emb, y_unstr_encoded, cv=5, scoring='roc_auc_ovr')
print("\n5-fold CV ROC-AUC scores:", scores_unstr)
print("Mean CV ROC-AUC:", scores_unstr.mean())
