import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve, auc
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import numpy as np

# Load structured dataset
structured_df = pd.read_csv('structured.csv')

# Define target variable and features
target_col = 'Feeling anxious'
feat_cols = structured_df.columns.difference([target_col, 'Timestamp', 'Weeks_range'])

# Drop duplicates based only on feature columns (ignoring Timestamp/Weeks_range)
structured_df = structured_df.drop_duplicates(subset=feat_cols)
print(f"Dataset shape after dropping feature-based duplicates: {structured_df.shape}")

X_struct = structured_df[list(feat_cols)]
y_struct = structured_df[target_col]

# Encode target labels if categorical
le_struct = LabelEncoder()
y_struct_encoded = le_struct.fit_transform(y_struct.astype(str))

# Train-test split
X_train_s, X_test_s, y_train_s, y_test_s = train_test_split(
    X_struct, y_struct_encoded, test_size=0.2, random_state=42, stratify=y_struct_encoded
)

# Remove duplicates within each split
X_train_s = X_train_s.drop_duplicates()
X_test_s = X_test_s.drop_duplicates()

# Drop corresponding labels to keep in sync after deduplication
y_train_s = pd.Series(y_train_s, index=X_train_s.index).loc[X_train_s.index].values
y_test_s = pd.Series(y_test_s, index=X_test_s.index).loc[X_test_s.index].values

# Encode all categorical features after splitting
for col in X_train_s.columns:
    if X_train_s[col].dtype == 'object':
        le = LabelEncoder()
        X_train_s[col] = le.fit_transform(X_train_s[col].astype(str))
        X_test_s[col] = le.transform(X_test_s[col].astype(str))

# Remove overlapping rows between train and test sets
overlap = pd.merge(X_train_s.reset_index(), X_test_s.reset_index(), how='inner', on=list(X_train_s.columns))
X_test_s_clean = X_test_s.drop(index=overlap['index_y'])
y_test_s = pd.Series(y_test_s, index=X_test_s.index)
y_test_s_clean = y_test_s.drop(index=overlap['index_y'])

print("Final dedup train set shape:", X_train_s.shape)
print("Final dedup test set shape:", X_test_s_clean.shape)
print("Overlapping rows removed from test set:", overlap.shape[0])

X_test_s = X_test_s_clean
y_test_s = y_test_s_clean.values

# Model training
clf_struct = RandomForestClassifier(n_estimators=100, random_state=42)
clf_struct.fit(X_train_s, y_train_s)

# Prediction and evaluation
y_pred_s = clf_struct.predict(X_test_s)
print("Structured Data Model Performance:")
print(classification_report(y_test_s, y_pred_s, target_names=le_struct.classes_))
print("Confusion Matrix:\n", confusion_matrix(y_test_s, y_pred_s))

# Predict probabilities for all classes
y_proba_full = clf_struct.predict_proba(X_test_s)

# ROC AUC for multiclass (one-vs-rest)
roc_auc = roc_auc_score(y_test_s, y_proba_full[:,1], multi_class='ovr')
print("ROC AUC Score:", roc_auc)

# Generate classification report as dict
report_dict = classification_report(y_test_s, y_pred_s, target_names=le_struct.classes_, output_dict=True)
classes = le_struct.classes_
precision = [report_dict[c]['precision'] for c in classes]
recall = [report_dict[c]['recall'] for c in classes]
f1 = [report_dict[c]['f1-score'] for c in classes]

# Calculate ROC curve and AUC for each class with one-vs-rest
fpr = dict()
tpr = dict()
roc_auc_per_class = dict()
for i, cls in enumerate(classes):
    fpr[i], tpr[i], _ = roc_curve(y_test_s == i, y_proba_full[:, i])
    roc_auc_per_class[i] = auc(fpr[i], tpr[i])

# Plot bar chart and ROC curve side-by-side
x = np.arange(len(classes))
width = 0.2
fig, ax = plt.subplots(1, 2, figsize=(14, 6))
# Bar chart for precision, recall, f1
ax[0].bar(x - width, precision, width, label='Precision')
ax[0].bar(x, recall, width, label='Recall')
ax[0].bar(x + width, f1, width, label='F1 Score')
ax[0].set_xticks(x)
ax[0].set_xticklabels(classes, rotation=45)
ax[0].set_ylim([0, 1])
ax[0].set_title('Classification Report Metrics - Structured Data')
ax[0].legend()
# ROC curves with AUC legend
for i, cls in enumerate(classes):
    ax[1].plot(fpr[i], tpr[i], lw=2, label=f'{cls} (AUC = {roc_auc_per_class[i]:.2f})')
ax[1].plot([0, 1], [0, 1], 'k--', lw=2)
ax[1].set_xlim([0.0, 1.0])
ax[1].set_ylim([0.0, 1.05])
ax[1].set_xlabel('False Positive Rate')
ax[1].set_ylabel('True Positive Rate')
ax[1].set_title('ROC Curves - Structured Data')
ax[1].legend(loc='lower right')
plt.tight_layout()
plt.show()

# Make a copy to avoid side-effects
X_struct_encoded = X_struct.copy()
for col in X_struct_encoded.columns:
    if X_struct_encoded[col].dtype == 'object':
        le = LabelEncoder()
        X_struct_encoded[col] = le.fit_transform(X_struct_encoded[col].astype(str))
scores = cross_val_score(clf_struct, X_struct_encoded, y_struct_encoded, cv=5, scoring='roc_auc_ovr')
print("5-fold CV ROC-AUC scores:", scores)
print("Mean CV ROC-AUC:", scores.mean())
'''
importances = clf_struct.feature_importances_
feature_names = X_train_s.columns
sorted_indices = np.argsort(importances)[::-1]
print("Feature Importances:")
for idx in sorted_indices:
    print(f"{feature_names[idx]}: {importances[idx]}")

print("\nNumber of unique values per feature:")
for col in X_struct.columns:
    print(f"{col}: {X_struct[col].nunique()} unique values")

np.random.seed(42)
y_struct_shuffled = np.random.permutation(y_struct_encoded)
clf_struct_shuff = RandomForestClassifier(n_estimators=100, random_state=42)
clf_struct_shuff.fit(X_train_s, y_struct_shuffled[:len(X_train_s)])
y_pred_shuffle = clf_struct_shuff.predict(X_test_s)
shuffle_auc = roc_auc_score(y_test_s, clf_struct_shuff.predict_proba(X_test_s)[:,1], multi_class='ovr')
print("ROC AUC with shuffled target:", shuffle_auc)
'''