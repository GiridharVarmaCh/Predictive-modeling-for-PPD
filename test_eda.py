import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from collections import Counter
import re

# Load datasets
structured_df = pd.read_csv('structured.csv')
unstructured_df = pd.read_csv('unstructured.csv')

# --- Missing Value Analysis ---
# Calculate missing value counts for structured data
missing_counts = structured_df.isnull().sum()
print(missing_counts)
missing_counts = missing_counts[missing_counts > 0]  # Only columns with missing values

if not missing_counts.empty:
    plt.figure(figsize=(10, 5))
    ax = sns.barplot(x=missing_counts.index, y=missing_counts.values, palette="rocket")
    plt.xticks(rotation=45, ha='right')
    plt.ylabel('Count of Missing Values')
    plt.title('Missing Value Count per Column - Structured Data')
    
    # Annotate the bars with the count values
    for p in ax.patches:
        ax.annotate(f"{int(p.get_height())}",
                    (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha='center', va='bottom', fontsize=10, color='black', xytext=(0, 3),
                    textcoords='offset points')
    
    plt.tight_layout()
    plt.show()
else:
    print("No missing values in structured data columns.")



# Calculate missing value counts for unstructured data
missing_counts_unstructured = unstructured_df.isnull().sum()
missing_counts_unstructured = missing_counts_unstructured[missing_counts_unstructured > 0]  # Only columns with missing values
print(missing_counts_unstructured)
if not missing_counts_unstructured.empty:
    plt.figure(figsize=(max(12, len(missing_counts_unstructured)*0.7), 5))
    ax = sns.barplot(x=missing_counts_unstructured.index, y=missing_counts_unstructured.values, palette="mako")
    plt.xticks(rotation=90, ha='center', size=8)
    plt.ylabel('Count of Missing Values')
    plt.title('Missing Value Count per Column - Unstructured Data')
    
    # Annotate the bars with the count values
    for p in ax.patches:
        ax.annotate(f"{int(p.get_height())}",
                    (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha='center', va='bottom', fontsize=9, color='black', xytext=(0, 3),
                    textcoords='offset points')

    plt.tight_layout()
    plt.show()
else:
    print("No missing values in unstructured data columns.")


# --- Target Label Distribution ---
target_column = 'Feeling anxious'  # Replace with your actual target label column name
if target_column in structured_df.columns:
    plt.figure(figsize=(6,4))
    sns.countplot(data=structured_df, x=target_column)
    plt.title('Target Label Distribution')
    plt.show()
else:
    print(f"Target column '{target_column}' not found in structured data.")

# --- Correlation Heatmap After Encoding ---
encoded_df = structured_df.copy()
for col in encoded_df.select_dtypes(include=['object']).columns:
    encoded_df[col] = LabelEncoder().fit_transform(encoded_df[col].astype(str))

plt.figure(figsize=(12,10))
corr = encoded_df.corr()
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', center=0)
plt.title('Correlation Heatmap of Encoded Structured Features')
plt.tight_layout()
plt.show()

# --- Text EDA ---
text_column = 'text' if 'text' in unstructured_df.columns else 'fullname'

unstructured_df['text_length'] = unstructured_df[text_column].astype(str).apply(len)
avg_length = unstructured_df['text_length'].mean()
blank_counts = unstructured_df[text_column].isnull().sum() + (unstructured_df[text_column].astype(str).str.strip() == '').sum()
print(f'Average text length: {avg_length:.2f}')
print(f'Blank or missing text responses: {blank_counts}')

# Common words frequency
all_text = ' '.join(unstructured_df[text_column].astype(str)).lower()
all_text = re.sub(r'[^a-z\s]', '', all_text)
words = all_text.split()
common_words = Counter(words).most_common(20)
words, freqs = zip(*common_words)

plt.figure(figsize=(10,6))
sns.barplot(x=list(freqs), y=list(words))
plt.title("Most Frequent Words in Unstructured Text")
plt.xlabel("Count")
plt.ylabel("Word")
plt.show()

# --- Inconsistent or Unexpected Category Values ---
for col in structured_df.select_dtypes(include=['object']).columns:
    unique_vals = structured_df[col].unique()
    print(f"Unique values in '{col}': {unique_vals}\n")

# --- Cross-tabulation Between Related Variables ---
var1, var2 = 'Feeling anxious', 'Feeling sad or Tearful'  # Replace or expand as appropriate
if var1 in structured_df.columns and var2 in structured_df.columns:
    ct = pd.crosstab(structured_df[var1], structured_df[var2])
    print(f"Cross-tabulation between '{var1}' and '{var2}':")
    print(ct)

    plt.figure(figsize=(8,6))
    sns.heatmap(ct, annot=True, fmt='d', cmap='YlGnBu')
    plt.title(f'Cross-tabulation: {var1} vs {var2}')
    plt.show()
else:
    print(f"Variables '{var1}' or '{var2}' not found in structured data.")
