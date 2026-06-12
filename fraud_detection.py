import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_curve, auc
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings('ignore')

# ==========================================
# 1. DATA COLLECTION (Synthetic for demonstration)
# ==========================================
print("Generating synthetic highly imbalanced dataset (simulating Credit Card Fraud)...")
# In a real scenario, you would do: df = pd.read_csv('creditcard.csv')
X, y = make_classification(n_samples=100000, n_features=30, n_informative=5, 
                           n_redundant=5, n_repeated=0, n_classes=2, 
                           n_clusters_per_class=1, weights=[0.99, 0.01], 
                           flip_y=0.01, random_state=42)

df = pd.DataFrame(X, columns=[f'V{i}' for i in range(1, 31)])
df['Class'] = y

print(f"Dataset shape: {df.shape}")
print("Class distribution:")
print(df['Class'].value_counts(normalize=True))

# ==========================================
# 2. EXPLORATORY DATA ANALYSIS (EDA)
# ==========================================
print("\nPerforming EDA...")
plt.figure(figsize=(8, 5))
sns.countplot(x='Class', data=df)
plt.title('Class Distribution (0: Legit, 1: Fraud)')
plt.savefig('class_distribution.png')
print("Saved class distribution plot to 'class_distribution.png'.")

# ==========================================
# 3. DATA PREPROCESSING
# ==========================================
X = df.drop('Class', axis=1)
y = df['Class']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Handle Class Imbalance using SMOTE
print("\nApplying SMOTE to handle class imbalance on training data...")
smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train_scaled, y_train)

print(f"Resampled training data shape: {X_train_resampled.shape}")
print(f"Resampled class distribution:\n{pd.Series(y_train_resampled).value_counts()}")

# ==========================================
# 4. MODEL BUILDING & EVALUATION
# ==========================================
def evaluate_model(model, X_test, y_test, model_name="Model"):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    print(f"\n--- {model_name} Evaluation ---")
    print(classification_report(y_test, y_pred))
    
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f'Confusion Matrix: {model_name}')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.savefig(f'confusion_matrix_{model_name.replace(" ", "_")}.png')
    
    # Precision-Recall AUC (Crucial for imbalanced datasets)
    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    pr_auc = auc(recall, precision)
    print(f"Precision-Recall AUC: {pr_auc:.4f}")

# Model 1: Logistic Regression
print("\nTraining Logistic Regression...")
lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train_resampled, y_train_resampled)
evaluate_model(lr_model, X_test_scaled, y_test, "Logistic Regression")

# Model 2: Random Forest
print("\nTraining Random Forest...")
rf_model = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
rf_model.fit(X_train_resampled, y_train_resampled)
evaluate_model(rf_model, X_test_scaled, y_test, "Random Forest")

print("\nPipeline execution completed successfully. Check the directory for generated plots.")
