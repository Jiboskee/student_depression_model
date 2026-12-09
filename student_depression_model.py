
# ============================================================
# STUDENT DEPRESSION PREDICTION MACHINE LEARNING MODEL
# ============================================================

# 1. IMPORT LIBRARIES
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# ============================================================
# 2. LOAD DATASET
# ============================================================

print("\n===== STUDENT DEPRESSION PREDICTION MODEL =====\n")

data = pd.read_excel("Studentdp.xlsx")

print("Dataset successfully loaded!")

# ============================================================
# 3. EXPLORE THE DATASET
# ============================================================

print("\n--- FIRST 5 ROWS ---")
print(data.head())

print("\n--- DATASET SHAPE ---")
print("Rows and columns:", data.shape)

print("\n--- COLUMN NAMES ---")
print(data.columns.tolist())

print("\n--- DATA INFORMATION ---")
data.info()

print("\n--- MISSING VALUES ---")
print(data.isnull().sum())

print("\n--- STATISTICAL SUMMARY ---")
print(data.describe(include="all"))

# ============================================================
# 4. PREPARE THE DATA
# ============================================================

# Remove spaces from column names
data.columns = data.columns.str.strip()

# Identify the target variable
target_column = "Depression"

if target_column not in data.columns:
    raise ValueError(
        "The column 'Depression' was not found. "
        "Please check your dataset column names."
    )

# Remove rows where the target is missing
data = data.dropna(subset=[target_column])

# Separate features (X) and target (y)
X = data.drop(columns=[target_column])
y = data[target_column]

print("\nTarget variable:", target_column)
print("Number of features:", X.shape[1])

print("\n--- TARGET DISTRIBUTION ---")
print(y.value_counts())

# ============================================================
# 5. IDENTIFY NUMERICAL AND CATEGORICAL FEATURES
# ============================================================

numerical_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

# Include any other data types as categorical
other_features = [
    column for column in X.columns
    if column not in numerical_features
    and column not in categorical_features
]

categorical_features.extend(other_features)

print("\nNumerical features:")
print(numerical_features)

print("\nCategorical features:")
print(categorical_features)

# ============================================================
# 6. PREPROCESS THE DATA
# ============================================================

# Process numerical features
numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Process categorical features
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine both preprocessing pipelines
preprocessor = ColumnTransformer([
    ("numerical", numerical_pipeline, numerical_features),
    ("categorical", categorical_pipeline, categorical_features)
])

# ============================================================
# 7. SPLIT DATA INTO TRAINING AND TESTING
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\n--- DATA SPLIT ---")
print("Training samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])

# ============================================================
# 8. BUILD THE MACHINE LEARNING MODEL
# ============================================================

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    ))
])

# ============================================================
# 9. TRAIN THE MODEL
# ============================================================

print("\nTraining the model...")

model.fit(X_train, y_train)

print("Model training completed successfully!")

# ============================================================
# 10. MAKE PREDICTIONS
# ============================================================

y_pred = model.predict(X_test)

# ============================================================
# 11. EVALUATE THE MODEL
# ============================================================

accuracy = accuracy_score(y_test, y_pred)

print("\n===== MODEL PERFORMANCE =====")

print(f"\nAccuracy: {accuracy:.4f}")
print(f"Accuracy Percentage: {accuracy * 100:.2f}%")

print("\n--- CLASSIFICATION REPORT ---")

print(classification_report(y_test, y_pred))

# ============================================================
# 12. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(y_test, y_pred)

print("\n--- CONFUSION MATRIX ---")
print(cm)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=model.classes_
)

disp.plot(cmap="Blues")

plt.title("Student Depression Prediction - Confusion Matrix")
plt.tight_layout()
plt.show()

# ============================================================
# 13. SAVE THE TRAINED MODEL
# ============================================================

joblib.dump(model, "student_depression_model.pkl")

print("\nTrained model saved as:")
print("student_depression_model.pkl")

# ============================================================
# 14. COMPLETION MESSAGE
# ============================================================

print("\n========================================")
print("STUDENT DEPRESSION MODEL COMPLETED")
print("========================================")
