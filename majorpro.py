import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score

# Models
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

df = pd.read_csv("heart.csv")
'''print(df.shape)       # how many rows and columns
print(df.head())      # first 5 rows
print(df.info())      # data types
print(df.describe())  # statistics'''

'''# Check for missing values
print(df.isnull().sum())

# Check target distribution
print(df['target'].value_counts())'''

'''# ── Step 2: EDA ──────────────────────────────

# 1. Target distribution plot
sns.countplot(x='target', data=df)
plt.title("Heart Disease Count (0=No, 1=Yes)")
plt.show()

# 2. Correlation heatmap
plt.figure(figsize=(12, 8))
sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Feature Correlation Heatmap")
plt.show()

# 3. Age vs Max Heart Rate (colored by target)
sns.scatterplot(x='age', y='thalach', hue='target', data=df)
plt.title("Age vs Max Heart Rate")
plt.show()

# 4. Chest pain type vs target
sns.countplot(x='cp', hue='target', data=df)
plt.title("Chest Pain Type vs Heart Disease")
plt.show()'''

# ── Step 3: Preprocessing ─────────────────────

X = df.drop('target', axis=1)   # features
y = df['target']                 # label

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train/test split (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42)

print("Train size:", X_train.shape)
print("Test size:", X_test.shape)

# ── Step 4: Train Models ───────────────────────

# 1. Logistic Regression
lr = LogisticRegression()
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)

# 2. Decision Tree
dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)
dt_pred = dt.predict(X_test)

# 3. Random Forest
rf = RandomForestClassifier(random_state=42)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)

# ── Step 5: Evaluate Models ───────────────────

models = {
    "Logistic Regression": lr_pred,
    "Decision Tree": dt_pred,
    "Random Forest": rf_pred
}

for name, pred in models.items():
    print(f"\n── {name} ──")
    print(f"Accuracy: {accuracy_score(y_test, pred):.2f}")
    print(classification_report(y_test, pred))

    # ── Step 4: Neural Network ─────────────────────
import tensorflow as tf
from tensorflow import keras

# Build model
model = keras.Sequential([
    keras.layers.Dense(16, activation='relu', input_shape=(13,)),
    keras.layers.Dense(8, activation='relu'),
    keras.layers.Dense(1, activation='sigmoid')
])

# Compile
model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'])

# Train
history = model.fit(X_train, y_train,
                    epochs=50,
                    batch_size=16,
                    validation_split=0.2,
                    verbose=1)

# Evaluate
nn_loss, nn_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\nNeural Network Accuracy: {nn_acc:.2f}")

# Predict
nn_pred = (model.predict(X_test) > 0.5).astype(int)
print(classification_report(y_test, nn_pred))

# ── Step 6: Feature Importance (Random Forest) ──

importances = rf.feature_importances_
feature_names = df.drop('target', axis=1).columns

plt.figure(figsize=(10, 6))
sns.barplot(x=importances, y=feature_names)
plt.title("Feature Importance - Random Forest")
plt.xlabel("Importance Score")
plt.show()

# ── Step 7: Confusion Matrices ──────────────────

fig, axes = plt.subplots(2, 2, figsize=(12, 10))

models_cm = {
    "Logistic Regression": lr_pred,
    "Decision Tree": dt_pred,
    "Random Forest": rf_pred,
    "Neural Network": nn_pred
}

for ax, (name, pred) in zip(axes.flatten(), models_cm.items()):
    cm = confusion_matrix(y_test, pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
    ax.set_title(name)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

plt.tight_layout()
plt.show()

# ── Step 8: Accuracy Comparison Bar Chart ────────

model_names = ["Logistic Regression", "Decision Tree",
               "Random Forest", "Neural Network"]
accuracies = [
    accuracy_score(y_test, lr_pred),
    accuracy_score(y_test, dt_pred),
    accuracy_score(y_test, rf_pred),
    nn_acc
]

plt.figure(figsize=(8, 5))
sns.barplot(x=model_names, y=accuracies, palette='viridis')
plt.title("Model Accuracy Comparison")
plt.ylabel("Accuracy")
plt.ylim(0.6, 1.0)
for i, v in enumerate(accuracies):
    plt.text(i, v + 0.01, f"{v:.2f}", ha='center', fontweight='bold')
plt.show()