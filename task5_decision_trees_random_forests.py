"""
=====================================
Task 5: Decision Trees & Random Forests
AIML Internship - Elevate Labs
=====================================
"""

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.model_selection import cross_val_score

from sklearn.tree import DecisionTreeClassifier
from sklearn.tree import plot_tree

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report


# -----------------------------
# Load Dataset
# -----------------------------

df = pd.read_csv("heart.csv")

print(df.head())


# -----------------------------
# Features and Target
# -----------------------------

X = df.drop("target", axis=1)
y = df["target"]


# -----------------------------
# Train-Test Split
# -----------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# -----------------------------
# Decision Tree Classifier
# -----------------------------

dt = DecisionTreeClassifier(
    max_depth=4,
    random_state=42
)

dt.fit(X_train, y_train)

y_pred_dt = dt.predict(X_test)

dt_accuracy = accuracy_score(
    y_test,
    y_pred_dt
)

print("\nDecision Tree Accuracy:")
print(dt_accuracy)


# -----------------------------
# Visualize Tree
# -----------------------------

plt.figure(figsize=(18, 10))

plot_tree(
    dt,
    feature_names=X.columns,
    class_names=["No Disease", "Disease"],
    filled=True
)

plt.tight_layout()
plt.savefig("decision_tree.png", dpi=300, bbox_inches="tight")
plt.close()


# -----------------------------
# Random Forest
# -----------------------------

rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf.fit(X_train, y_train)

y_pred_rf = rf.predict(X_test)

rf_accuracy = accuracy_score(
    y_test,
    y_pred_rf
)

print("\nRandom Forest Accuracy:")
print(rf_accuracy)


# -----------------------------
# Compare Models
# -----------------------------

print("\nDecision Tree Accuracy :", dt_accuracy)
print("Random Forest Accuracy :", rf_accuracy)


# -----------------------------
# Feature Importance
# -----------------------------

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nFeature Importance:")
print(importance)


plt.figure(figsize=(10, 6))

plt.barh(
    importance["Feature"],
    importance["Importance"]
)

plt.title("Random Forest Feature Importance")
plt.xlabel("Importance Score")
plt.tight_layout()
plt.savefig("random_forest_feature_importance.png", dpi=300, bbox_inches="tight")
plt.close()


# -----------------------------
# Cross Validation
# -----------------------------

scores = cross_val_score(
    rf,
    X,
    y,
    cv=5
)

print("\nCross Validation Scores:")
print(scores)

print("\nAverage CV Accuracy:")
print(scores.mean())


# -----------------------------
# Classification Report
# -----------------------------

print("\nClassification Report")
print(
    classification_report(
        y_test,
        y_pred_rf
    )
)