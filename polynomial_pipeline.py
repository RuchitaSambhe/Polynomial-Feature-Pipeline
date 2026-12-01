# Import Required Libraries

import numpy as np

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, cross_val_score

from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import accuracy_score, classification_report


# Step 1: Load Dataset

wine = load_wine()

X = wine.data
y = wine.target

print("Dataset Loaded Successfully!")
print("Original Features:", X.shape[1])


# Step 2: Split Dataset

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# Step 3: Create Baseline Pipeline

baseline_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('classifier', LogisticRegression(max_iter=5000))
])


# Step 4: Train Baseline Model

baseline_pipeline.fit(X_train, y_train)

baseline_predictions = baseline_pipeline.predict(X_test)

baseline_accuracy = accuracy_score(
    y_test, baseline_predictions
)


# Step 5: Create Polynomial Feature Pipeline

polynomial_pipeline = Pipeline([
    ('polynomial', PolynomialFeatures(degree=2, include_bias=False)),
    ('scaler', StandardScaler()),
    ('classifier', LogisticRegression(max_iter=5000))
])


# Step 6: Train Polynomial Model

polynomial_pipeline.fit(X_train, y_train)

polynomial_predictions = polynomial_pipeline.predict(X_test)

polynomial_accuracy = accuracy_score(
    y_test, polynomial_predictions
)


# Step 7: Cross Validation

baseline_cv = cross_val_score(
    baseline_pipeline, X_train, y_train, cv=5
)

polynomial_cv = cross_val_score(
    polynomial_pipeline, X_train, y_train, cv=5
)


# Step 8: Display Results

print("\n========== MODEL COMPARISON ==========")

print("\nBaseline Model Accuracy:",
      round(baseline_accuracy * 100, 2), "%")

print("Polynomial Model Accuracy:",
      round(polynomial_accuracy * 100, 2), "%")

print("\nBaseline Cross Validation:",
      round(baseline_cv.mean() * 100, 2), "%")

print("Polynomial Cross Validation:",
      round(polynomial_cv.mean() * 100, 2), "%")


# Step 9: Evaluate Improvement

improvement = (
    polynomial_accuracy - baseline_accuracy
) * 100

print("\n========== FINAL RESULT ==========")

print("Accuracy Improvement:",
      round(improvement, 2), "%")

if improvement > 0:
    print("Polynomial Features Improved Model Performance!")
elif improvement < 0:
    print("Polynomial Features Reduced Model Performance.")
else:
    print("Both Models Have Equal Accuracy.")


# Step 10: Classification Report

print("\nPolynomial Model Classification Report:")

print(classification_report(
    y_test,
    polynomial_predictions,
    target_names=wine.target_names
))
