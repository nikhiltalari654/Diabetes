# Generated from: Train.ipynb
# Converted at: 2026-12-22T11:29:50.067Z
# Next step (optional): refactor into modules & generate tests with RunCell
# Quick start: pip install runcell

import pandas as pd

import pickle

import sklearn

from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


diabetes = pd.read_csv("diabetes.csv")

# Replace invalid zeros with median

cols_to_fix = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']

for col in cols_to_fix:
    diabetes[col] = diabetes[col].replace(0, diabetes[col].median())



# Features & target
X = diabetes.drop("Outcome", axis=1)
y = diabetes["Outcome"]


# Pipeline
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", GaussianNB())
])



X_train, X_test, y_train, y_test = train_test_split( X, y, test_size=0.2, random_state=42, stratify=y)


pipeline.fit(X_train, y_train)

print("Train Accuracy:", pipeline.score(X_train, y_train))
print("Test Accuracy:", pipeline.score(X_test, y_test))



with open("diabetes_pipeline.pkl", "wb") as f:
    pickle.dump(pipeline, f)

print(" Model trained & saved successfully")