# 1_train_models.py
import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib
import json
import matplotlib.pyplot as plt
import seaborn as sns

DATA_PATH = "data_processed/train_ready.csv"
OUT = "results"
os.makedirs(OUT, exist_ok=True)

df = pd.read_csv(DATA_PATH)
X = df.drop(columns=['target']).values
y = df['target'].values

# split
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.2, random_state=42)

models = {
    "logreg": Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000))]),
    "knn": Pipeline([("scaler", StandardScaler()), ("clf", KNeighborsClassifier())]),
    "dt": Pipeline([("scaler", StandardScaler()), ("clf", DecisionTreeClassifier(random_state=42))]),
    # ensemble for best accuracy
    "rf": Pipeline([("scaler", StandardScaler()), ("clf", RandomForestClassifier(n_estimators=100, random_state=42))]),
}

# param grids (quick defaults, you can expand)
param_grids = {
    "logreg": {"clf__C":[0.01,0.1,1,10]},
    "knn": {"clf__n_neighbors":[3,5,7]},
    "dt": {"clf__max_depth":[None,5,10]},
    "rf": {"clf__n_estimators":[50,100], "clf__max_depth":[None,10,20]}
}

summary = {}

for name, pipeline in models.items():
    print("Training:", name)
    grid = GridSearchCV(pipeline, param_grids[name], cv=5, scoring='accuracy', n_jobs=-1)
    grid.fit(X_train, y_train)
    best = grid.best_estimator_
    y_pred = best.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    cr = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)
    print(name, "best params:", grid.best_params_, "acc:", acc)
    # save pipeline
    joblib.dump(best, os.path.join(OUT, f"{name}_pipeline.joblib"))
    # save confusion matrix plot
    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f"{name} Confusion Matrix (acc={acc:.3f})")
    plt.savefig(os.path.join(OUT, f"{name}_confusion.png"))
    plt.close()
    summary[name] = {
        "best_params": grid.best_params_,
        "accuracy": float(acc),
        "report": cr
    }

# save summary json and csv
with open(os.path.join(OUT, "metrics_summary.json"), "w") as f:
    json.dump(summary, f, indent=2)

pd.DataFrame({k: {"accuracy": v["accuracy"]} for k,v in summary.items()}).T.to_csv(os.path.join(OUT, "metrics_summary.csv"))

print("Training complete. Models and plots saved in:", OUT)
