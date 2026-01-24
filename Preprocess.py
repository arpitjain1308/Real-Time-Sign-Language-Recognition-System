# 0_preprocess.py
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib
import os

CSV_PATH = "Indian Sign Language Gesture Landmarks.csv"
OUT_DIR = "data_processed"
os.makedirs(OUT_DIR, exist_ok=True)

df = pd.read_csv(CSV_PATH)
print("Raw shape:", df.shape)
print("Columns count:", len(df.columns))

# NOTE: your header includes 'target' and 'uses_two_hands' + left_... right_... coords.
# We create a single flat numeric feature vector that keeps the original column order
# except 'target' and 'uses_two_hands' removed from features.

# 1) Drop rows with missing target
df = df.dropna(subset=['target']).reset_index(drop=True)

# 2) If there are NaNs in numeric features, fill with column median
num_cols = [c for c in df.columns if c not in ['target']]
df[num_cols] = df[num_cols].fillna(df[num_cols].median())

# 3) Save raw processed CSV
processed_csv = os.path.join(OUT_DIR, "processed_raw.csv")
df.to_csv(processed_csv, index=False)
print("Saved processed_raw.csv:", processed_csv)

# 4) Encode target labels
le = LabelEncoder()
df['target_enc'] = le.fit_transform(df['target'].astype(str))
joblib.dump(le, os.path.join(OUT_DIR, "label_encoder.joblib"))
print("Label classes:", list(le.classes_))

# 5) Build X and y (features defined as all columns except target and target_enc)
feature_cols = [c for c in df.columns if c not in ['target', 'target_enc']]
X = df[feature_cols].values
y = df['target_enc'].values

# 6) Fit scaler on full dataset (we will save scaler, pipelines will re-fit on training set separately)
scaler = StandardScaler()
scaler.fit(X)
joblib.dump(scaler, os.path.join(OUT_DIR, "scaler.joblib"))
print("Saved scaler at:", os.path.join(OUT_DIR, "scaler.joblib"))

# 7) Save X,y in CSV for training convenience
train_csv = os.path.join(OUT_DIR, "train_ready.csv")
pd.DataFrame(X, columns=feature_cols).assign(target=y).to_csv(train_csv, index=False)
print("Saved train_ready.csv:", train_csv)

# Print feature count
print("Feature count:", X.shape[1])
