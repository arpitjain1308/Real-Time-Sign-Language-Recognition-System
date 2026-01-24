📦 Real-Time Sign Language Recognition using Predictive Analytics

This project implements a real-time multi-model sign language recognition system using hand landmark data. The goal is to compare different supervised machine learning models on the same dataset and evaluate their predictive performance both offline and in real time.

Unlike traditional student projects which stop at dataset → model → accuracy, this system goes further by running four models simultaneously in real-time, allowing direct comparison of predictions and confidence on the same live input.

🧠 Project Objective

Build a predictive analytics system that recognizes static sign language gestures (A–Z) using hand landmark data and compares multiple machine learning models for performance evaluation and real-time deployment.

🎯 Key Features

✔ Predictive analytics on structured landmark features
✔ Real-time webcam-based sign recognition
✔ Four models running simultaneously
✔ Live accuracy & confidence comparison
✔ Zero deep learning requirement for inference
✔ Suitable for academic & research demonstrations

🧩 Models Used

Three models from syllabus:

Logistic Regression

K-Nearest Neighbors (KNN)

Support Vector Machine (SVM) ← Best performer

One external model for performance benchmarking:

Random Forest

📊 Dataset

Dataset stores MediaPipe hand landmarks:

26 classes → A–Z

Encoded as 0–25

21 landmarks per hand

Each landmark: (x, y, z)

Feature: uses_two_hands included for robustness

Example row:

target, uses_two_hands, left_hand_0_x, left_hand_0_y, ..., right_hand_20_z


Dataset shape after preprocessing:

N samples × 127 features

🛠 System Workflow

Real-time pipeline:

Webcam frame →
MediaPipe Hands →
Landmark extraction →
Feature scaling →
Model prediction →
Live display


Each of the 4 models receives the same feature vector for fair comparison.

🏁 Installation
git clone <your_repo_url>
cd <project_folder>
pip install -r requirements.txt

🚀 Training the Models

Train models individually:

python train_svm.py
python train_knn.py
python train_logreg.py
python train_rf.py


Each script saves its model and scaler:

svm_model.joblib
svm_scaler.joblib
...

🎥 Real-Time Multi-Model Demo

Run all 4 models live:

python realtime_four_models.py


You will see a 2×2 grid:

┌─────────────┬─────────────┐
│    SVM      │    KNN      │
│ Prediction: │ Prediction: │
└─────────────┴─────────────┘
┌─────────────┬─────────────┐
│ LogisticReg │ RandomForest│
└─────────────┴─────────────┘


Each panel shows:

✔ Predicted letter (A–Z)
✔ Top confidence (if supported)
✔ Hand landmarks overlay

📈 Results

Performance based on test split:

Model	Accuracy	Notes
SVM (RBF)	~99%	Best performer
KNN	~96–98%	Instance-based
Logistic Regression	~95%	Baseline linear
Random Forest	~97–99%	Ensemble approach
🎯 Why It’s Unique

This project demonstrates:

Model performance in real-world conditions

Direct behavior comparison

Predictive analytics applied to computer vision

Deployment mindset instead of notebook-only ML

This is the difference between research and application.

📚 Viva-Friendly Explanations

Task Type: Multi-class classification

Learning Type: Supervised learning

Features: Numerical landmark vectors

Prediction: Letter output (A–Z)

Scaling: Required for SVM & KNN

Why Landmarks: Lower dimensional, structured, real-time friendly

🧩 Tech Stack

Python

MediaPipe Hands

OpenCV

scikit-learn

NumPy / pandas

joblib

🚀 Future Scope

Add dynamic gesture recognition (words)

Use CNN/RNN for sequence modeling

Web/mobile deployment

Sign sentence formation with NLP

🏷 License

MIT License (optional)

🙋‍♂️ Author

Arpit Jain

If publishing publicly, add:

Open for collaboration & research discussions in ML/CV.
