# ======================================================
# Credit Default Prediction - Logistic Regression Model (No Feature Engineering)
# ขั้นตอนที่ 3: สร้างโมเดล Logistic Regression (ไม่มี Feature Engineering)
# ======================================================

import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, 
    roc_curve, precision_recall_curve, accuracy_score
)
from sklearn.model_selection import cross_val_score
import warnings
warnings.filterwarnings('ignore')

# ตั้งค่าภาษาไทยสำหรับ matplotlib
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.style.use('default')

print("🤖 เริ่มต้นการสร้างโมเดล Logistic Regression (ไม่มี Feature Engineering)...")

# โหลดข้อมูลที่เตรียมแล้ว (ไม่มี engineered features)
print("📂 โหลดข้อมูลที่เตรียมแล้ว...")
with open('data/processed_data_no_features.pkl', 'rb') as f:
    data = pickle.load(f)

X_train = data['X_train']
X_test = data['X_test']
y_train = data['y_train']
y_test = data['y_test']
X_train_scaled = data['X_train_scaled']
X_test_scaled = data['X_test_scaled']
feature_names = data['feature_names']

print(f"✅ โหลดข้อมูลสำเร็จ!")
print(f"Training set: {X_train.shape[0]:,} แถว, {X_train.shape[1]} features (ไม่มี engineered features)")
print(f"Test set: {X_test.shape[0]:,} แถว")

print("="*60)

# สร้างโมเดล Logistic Regression
print("🏗️ สร้างโมเดล Logistic Regression...")

# ใช้ class_weight='balanced' เพื่อจัดการ imbalanced data
lr_model = LogisticRegression(
    random_state=42,
    class_weight='balanced',  # จัดการ class imbalance
    max_iter=1000
)

# ฝึกโมเดล
print("🎯 กำลังฝึกโมเดล...")
lr_model.fit(X_train_scaled, y_train)
print("✅ ฝึกโมเดลเสร็จแล้ว!")

print("="*60)

# ทำนายผล
print("🔮 ทำนายผล...")
y_train_pred = lr_model.predict(X_train_scaled)
y_test_pred = lr_model.predict(X_test_scaled)
y_train_pred_proba = lr_model.predict_proba(X_train_scaled)[:, 1]
y_test_pred_proba = lr_model.predict_proba(X_test_scaled)[:, 1]

print("✅ ทำนายเสร็จแล้ว!")

print("="*60)

# ประเมินผลโมเดล
print("📊 ประเมินผลโมเดล:")

# Accuracy
train_accuracy = accuracy_score(y_train, y_train_pred)
test_accuracy = accuracy_score(y_test, y_test_pred)

print(f"\n🎯 Accuracy:")
print(f"Training Accuracy: {train_accuracy:.4f} ({train_accuracy*100:.2f}%)")
print(f"Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")

# AUC-ROC
train_auc = roc_auc_score(y_train, y_train_pred_proba)
test_auc = roc_auc_score(y_test, y_test_pred_proba)

print(f"\n📈 AUC-ROC Score:")
print(f"Training AUC: {train_auc:.4f}")
print(f"Test AUC: {test_auc:.4f}")

# Classification Report
print(f"\n📋 Classification Report (Test Set):")
print(classification_report(y_test, y_test_pred, 
                          target_names=['ไม่ผิดนัด', 'ผิดนัด']))

print("="*60)

# Confusion Matrix
print("🔍 Confusion Matrix:")
cm = confusion_matrix(y_test, y_test_pred)
print("\nConfusion Matrix (Test Set):")
print(f"                 Predicted")
print(f"              ไม่ผิดนัด  ผิดนัด")
print(f"Actual ไม่ผิดนัด    {cm[0,0]:,}    {cm[0,1]:,}")
print(f"       ผิดนัด      {cm[1,0]:,}    {cm[1,1]:,}")

# คำนวณ metrics เพิ่มเติม
tn, fp, fn, tp = cm.ravel()
precision = tp / (tp + fp) if (tp + fp) > 0 else 0
recall = tp / (tp + fn) if (tp + fn) > 0 else 0
specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

print(f"\n📊 Additional Metrics:")
print(f"Precision (ความแม่นยำ): {precision:.4f}")
print(f"Recall (ความครอบคลุม): {recall:.4f}")
print(f"Specificity: {specificity:.4f}")
print(f"F1-Score: {f1:.4f}")

print("="*60)

# Feature Importance
print("⭐ Feature Importance (Top 10) - Original Features Only:")
feature_importance = pd.DataFrame({
    'feature': feature_names,
    'coefficient': lr_model.coef_[0],
    'abs_coefficient': np.abs(lr_model.coef_[0])
}).sort_values('abs_coefficient', ascending=False)

print("\nTop 10 Features ที่มีผลต่อการทำนายมากที่สุด (ไม่มี engineered features):")
for i, (_, row) in enumerate(feature_importance.head(10).iterrows(), 1):
    direction = "เพิ่มความเสี่ยง" if row['coefficient'] > 0 else "ลดความเสี่ยง"
    print(f"{i:2}. {row['feature']:<20} | Coef: {row['coefficient']:8.4f} | {direction}")

print("="*60)

# Cross-validation
print("🔄 Cross-Validation (5-Fold):")
cv_scores = cross_val_score(lr_model, X_train_scaled, y_train, cv=5, scoring='roc_auc')
print(f"CV AUC Scores: {cv_scores}")
print(f"Mean CV AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

print("="*60)

# บันทึกโมเดล
print("💾 บันทึกโมเดล...")
model_results = {
    'model': lr_model,
    'model_name': 'Logistic Regression (No Feature Engineering)',
    'train_accuracy': train_accuracy,
    'test_accuracy': test_accuracy,
    'train_auc': train_auc,
    'test_auc': test_auc,
    'feature_importance': feature_importance,
    'cv_scores': cv_scores,
    'confusion_matrix': cm,
    'classification_report': classification_report(y_test, y_test_pred, output_dict=True),
    'predictions': {
        'y_test_pred': y_test_pred,
        'y_test_pred_proba': y_test_pred_proba
    }
}

with open('models/without_features/logistic_regression_model_no_features.pkl', 'wb') as f:
    pickle.dump(model_results, f)

print("✅ บันทึกโมเดลเสร็จแล้ว (ไฟล์: models/without_features/logistic_regression_model_no_features.pkl)")

print("="*60)
print("🎉 การสร้างโมเดล Logistic Regression (ไม่มี Feature Engineering) เสร็จสิ้น!")
print("\n📊 สรุปผลการทำงาน:")
print(f"✅ Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
print(f"✅ Test AUC-ROC: {test_auc:.4f}")
print(f"✅ F1-Score: {f1:.4f}")
print(f"✅ Cross-validation AUC: {cv_scores.mean():.4f}")
print(f"✅ Features: {X_train.shape[1]} คอลัมน์ (ไม่มี engineered features)")
print("\n🚀 พร้อมสำหรับการสร้างโมเดลตัวถัดไป (SVM)!")
