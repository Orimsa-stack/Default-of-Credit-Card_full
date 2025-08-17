# ======================================================
# Credit Default Prediction - LightGBM Model (No Feature Engineering)
# ขั้นตอนที่ 5: สร้างโมเดล LightGBM (ไม่มี Feature Engineering)
# ======================================================

import pandas as pd
import numpy as np
import pickle
import lightgbm as lgb
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, 
    roc_curve, precision_recall_curve, accuracy_score
)
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

print("🤖 เริ่มต้นการสร้างโมเดล LightGBM (ไม่มี Feature Engineering)...")

# โหลดข้อมูลที่เตรียมแล้ว (ไม่มี engineered features)
print("📂 โหลดข้อมูลที่เตรียมแล้ว...")
with open('data/processed_data_no_features.pkl', 'rb') as f:
    data = pickle.load(f)

X_train = data['X_train']
X_test = data['X_test']
y_train = data['y_train']
y_test = data['y_test']

print(f"✅ โหลดข้อมูลสำเร็จ!")
print(f"Training set: {X_train.shape[0]:,} แถว, {X_train.shape[1]} features (ไม่มี engineered features)")
print(f"Test set: {X_test.shape[0]:,} แถว")

print("="*60)

# สร้างโมเดล LightGBM
print("🏗️ สร้างโมเดล LightGBM...")

# กำหนดพารามิเตอร์ของ LightGBM
lgb_params = {
    'objective': 'binary',
    'metric': 'auc',
    'is_unbalance': True  # จัดการ class imbalance
}

lgb_train = lgb.Dataset(X_train, y_train)
lgb_eval = lgb.Dataset(X_test, y_test, reference=lgb_train)

print("🎯 กำลังฝึกโมเดล...")

# ฝึกโมเดล
lgbm_model = lgb.train(
    lgb_params,
    lgb_train,
    num_boost_round=1000,
    valid_sets=[lgb_train, lgb_eval],
    callbacks=[lgb.early_stopping(stopping_rounds=100), lgb.log_evaluation(period=100)]
)

print("✅ ฝึกโมเดลเสร็จแล้ว!")

print("="*60)

# ทำนายผล
print("🔮 ทำนายผล...")

# ทำนาย
y_train_pred_proba = lgbm_model.predict(X_train)
y_test_pred_proba = lgbm_model.predict(X_test)

# ตัดสิน Threshold
threshold = 0.5
y_train_pred = (y_train_pred_proba >= threshold).astype(int)
y_test_pred = (y_test_pred_proba >= threshold).astype(int)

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
importance = lgbm_model.feature_importance()
feature_importance = pd.DataFrame({
    'feature': data['feature_names'],
    'importance': importance
}).sort_values('importance', ascending=False)

print("\nTop 10 Features ที่มีผลต่อการทำนายมากที่สุด (ไม่มี engineered features):")
for i, (_, row) in enumerate(feature_importance.head(10).iterrows(), 1):
    print(f"{i:2}. {row['feature']:<20} | Importance: {row['importance']}")

print("="*60)

# บันทึกโมเดล
print("💾 บันทึกโมเดล...")
model_results = {
    'model': lgbm_model,
    'model_name': 'LightGBM (No Feature Engineering)',
    'train_accuracy': train_accuracy,
    'test_accuracy': test_accuracy,
    'train_auc': train_auc,
    'test_auc': test_auc,
    'feature_importance': feature_importance,
    'confusion_matrix': cm,
    'classification_report': classification_report(y_test, y_test_pred, output_dict=True),
    'predictions': {
        'y_test_pred': y_test_pred,
        'y_test_pred_proba': y_test_pred_proba
    }
}

with open('models/without_features/lightgbm_model_no_features.pkl', 'wb') as f:
    pickle.dump(model_results, f)

print("✅ บันทึกโมเดลเสร็จแล้ว (ไฟล์: models/without_features/lightgbm_model_no_features.pkl)")

print("="*60)
print("🎉 การสร้างโมเดล LightGBM (ไม่มี Feature Engineering) เสร็จสิ้น!")
print("\n📊 สรุปผลการทำงาน:")
print(f"✅ Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
print(f"✅ Test AUC-ROC: {test_auc:.4f}")
print(f"✅ F1-Score: {f1:.4f}")
print(f"✅ Features: {X_train.shape[1]} คอลัมน์ (ไม่มี engineered features)")
print("\n🎉 โมเดลทั้งหมดแบบไม่มี Feature Engineering สำเร็จเรียบร้อยแล้ว!")
