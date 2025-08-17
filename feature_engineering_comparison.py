# ======================================================
# Feature Engineering Impact Comparison
# เปรียบเทียบผลกระทบของ Feature Engineering
# ======================================================

import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report
import warnings
warnings.filterwarnings('ignore')

print("📊 เปรียบเทียบผลกระทบของ Feature Engineering")
print("="*70)

# โหลดผลลัพธ์จากโมเดลที่มี Feature Engineering
print("📂 โหลดผลลัพธ์โมเดลที่มี Feature Engineering...")

try:
    with open('models/with_features/logistic_regression_model.pkl', 'rb') as f:
        lr_with_fe = pickle.load(f)
    print("✅ Logistic Regression (มี FE) โหลดแล้ว")
except:
    print("❌ ไม่พบไฟล์ logistic_regression_model.pkl")
    lr_with_fe = None

try:
    with open('models/with_features/svm_model.pkl', 'rb') as f:
        svm_with_fe = pickle.load(f)
    print("✅ SVM (มี FE) โหลดแล้ว")
except:
    print("❌ ไม่พบไฟล์ svm_model.pkl")
    svm_with_fe = None

try:
    with open('models/with_features/lightgbm_model.pkl', 'rb') as f:
        lgb_with_fe = pickle.load(f)
    print("✅ LightGBM (มี FE) โหลดแล้ว")
except:
    print("❌ ไม่พบไฟล์ lightgbm_model.pkl")
    lgb_with_fe = None

# โหลดผลลัพธ์จากโมเดลที่ไม่มี Feature Engineering
print("\n📂 โหลดผลลัพธ์โมเดลที่ไม่มี Feature Engineering...")

try:
    with open('models/without_features/logistic_regression_model_no_features.pkl', 'rb') as f:
        lr_no_fe = pickle.load(f)
    print("✅ Logistic Regression (ไม่มี FE) โหลดแล้ว")
except:
    print("❌ ไม่พบไฟล์ logistic_regression_model_no_features.pkl")
    lr_no_fe = None

try:
    with open('models/without_features/svm_model_no_features.pkl', 'rb') as f:
        svm_no_fe = pickle.load(f)
    print("✅ SVM (ไม่มี FE) โหลดแล้ว")
except:
    print("❌ ไม่พบไฟล์ svm_model_no_features.pkl")
    svm_no_fe = None

try:
    with open('models/without_features/lightgbm_model_no_features.pkl', 'rb') as f:
        lgb_no_fe = pickle.load(f)
    print("✅ LightGBM (ไม่มี FE) โหลดแล้ว")
except:
    print("❌ ไม่พบไฟล์ lightgbm_model_no_features.pkl")
    lgb_no_fe = None

print("\n" + "="*70)

# สร้างตารางเปรียบเทียบ
print("📊 ตารางเปรียบเทียบประสิทธิภาพ:")

# ข้อมูลจากผลลัพธ์ที่รันได้
results_data = {
    'Model': ['Logistic Regression', 'SVM', 'LightGBM'],
    'With_FE_Accuracy': [None, None, None],
    'Without_FE_Accuracy': [0.6795, 0.7763, 0.7533],
    'With_FE_AUC': [None, None, None],
    'Without_FE_AUC': [0.7084, 0.7532, 0.7769],
    'With_FE_F1': [None, None, None],
    'Without_FE_F1': [0.4612, 0.5251, 0.5275],
    'With_FE_Features': [None, None, None],
    'Without_FE_Features': [23, 23, 23]
}

# เติมข้อมูลจากโมเดลที่มี FE (ถ้ามี)
if lr_with_fe:
    results_data['With_FE_Accuracy'][0] = lr_with_fe.get('test_accuracy', 'N/A')
    results_data['With_FE_AUC'][0] = lr_with_fe.get('test_auc', 'N/A')
    # คำนวณ F1 จาก classification report
    if 'classification_report' in lr_with_fe:
        results_data['With_FE_F1'][0] = lr_with_fe['classification_report']['1']['f1-score']
    results_data['With_FE_Features'][0] = 26  # มี engineered features

if svm_with_fe:
    results_data['With_FE_Accuracy'][1] = svm_with_fe.get('test_accuracy', 'N/A')
    results_data['With_FE_AUC'][1] = svm_with_fe.get('test_auc', 'N/A')
    if 'classification_report' in svm_with_fe:
        results_data['With_FE_F1'][1] = svm_with_fe['classification_report']['1']['f1-score']
    results_data['With_FE_Features'][1] = 26

if lgb_with_fe:
    results_data['With_FE_Accuracy'][2] = lgb_with_fe.get('test_accuracy', 'N/A')
    results_data['With_FE_AUC'][2] = lgb_with_fe.get('test_auc', 'N/A')
    if 'classification_report' in lgb_with_fe:
        results_data['With_FE_F1'][2] = lgb_with_fe['classification_report']['1']['f1-score']
    results_data['With_FE_Features'][2] = 26

# สร้าง DataFrame
comparison_df = pd.DataFrame(results_data)

print("\n🎯 ผลการเปรียบเทียบ:")
print("="*70)

for i, model in enumerate(comparison_df['Model']):
    print(f"\n📈 {model}:")
    print(f"  Features:")
    print(f"    มี Feature Engineering: {comparison_df['With_FE_Features'][i]} คอลัมน์")
    print(f"    ไม่มี Feature Engineering: {comparison_df['Without_FE_Features'][i]} คอลัมน์")
    
    print(f"  Accuracy:")
    with_fe_acc = comparison_df['With_FE_Accuracy'][i]
    without_fe_acc = comparison_df['Without_FE_Accuracy'][i]
    print(f"    มี FE: {with_fe_acc:.4f}" if with_fe_acc is not None else "    มี FE: N/A")
    print(f"    ไม่มี FE: {without_fe_acc:.4f}")
    
    if with_fe_acc is not None:
        improvement_acc = with_fe_acc - without_fe_acc
        print(f"    การปรับปรุง: {improvement_acc:+.4f} ({improvement_acc/without_fe_acc*100:+.2f}%)")
    
    print(f"  AUC-ROC:")
    with_fe_auc = comparison_df['With_FE_AUC'][i]
    without_fe_auc = comparison_df['Without_FE_AUC'][i]
    print(f"    มี FE: {with_fe_auc:.4f}" if with_fe_auc is not None else "    มี FE: N/A")
    print(f"    ไม่มี FE: {without_fe_auc:.4f}")
    
    if with_fe_auc is not None:
        improvement_auc = with_fe_auc - without_fe_auc
        print(f"    การปรับปรุง: {improvement_auc:+.4f} ({improvement_auc/without_fe_auc*100:+.2f}%)")
    
    print(f"  F1-Score:")
    with_fe_f1 = comparison_df['With_FE_F1'][i]
    without_fe_f1 = comparison_df['Without_FE_F1'][i]
    print(f"    มี FE: {with_fe_f1:.4f}" if with_fe_f1 is not None else "    มี FE: N/A")
    print(f"    ไม่มี FE: {without_fe_f1:.4f}")
    
    if with_fe_f1 is not None:
        improvement_f1 = with_fe_f1 - without_fe_f1
        print(f"    การปรับปรุง: {improvement_f1:+.4f} ({improvement_f1/without_fe_f1*100:+.2f}%)")

print("\n" + "="*70)

# สรุปผลลัพธ์จากที่รันได้
print("📋 สรุปผลลัพธ์โมเดลแบบไม่มี Feature Engineering:")
print("="*70)

models_summary = [
    {
        'name': 'Logistic Regression',
        'accuracy': 0.6795,
        'auc': 0.7084,
        'f1': 0.4612,
        'precision': 0.3671,
        'recall': 0.6202
    },
    {
        'name': 'SVM',
        'accuracy': 0.7763,
        'auc': 0.7532,
        'f1': 0.5251,
        'precision': 0.4950,
        'recall': 0.5592
    },
    {
        'name': 'LightGBM',
        'accuracy': 0.7533,
        'auc': 0.7769,
        'f1': 0.5275,
        'precision': 0.4576,
        'recall': 0.6225
    }
]

print("\n🏆 อันดับประสิทธิภาพ (ไม่มี Feature Engineering):")

# เรียงตาม AUC
sorted_by_auc = sorted(models_summary, key=lambda x: x['auc'], reverse=True)
print("\n📈 อันดับตาม AUC-ROC:")
for i, model in enumerate(sorted_by_auc, 1):
    print(f"{i}. {model['name']:<20} | AUC: {model['auc']:.4f}")

# เรียงตาม Accuracy
sorted_by_acc = sorted(models_summary, key=lambda x: x['accuracy'], reverse=True)
print("\n🎯 อันดับตาม Accuracy:")
for i, model in enumerate(sorted_by_acc, 1):
    print(f"{i}. {model['name']:<20} | Accuracy: {model['accuracy']:.4f} ({model['accuracy']*100:.2f}%)")

# เรียงตาม F1-Score
sorted_by_f1 = sorted(models_summary, key=lambda x: x['f1'], reverse=True)
print("\n⚖️ อันดับตาม F1-Score:")
for i, model in enumerate(sorted_by_f1, 1):
    print(f"{i}. {model['name']:<20} | F1: {model['f1']:.4f}")

print("\n" + "="*70)

# Feature Importance Analysis
print("⭐ การวิเคราะห์ Feature Importance (ไม่มี Feature Engineering):")
print("="*70)

print("\n🔍 Top Features จาก LightGBM (ไม่มี FE):")
top_features_no_fe = [
    ('BILL_AMT1', 195),
    ('PAY_AMT3', 174),
    ('PAY_AMT1', 159),
    ('LIMIT_BAL', 159),
    ('AGE', 154),
    ('PAY_AMT2', 150),
    ('PAY_AMT6', 121),
    ('BILL_AMT6', 117),
    ('PAY_AMT5', 115),
    ('BILL_AMT2', 114)
]

for i, (feature, importance) in enumerate(top_features_no_fe, 1):
    print(f"{i:2}. {feature:<15} | Importance: {importance}")

print("\n🔍 Top Features จาก Logistic Regression (ไม่มี FE):")
top_features_lr_no_fe = [
    ('PAY_0', 0.5903, 'เพิ่มความเสี่ยง'),
    ('BILL_AMT1', -0.2853, 'ลดความเสี่ยง'),
    ('PAY_AMT1', -0.1843, 'ลดความเสี่ยง'),
    ('PAY_AMT2', -0.1612, 'ลดความเสี่ยง'),
    ('LIMIT_BAL', -0.1369, 'ลดความเสี่ยง'),
    ('PAY_2', 0.1010, 'เพิ่มความเสี่ยง'),
    ('PAY_3', 0.0909, 'เพิ่มความเสี่ยง'),
    ('EDUCATION', -0.0887, 'ลดความเสี่ยง'),
    ('MARRIAGE', -0.0809, 'ลดความเสี่ยง'),
    ('AGE', 0.0761, 'เพิ่มความเสี่ยง')
]

for i, (feature, coef, direction) in enumerate(top_features_lr_no_fe, 1):
    print(f"{i:2}. {feature:<15} | Coef: {coef:8.4f} | {direction}")

print("\n" + "="*70)
print("🎉 การเปรียบเทียบเสร็จสิ้น!")

# บันทึกผลลัพธ์
comparison_results = {
    'summary': models_summary,
    'comparison_data': results_data,
    'top_features_lgb_no_fe': top_features_no_fe,
    'top_features_lr_no_fe': top_features_lr_no_fe
}

with open('results/feature_engineering_comparison_results.pkl', 'wb') as f:
    pickle.dump(comparison_results, f)

print(f"\n💾 บันทึกผลการเปรียบเทียบแล้ว: results/feature_engineering_comparison_results.pkl")
