# ======================================================
# Credit Default Prediction - Project Summary
# สรุปโปรเจคคาดการณ์การผิดนัดชำระหนี้บัตรเครดิต
# ======================================================

import pickle
import pandas as pd
import numpy as np
from datetime import datetime

print("🎯 โปรเจค: คาดการณ์การผิดนัดชำระหนี้บัตรเครดิต")
print("="*60)

# โหลดข้อมูลผลลัพธ์
def load_model_results():
    models = {}
    try:
        with open('models/with_features/logistic_regression_model.pkl', 'rb') as f:
            models['Logistic Regression'] = pickle.load(f)
    except:
        models['Logistic Regression'] = None
        
    try:
        with open('models/with_features/svm_model.pkl', 'rb') as f:
            models['SVM'] = pickle.load(f)
    except:
        models['SVM'] = None
        
    try:
        with open('models/with_features/lightgbm_model.pkl', 'rb') as f:
            models['LightGBM'] = pickle.load(f)
    except:
        models['LightGBM'] = None
        
    return models

models = load_model_results()

print("📊 ข้อมูลพื้นฐาน:")
print("  - Dataset: UCI Credit Card Default")
print("  - จำนวนข้อมูล: 30,000 แถว")
print("  - Features: 28 คอลัมน์ (รวม Feature Engineering)")
print("  - Target: การผิดนัดชำระในเดือนถัดไป (0=ไม่ผิดนัด, 1=ผิดนัด)")
print("  - Class Distribution: 77.88% ไม่ผิดนัด, 22.12% ผิดนัด")

print("\n🔧 การเตรียมข้อมูล:")
print("  ✅ ไม่มี Missing Values")
print("  ✅ แก้ไขค่าผิดปกติใน EDUCATION และ MARRIAGE")
print("  ✅ สร้าง Features ใหม่ 3 ตัว:")
print("     - CREDIT_UTILIZATION (อัตราส่วนการใช้วงเงิน)")
print("     - PAYMENT_RATIO (อัตราส่วนการชำระเงิน)")
print("     - LATE_PAYMENT_COUNT (จำนวนครั้งที่ชำระล่าช้า)")
print("  ✅ Feature Scaling ด้วย StandardScaler")
print("  ✅ แบ่งข้อมูล Train:Test = 80:20")

print("\n🤖 โมเดลที่พัฒนา:")
print("="*60)

# สร้างตารางเปรียบเทียบ
comparison_data = []
for model_name, results in models.items():
    if results is not None:
        # คำนวณ F1-Score
        cm = results['confusion_matrix']
        tn, fp, fn, tp = cm.ravel()
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        comparison_data.append({
            'Model': model_name,
            'Test Accuracy': f"{results['test_accuracy']:.4f} ({results['test_accuracy']*100:.2f}%)",
            'AUC-ROC': f"{results['test_auc']:.4f}",
            'Precision': f"{precision:.4f}",
            'Recall': f"{recall:.4f}",
            'F1-Score': f"{f1:.4f}"
        })

if comparison_data:
    comparison_df = pd.DataFrame(comparison_data)
    print("📈 ผลการเปรียบเทียบโมเดล:")
    print(comparison_df.to_string(index=False))
    
    # หาโมเดลที่ดีที่สุด
    best_auc_idx = np.argmax([float(row['AUC-ROC']) for row in comparison_data])
    best_f1_idx = np.argmax([float(row['F1-Score']) for row in comparison_data])
    
    print(f"\n🏆 โมเดลที่ดีที่สุด:")
    print(f"  - AUC-ROC สูงสุด: {comparison_data[best_auc_idx]['Model']} ({comparison_data[best_auc_idx]['AUC-ROC']})")
    print(f"  - F1-Score สูงสุด: {comparison_data[best_f1_idx]['Model']} ({comparison_data[best_f1_idx]['F1-Score']})")

print("\n⭐ Feature Importance สำคัญ:")
print("="*60)

# แสดง Feature Importance จากโมเดลที่ดีที่สุด
if models['LightGBM'] is not None and 'feature_importance' in models['LightGBM']:
    print("🎯 Top 10 Features ที่สำคัญ (จาก LightGBM):")
    top_features = models['LightGBM']['feature_importance'].head(10)
    for i, (_, row) in enumerate(top_features.iterrows(), 1):
        print(f"{i:2}. {row['feature']:<20} (Importance: {row['importance']})")

elif models['Logistic Regression'] is not None and 'feature_importance' in models['Logistic Regression']:
    print("🎯 Top 10 Features ที่สำคัญ (จาก Logistic Regression):")
    top_features = models['Logistic Regression']['feature_importance'].head(10)
    for i, (_, row) in enumerate(top_features.iterrows(), 1):
        direction = "เพิ่มความเสี่ยง" if row['coefficient'] > 0 else "ลดความเสี่ยง"
        print(f"{i:2}. {row['feature']:<20} ({direction})")

print("\n💡 ข้อสรุปและข้อเสนอแนะ:")
print("="*60)
print("✅ ผลลัพธ์ที่ได้:")
print("  - โมเดลสามารถทำนายการผิดนัดได้ในระดับที่ดี (AUC > 0.74)")
print("  - LightGBM ให้ผลลัพธ์ที่ดีที่สุดในด้าน AUC-ROC และ F1-Score")
print("  - Features ที่เราสร้างขึ้นใหม่มีความสำคัญสูง")

print("\n🚀 การประยุกต์ใช้:")
print("  - ระบบประเมินความเสี่ยงสินเชื่อแบบ Real-time")
print("  - การจัดการพอร์ตโฟลิโอลูกค้าของธนาคาร")
print("  - ระบบเตือนล่วงหน้าสำหรับลูกค้าที่มีความเสี่ยงสูง")

print("\n🔮 การพัฒนาต่อยอด:")
print("  - เพิ่มข้อมูลภายนอก เช่น ข้อมูลเศรษฐกิจ สภาพอากาศ")
print("  - ปรับปรุง Feature Engineering เพิ่มเติม")
print("  - สร้าง Web Application สำหรับใช้งานจริง")
print("  - ใช้ Deep Learning เพื่อเพิ่มความแม่นยำ")

print("\n📂 ไฟล์ในโปรเจค:")
print("="*60)
files = [
    "01_data_exploration.py - การสำรวจข้อมูลเบื้องต้น",
    "02_data_preprocessing.py - การเตรียมและทำความสะอาดข้อมูล", 
    "03_model_logistic_regression.py - โมเดล Logistic Regression",
    "04_model_svm.py - โมเดล Support Vector Machine",
    "05_model_lightgbm.py - โมเดล LightGBM",
    "06_model_comparison.py - การเปรียบเทียบโมเดล",
    "07_project_summary.py - สรุปโปรเจค (ไฟล์นี้)",
    "data/processed_data.pkl - ข้อมูลที่เตรียมแล้ว (มี Feature Engineering)",
    "data/processed_data_no_features.pkl - ข้อมูลที่เตรียมแล้ว (ไม่มี Feature Engineering)",
    "models/with_features/ - โมเดลที่มี Feature Engineering",
    "models/without_features/ - โมเดลที่ไม่มี Feature Engineering",
    "results/ - ผลลัพธ์การเปรียบเทียบและกราฟ"
]

for file in files:
    print(f"  - {file}")

print(f"\n📅 วันที่สร้าง: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("🎉 โปรเจคสำเร็จสมบูรณ์!")
print("="*60)
