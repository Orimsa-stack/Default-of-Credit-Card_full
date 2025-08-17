# ======================================================
# Credit Default Prediction - Data Preprocessing
# ขั้นตอนที่ 2: การเตรียมและทำความสะอาดข้อมูล
# ======================================================

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split

print("🔧 เริ่มต้นการเตรียมข้อมูล...")

# โหลดข้อมูล
df = pd.read_csv('data/UCI_Credit_Card.csv')
print(f"✅ โหลดข้อมูลเสร็จ: {df.shape[0]:,} แถว, {df.shape[1]} คอลัมน์")

# สำเนาข้อมูลเพื่อความปลอดภัย
df_processed = df.copy()

print("="*50)

# ตรวจสอบและจัดการค่าผิดปกติ
print("🔍 ตรวจสอบค่าผิดปกติ:")

# ตรวจสอบ EDUCATION
education_counts = df_processed['EDUCATION'].value_counts().sort_index()
print("การกระจายของ EDUCATION:")
for edu, count in education_counts.items():
    print(f"  {edu}: {count:,} คน")

# แปลงค่า EDUCATION ที่ไม่ปกติ (0, 5, 6) เป็น 4 (Others)
print("\n🔧 แก้ไขค่า EDUCATION ที่ไม่ปกติ...")
df_processed['EDUCATION'] = df_processed['EDUCATION'].replace([0, 5, 6], 4)
print("✅ แก้ไข EDUCATION เสร็จแล้ว")

# ตรวจสอบ MARRIAGE
marriage_counts = df_processed['MARRIAGE'].value_counts().sort_index()
print("\nการกระจายของ MARRIAGE:")
for mar, count in marriage_counts.items():
    print(f"  {mar}: {count:,} คน")

# แปลงค่า MARRIAGE ที่ไม่ปกติ (0) เป็น 3 (Others)
print("\n🔧 แก้ไขค่า MARRIAGE ที่ไม่ปกติ...")
df_processed['MARRIAGE'] = df_processed['MARRIAGE'].replace(0, 3)
print("✅ แก้ไข MARRIAGE เสร็จแล้ว")

print("="*50)

# สร้าง Feature ใหม่
print("✨ สร้าง Feature ใหม่:")

# 1. อัตราส่วนการใช้วงเงิน (Credit Utilization)
bill_cols = ['BILL_AMT1', 'BILL_AMT2', 'BILL_AMT3', 'BILL_AMT4', 'BILL_AMT5', 'BILL_AMT6']
df_processed['AVG_BILL_AMT'] = df_processed[bill_cols].mean(axis=1)
df_processed['CREDIT_UTILIZATION'] = df_processed['AVG_BILL_AMT'] / df_processed['LIMIT_BAL']
df_processed['CREDIT_UTILIZATION'] = df_processed['CREDIT_UTILIZATION'].fillna(0)

# 2. อัตราส่วนการชำระเงิน (Payment Ratio)
pay_cols = ['PAY_AMT1', 'PAY_AMT2', 'PAY_AMT3', 'PAY_AMT4', 'PAY_AMT5', 'PAY_AMT6']
df_processed['AVG_PAY_AMT'] = df_processed[pay_cols].mean(axis=1)
df_processed['PAYMENT_RATIO'] = df_processed['AVG_PAY_AMT'] / df_processed['AVG_BILL_AMT']
df_processed['PAYMENT_RATIO'] = df_processed['PAYMENT_RATIO'].replace([np.inf, -np.inf], 0).fillna(0)

# 3. จำนวนครั้งที่ชำระล่าช้า
pay_status_cols = ['PAY_0', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6']
df_processed['LATE_PAYMENT_COUNT'] = (df_processed[pay_status_cols] > 0).sum(axis=1)

print(f"✅ สร้าง Feature ใหม่ 3 ตัว:")
print(f"  - CREDIT_UTILIZATION (อัตราส่วนการใช้วงเงิน)")
print(f"  - PAYMENT_RATIO (อัตราส่วนการชำระเงิน)")
print(f"  - LATE_PAYMENT_COUNT (จำนวนครั้งที่ชำระล่าช้า)")

print("="*50)

# เตรียมข้อมูลสำหรับ Machine Learning
print("🎯 เตรียมข้อมูลสำหรับ Machine Learning:")

# แยก Features และ Target
X = df_processed.drop(['ID', 'default.payment.next.month'], axis=1)
y = df_processed['default.payment.next.month']

print(f"Features (X): {X.shape[1]} คอลัมน์")
print(f"Target (y): {y.shape[0]} แถว")

# แสดงรายชื่อ Features ทั้งหมด
print("\n📋 รายชื่อ Features ที่จะใช้:")
for i, col in enumerate(X.columns, 1):
    print(f"{i:2}. {col}")

print("="*50)

# แบ่งข้อมูล Train/Test
print("📊 แบ่งข้อมูล Train/Test (80:20):")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training set: {X_train.shape[0]:,} แถว")
print(f"Test set: {X_test.shape[0]:,} แถว")

# ตรวจสอบการกระจายของ Target ใน Train/Test
print("\nการกระจายของ Target ใน Training set:")
train_target_counts = y_train.value_counts()
print(f"ไม่ผิดนัด (0): {train_target_counts[0]:,} คน ({train_target_counts[0]/len(y_train)*100:.2f}%)")
print(f"ผิดนัด (1): {train_target_counts[1]:,} คน ({train_target_counts[1]/len(y_train)*100:.2f}%)")

print("="*50)

# Feature Scaling
print("⚖️ ทำ Feature Scaling:")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("✅ Feature Scaling เสร็จแล้ว")

# บันทึกข้อมูลที่เตรียมแล้ว
import pickle

print("\n💾 บันทึกข้อมูลที่เตรียมแล้ว...")

# บันทึก processed data
with open('data/processed_data.pkl', 'wb') as f:
    pickle.dump({
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'X_train_scaled': X_train_scaled,
        'X_test_scaled': X_test_scaled,
        'scaler': scaler,
        'feature_names': X.columns.tolist()
    }, f)

print("✅ บันทึกข้อมูลเสร็จแล้ว (ไฟล์: data/processed_data.pkl)")

print("="*50)
print("🎉 การเตรียมข้อมูลเสร็จสิ้น!")
print("📂 ไฟล์ที่สร้าง:")
print("  - processed_data.pkl (ข้อมูลที่เตรียมแล้วพร้อมใช้)")
print("\n🚀 พร้อมสำหรับขั้นตอนการสร้างโมเดล!")
