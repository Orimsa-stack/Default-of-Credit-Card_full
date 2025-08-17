# ======================================================
# Credit Default Prediction - Data Exploration
# ขั้นตอนที่ 1: ตรวจสอบข้อมูลและ Missing Values
# ======================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ตั้งค่าภาษาไทยสำหรับ matplotlib
plt.rcParams['font.family'] = 'DejaVu Sans'

print("🔍 กำลังโหลดข้อมูล...")

# โหลดข้อมูล
df = pd.read_csv('data/UCI_Credit_Card.csv')

print("✅ โหลดข้อมูลเสร็จแล้ว!")
print("="*50)

# ข้อมูลพื้นฐาน
print("📊 ข้อมูลพื้นฐานของ Dataset:")
print(f"จำนวนแถว: {df.shape[0]:,}")
print(f"จำนวนคอลัมน์: {df.shape[1]}")
print("="*50)

# แสดงชื่อคอลัมน์ทั้งหมด
print("📋 รายชื่อคอลัมน์ทั้งหมด:")
for i, col in enumerate(df.columns, 1):
    print(f"{i:2}. {col}")
print("="*50)

# แสดงข้อมูล 5 แถวแรก
print("👀 ตัวอย่างข้อมูล 5 แถวแรก:")
print(df.head())
print("="*50)

# ตรวจสอบประเภทข้อมูล
print("🔍 ประเภทข้อมูลในแต่ละคอลัมน์:")
print(df.dtypes)
print("="*50)

# ตรวจสอบ Missing Values
print("❌ ตรวจสอบ Missing Values:")
missing_values = df.isnull().sum()
missing_percent = (missing_values / len(df)) * 100

missing_summary = pd.DataFrame({
    'Missing Count': missing_values,
    'Missing Percentage': missing_percent
})

# แสดงเฉพาะคอลัมน์ที่มี missing values
missing_summary = missing_summary[missing_summary['Missing Count'] > 0]

if len(missing_summary) > 0:
    print("พบ Missing Values ในคอลัมน์ต่อไปนี้:")
    print(missing_summary)
else:
    print("🎉 ไม่พบ Missing Values ในข้อมูล!")

print("="*50)

# สถิติพื้นฐาน
print("📈 สถิติพื้นฐานของข้อมูลเชิงตัวเลข:")
print(df.describe())
print("="*50)

# ตรวจสอบ Target Variable
target_col = 'default.payment.next.month'
if target_col in df.columns:
    print(f"🎯 การกระจายของ Target Variable ({target_col}):")
    target_counts = df[target_col].value_counts()
    target_percent = df[target_col].value_counts(normalize=True) * 100
    
    print(f"ไม่ผิดนัด (0): {target_counts[0]:,} คน ({target_percent[0]:.2f}%)")
    print(f"ผิดนัด (1): {target_counts[1]:,} คน ({target_percent[1]:.2f}%)")
    
    # คำนวณ Imbalance Ratio
    imbalance_ratio = target_counts[0] / target_counts[1]
    print(f"Imbalance Ratio: {imbalance_ratio:.2f}:1")

print("="*50)
print("✅ การตรวจสอบข้อมูลเบื้องต้นเสร็จสิ้น!")
