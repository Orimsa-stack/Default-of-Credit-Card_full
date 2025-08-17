# 🧹 File Cleanup Suggestions

## ไฟล์ที่แนะนำให้ลบ (ไม่จำเป็น):

### 🗑️ ไฟล์ที่ซ้ำซ้อนหรือไม่ใช้แล้ว:
- `ngrok.exe` - ไฟล์ executable ขนาดใหญ่ (25MB)
- `start_servers.zip` - ไฟล์ zip ขนาดใหญ่ (18MB)
- `check_pickle_structure.py` - ใช้เพื่อ debug เท่านั้น
- `check_predictions.py` - ใช้เพื่อ debug เท่านั้น

### 📁 โฟลเดอร์ที่สามารถลบได้:
- `__pycache__/` - Python cache files
- `.vscode/` - VS Code settings (ถ้าไม่ต้องการ)

## 📂 การจัดระเบียบที่แนะนำ:

### สร้างโฟลเดอร์ย่อย:
```
📁 models/
  ├── with_features/
  │   ├── logistic_regression_model.pkl
  │   ├── svm_model.pkl
  │   └── lightgbm_model.pkl
  └── without_features/
      ├── logistic_regression_model_no_features.pkl
      ├── svm_model_no_features.pkl
      └── lightgbm_model_no_features.pkl

📁 data/
  ├── UCI_Credit_Card.csv
  ├── processed_data.pkl
  └── processed_data_no_features.pkl

📁 results/
  ├── *.png (กราฟทั้งหมด)
  └── *.pkl (ผลลัพธ์การเปรียบเทียบ)

📁 scripts/
  ├── analysis/
  │   ├── 01_data_exploration.py
  │   ├── 02_data_preprocessing.py
  │   └── 02_data_preprocessing_no_features.py
  ├── models/
  │   ├── with_features/
  │   │   ├── 03_model_logistic_regression.py
  │   │   ├── 04_model_svm.py
  │   │   └── 05_model_lightgbm.py
  │   └── without_features/
  │       ├── 03_model_logistic_regression_no_features.py
  │       ├── 04_model_svm_no_features.py
  │       └── 05_model_lightgbm_no_features.py
  └── comparison/
      ├── feature_engineering_comparison.py
      ├── 06_model_comparison.py
      └── 07_project_summary.py

📁 web_app/
  ├── app.py
  ├── main.py
  └── start_servers.bat
```

## 🎯 ไฟล์หลักที่ควรเก็บไว้:

### Core Analysis Files:
- `01_data_exploration.py`
- `02_data_preprocessing.py`
- `02_data_preprocessing_no_features.py`

### Model Files:
- `03_model_*.py` (ทั้ง 6 ไฟล์)
- `04_model_*.py` (ทั้ง 6 ไฟล์)  
- `05_model_*.py` (ทั้ง 6 ไฟล์)

### Comparison & Summary:
- `feature_engineering_comparison.py`
- `06_model_comparison.py`
- `07_project_summary.py`

### Web Application:
- `app.py`
- `main.py`

### Configuration:
- `requirements.txt`
- `setup.py`
- `README.md`

## 🚀 Quick Cleanup Commands:

```bash
# ลบไฟล์ขนาดใหญ่ที่ไม่จำเป็น
rm ngrok.exe
rm start_servers.zip

# ลบ cache files
rm -rf __pycache__/
rm -rf .vscode/

# ลบไฟล์ debug (ถ้าไม่ต้องการ)
rm check_pickle_structure.py
rm check_predictions.py
```

## 📋 Final Clean Structure:
หลังจากจัดระเบียบแล้ว โปรเจคจะมีไฟล์หลักประมาณ 20-25 ไฟล์ แทนที่จะเป็น 35+ ไฟล์
