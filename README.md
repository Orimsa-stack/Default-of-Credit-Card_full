# 🏦 Credit Card Default Prediction: Feature Engineering Impact Analysis

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0+-orange.svg)](https://scikit-learn.org)
[![LightGBM](https://img.shields.io/badge/LightGBM-3.0+-green.svg)](https://lightgbm.readthedocs.io)

A comprehensive machine learning project analyzing the impact of feature engineering on credit default prediction models using the UCI Credit Card dataset.

## 🎯 Project Overview

This project compares the performance of three machine learning models (Logistic Regression, SVM, LightGBM) with and without feature engineering to understand how engineered features affect credit default prediction accuracy.

## 📊 Key Results

### Feature Engineering Impact Summary:
| Model | Accuracy Improvement | AUC-ROC Improvement | F1-Score Improvement |
|-------|---------------------|---------------------|---------------------|
| **Logistic Regression** | +8.33% | +3.42% | +5.00% |
| **SVM** | -1.88% | +0.10% | -1.16% |
| **LightGBM** | +0.18% | +0.24% | +0.06% |

### 🏆 Best Models:
- **With Feature Engineering**: LightGBM (F1: 0.5281)
- **Without Feature Engineering**: LightGBM (F1: 0.5275)

## 🗂️ Project Structure

```
📁 credit-default-prediction/
├── 📁 data/                          # Dataset and processed data
│   ├── UCI_Credit_Card.csv
│   ├── processed_data.pkl
│   └── processed_data_no_features.pkl
├── 📁 models/                        # Trained models
│   ├── 📁 with_features/
│   └── 📁 without_features/
├── 📁 results/                       # Generated visualizations
│   └── comprehensive_model_comparison.png
├── 📁 web_app/                       # Flask web application
├── 📊 Data Analysis Scripts
│   ├── 01_data_exploration.py
│   ├── 02_data_preprocessing.py
│   └── 02_data_preprocessing_no_features.py
├── 🤖 Model Training Scripts
│   ├── 03_model_logistic_regression.py
│   ├── 04_model_svm.py
│   ├── 05_model_lightgbm.py
│   └── [corresponding _no_features.py versions]
├── 📈 Analysis & Comparison Scripts
│   ├── comprehensive_model_comparison.py
│   ├── feature_engineering_comparison.py
│   ├── precision_recall_curves.py
│   └── confusion_matrix_comparison.py
└── 📋 Documentation
    ├── README.md
    ├── requirements.txt
    └── cleanup_suggestions.md
```

## 🚀 Quick Start

### 1. Clone Repository
```bash
git clone https://github.com/yourusername/credit-default-prediction.git
cd credit-default-prediction
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run Complete Analysis
```bash
# Data exploration and preprocessing
python 01_data_exploration.py
python 02_data_preprocessing.py
python 02_data_preprocessing_no_features.py

# Train all models
python 03_model_logistic_regression.py
python 03_model_logistic_regression_no_features.py
python 04_model_svm.py
python 04_model_svm_no_features.py
python 05_model_lightgbm.py
python 05_model_lightgbm_no_features.py

# Generate comprehensive comparison
python comprehensive_model_comparison.py
```

## 🔬 Feature Engineering

### Original Features (23):
- Credit limit, demographics, payment history, bill amounts, payment amounts

### Engineered Features (3):
1. **CREDIT_UTILIZATION**: Average bill amount / Credit limit
2. **PAYMENT_RATIO**: Average payment / Average bill amount  
3. **LATE_PAYMENT_COUNT**: Count of late payments

## 📈 Visualizations Generated

The `comprehensive_model_comparison.py` script generates a comprehensive dashboard including:

- 📊 Performance metrics comparison (Accuracy, AUC-ROC, Precision, Recall, F1-Score)
- 📈 ROC curves for all models
- 📉 Precision-Recall curves
- 🔥 Confusion matrices (6 total: 3 models × 2 versions)
- ⚡ Feature engineering impact analysis
- 🎯 Performance radar chart
- 📋 Summary comparison table

## 🎯 Model Performance Details

### Logistic Regression
- **Biggest beneficiary** of feature engineering
- Accuracy improved from 67.95% to 76.28%
- Clear evidence that engineered features help linear models

### Support Vector Machine (SVM)
- **Minimal impact** from feature engineering
- Already captures complex patterns well
- Slight decrease in accuracy but stable AUC

### LightGBM
- **Best overall performer** with or without feature engineering
- Minimal improvement from engineered features
- Demonstrates robust automatic feature interaction detection

## 🌐 Web Application

A Flask web application is included for model deployment:

```bash
cd web_app
python app.py
```

## 📋 Requirements

- Python 3.8+
- scikit-learn 1.0+
- LightGBM 3.0+
- pandas, numpy, matplotlib, seaborn
- Flask (for web app)

See `requirements.txt` for complete list with versions.

## 📊 Dataset

**UCI Credit Card Default Dataset**
- **Size**: 30,000 records
- **Features**: 23 original + 3 engineered
- **Target**: Binary classification (default/no default)
- **Class Distribution**: 77.88% no default, 22.12% default

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- UCI Machine Learning Repository for the dataset
- scikit-learn and LightGBM communities
- All contributors to the open-source ML ecosystem

---

**📧 Contact**: [Your Email]  
**🔗 LinkedIn**: [Your LinkedIn]  
**🌟 Star this repo** if you found it helpful!
