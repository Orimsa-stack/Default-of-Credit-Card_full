# ======================================================
# Credit Default Prediction - Confusion Matrix Display
# แสดง Confusion Matrix ของแต่ละโมเดลแยกกัน
# ======================================================

import pickle
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# ตั้งค่าการแสดงผล
plt.rcParams['font.size'] = 12
plt.style.use('default')

def load_model_results(filename):
    """โหลดผลลัพธ์โมเดล"""
    try:
        with open(filename, 'rb') as f:
            return pickle.load(f)
    except Exception as e:
        print(f"Error loading {filename}: {e}")
        return None

def calculate_metrics_from_cm(cm):
    """คำนวณ metrics จาก confusion matrix"""
    tn, fp, fn, tp = cm.ravel()
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'specificity': specificity,
        'f1_score': f1,
        'true_positive': tp,
        'false_positive': fp,
        'true_negative': tn,
        'false_negative': fn
    }

def display_confusion_matrix(model_name, cm, metrics):
    """แสดง confusion matrix และ metrics"""
    tn, fp, fn, tp = cm.ravel()
    
    print(f"\n{'='*60}")
    print(f"Model: {model_name}")
    print(f"{'='*60}")
    
    print("\nConfusion Matrix:")
    print(f"                    Predicted")
    print(f"                No Default  Default")
    print(f"Actual No Default    {tn:6,}     {fp:6,}")
    print(f"       Default       {fn:6,}     {tp:6,}")
    
    print(f"\nPerformance Metrics:")
    print(f"  Accuracy:     {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
    print(f"  Precision:    {metrics['precision']:.4f} ({metrics['precision']*100:.2f}%)")
    print(f"  Recall:       {metrics['recall']:.4f} ({metrics['recall']*100:.2f}%)")
    print(f"  Specificity:  {metrics['specificity']:.4f} ({metrics['specificity']*100:.2f}%)")
    print(f"  F1-Score:     {metrics['f1_score']:.4f} ({metrics['f1_score']*100:.2f}%)")
    
    print(f"\nDetailed Breakdown:")
    print(f"  True Positive (TP):   {tp:,}")
    print(f"  False Positive (FP):  {fp:,}")
    print(f"  True Negative (TN):   {tn:,}")
    print(f"  False Negative (FN):  {fn:,}")
    
def create_confusion_matrix_plot(model_name, cm):
    """สร้างกราฟ confusion matrix"""
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                square=True, cbar=True,
                xticklabels=['No Default', 'Default'],
                yticklabels=['No Default', 'Default'],
                annot_kws={'fontsize': 14})
    
    plt.title(f'Confusion Matrix - {model_name}', fontsize=16, pad=20)
    plt.xlabel('Predicted', fontsize=12)
    plt.ylabel('Actual', fontsize=12)
    plt.tight_layout()
    plt.show()

def main():
    print("Credit Default Prediction - Confusion Matrix Analysis")
    print("="*60)
    
    # โมเดลที่จะโหลด
    models = {
        'Logistic Regression': 'models/with_features/logistic_regression_model.pkl',
        'SVM': 'models/with_features/svm_model.pkl',
        'LightGBM': 'models/with_features/lightgbm_model.pkl'
    }
    
    models_data = {}
    
    # โหลดโมเดลทั้งหมด
    for model_name, filename in models.items():
        print(f"\nLoading {model_name}...")
        data = load_model_results(filename)
        if data:
            models_data[model_name] = data
            print(f"✓ {model_name} loaded successfully")
        else:
            print(f"✗ Failed to load {model_name}")
    
    if not models_data:
        print("\nNo models found! Please run the individual model scripts first.")
        return
    
    # แสดง confusion matrix แต่ละโมเดล
    for model_name, data in models_data.items():
        cm = data['confusion_matrix']
        metrics = calculate_metrics_from_cm(cm)
        
        # แสดงข้อมูลในรูปแบบข้อความ
        display_confusion_matrix(model_name, cm, metrics)
        
        # สร้างกราฟ
        create_confusion_matrix_plot(model_name, cm)
    
    # สร้างตารางเปรียบเทียบ
    print(f"\n{'='*80}")
    print("COMPARISON TABLE")
    print(f"{'='*80}")
    
    comparison_data = []
    for model_name, data in models_data.items():
        metrics = calculate_metrics_from_cm(data['confusion_matrix'])
        comparison_data.append({
            'Model': model_name,
            'Accuracy': f"{metrics['accuracy']:.4f}",
            'Precision': f"{metrics['precision']:.4f}",
            'Recall': f"{metrics['recall']:.4f}",
            'F1-Score': f"{metrics['f1_score']:.4f}"
        })
    
    df = pd.DataFrame(comparison_data)
    print(df.to_string(index=False))
    
    print(f"\n{'='*80}")
    print("Analysis completed!")

if __name__ == "__main__":
    main()
