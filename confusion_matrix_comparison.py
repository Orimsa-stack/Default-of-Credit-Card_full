# ======================================================
# Credit Default Prediction - Confusion Matrix Comparison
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
plt.style.use('dark_background')
plt.rcParams['font.size'] = 12
plt.rcParams['axes.titlesize'] = 16
plt.rcParams['axes.labelsize'] = 14

print("🔥🔥🔥 CONFUSION MATRIX COMPARISON - เฟี้ยว EDITION 🔥🔥🔥")
print("=" * 80)

def load_model_results(filename):
    """โหลดผลลัพธ์โมเดล"""
    try:
        with open(filename, 'rb') as f:
            return pickle.load(f)
    except Exception as e:
        print(f"❌ Error loading {filename}: {e}")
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

def display_confusion_matrix_ascii_art(name, cm, metrics):
    """แสดง confusion matrix แบบ ASCII art เฟี้ยวๆ"""
    tn, fp, fn, tp = cm.ravel()
    
    print(f"\n🎯 {name.upper()} - CONFUSION MATRIX 🎯")
    print("─" * 60)
    print("                    PREDICTED")
    print("                 No Default  Default")
    print("               ┌─────────────┬─────────┐")
    print(f"    No Default │  {tn:8,}   │ {fp:7,} │  True Negative | False Positive")
    print("  A           ├─────────────┼─────────┤")  
    print(f"  C   Default │  {fn:8,}   │ {tp:7,} │  False Negative| True Positive")
    print("  T           └─────────────┴─────────┘")
    print("  U")
    print("  A")
    print("  L")
    print()
    print("🔥 PERFORMANCE METRICS:")
    print(f"   📊 Accuracy:    {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
    print(f"   🎯 Precision:   {metrics['precision']:.4f} ({metrics['precision']*100:.2f}%)")
    print(f"   📡 Recall:      {metrics['recall']:.4f} ({metrics['recall']*100:.2f}%)")
    print(f"   🛡️  Specificity: {metrics['specificity']:.4f} ({metrics['specificity']*100:.2f}%)")
    print(f"   ⚡ F1-Score:    {metrics['f1_score']:.4f} ({metrics['f1_score']*100:.2f}%)")
    print()
    
    # เพิ่มการประเมินโมเดล
    if metrics['f1_score'] >= 0.7:
        rating = "🔥 EXCELLENT! 🔥"
    elif metrics['f1_score'] >= 0.6:
        rating = "✅ GOOD!"
    elif metrics['f1_score'] >= 0.5:
        rating = "⚠️ OKAY"
    else:
        rating = "❌ NEEDS IMPROVEMENT"
    
    print(f"   🏆 Model Rating: {rating}")
    print("─" * 60)

def create_comparison_plot(models_data):
    """สร้างกราฟเปรียบเทียบโมเดล"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('🔥 CONFUSION MATRIX COMPARISON - ULTIMATE EDITION 🔥', 
                 fontsize=20, fontweight='bold', color='yellow')
    
    # สี theme เฟี้ยว
    colors = ['plasma', 'viridis', 'magma']
    
    model_names = list(models_data.keys())
    
    # วาด confusion matrix แต่ละโมเดล
    for i, (model_name, data) in enumerate(models_data.items()):
        if i < 3:  # วางได้สูงสุด 3 ตัว
            row = i // 2
            col = i % 2
            
            cm = data['confusion_matrix']
            
            # สร้าง heatmap
            sns.heatmap(cm, annot=True, fmt='d', cmap=colors[i], 
                       cbar=True, square=True, ax=axes[row, col],
                       annot_kws={'fontsize': 14, 'fontweight': 'bold'},
                       xticklabels=['No Default', 'Default'],
                       yticklabels=['No Default', 'Default'])
            
            axes[row, col].set_title(f'{model_name}\n🔥 MATRIX OF TRUTH 🔥', 
                                   fontsize=14, fontweight='bold', pad=20)
            axes[row, col].set_xlabel('Predicted', fontsize=12, fontweight='bold')
            axes[row, col].set_ylabel('Actual', fontsize=12, fontweight='bold')
    
    # สร้างกราฟเปรียบเทียบ metrics
    if len(models_data) >= 1:
        metrics_data = []
        for name, data in models_data.items():
            metrics = calculate_metrics_from_cm(data['confusion_matrix'])
            metrics_data.append({
                'Model': name,
                'Accuracy': metrics['accuracy'],
                'Precision': metrics['precision'],
                'Recall': metrics['recall'],
                'F1-Score': metrics['f1_score']
            })
        
        df = pd.DataFrame(metrics_data)
        
        # วางกราฟในตำแหน่งสุดท้าย
        ax = axes[1, 1] if len(models_data) <= 3 else axes[1, 1]
        
        x = np.arange(len(df))
        width = 0.2
        
        ax.bar(x - 1.5*width, df['Accuracy'], width, label='Accuracy', color='#ff6b6b', alpha=0.8)
        ax.bar(x - 0.5*width, df['Precision'], width, label='Precision', color='#4ecdc4', alpha=0.8)
        ax.bar(x + 0.5*width, df['Recall'], width, label='Recall', color='#45b7d1', alpha=0.8)
        ax.bar(x + 1.5*width, df['F1-Score'], width, label='F1-Score', color='#f9ca24', alpha=0.8)
        
        ax.set_xlabel('Models', fontweight='bold')
        ax.set_ylabel('Score', fontweight='bold')
        ax.set_title('🚀 PERFORMANCE COMPARISON 🚀', fontweight='bold', pad=20)
        ax.set_xticks(x)
        ax.set_xticklabels(df['Model'], rotation=45)
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1.1)
    
    plt.tight_layout()
    plt.show()
    
    return df

def print_ultimate_summary(models_data):
    """พิมพ์สรุปสุดยอด"""
    print("\n" + "🔥" * 80)
    print("🎉 ULTIMATE MODEL COMPARISON SUMMARY 🎉")
    print("🔥" * 80)
    
    best_models = {}
    metrics_names = ['accuracy', 'precision', 'recall', 'f1_score']
    
    for metric in metrics_names:
        best_score = 0
        best_model = ""
        
        for model_name, data in models_data.items():
            metrics = calculate_metrics_from_cm(data['confusion_matrix'])
            if metrics[metric] > best_score:
                best_score = metrics[metric]
                best_model = model_name
        
        best_models[metric] = (best_model, best_score)
    
    print("\n🏆 CHAMPIONS BY CATEGORY:")
    print(f"   🎯 Best Accuracy:   {best_models['accuracy'][0]:15} ({best_models['accuracy'][1]:.4f})")
    print(f"   🔬 Best Precision:  {best_models['precision'][0]:15} ({best_models['precision'][1]:.4f})")
    print(f"   📡 Best Recall:     {best_models['recall'][0]:15} ({best_models['recall'][1]:.4f})")
    print(f"   ⚡ Best F1-Score:   {best_models['f1_score'][0]:15} ({best_models['f1_score'][1]:.4f})")
    
    # หา overall winner
    overall_scores = {}
    for model_name, data in models_data.items():
        metrics = calculate_metrics_from_cm(data['confusion_matrix'])
        # คำนวณคะแนนรวมโดยเฉลี่ยจาก 4 metrics
        overall_score = (metrics['accuracy'] + metrics['precision'] + 
                        metrics['recall'] + metrics['f1_score']) / 4
        overall_scores[model_name] = overall_score
    
    winner = max(overall_scores.items(), key=lambda x: x[1])
    
    print(f"\n👑 OVERALL CHAMPION: {winner[0]} (Score: {winner[1]:.4f})")
    print("\n🔥" * 80)

# Main execution
if __name__ == "__main__":
    # โหลดโมเดลทั้งหมด
    models = {
        'Logistic Regression': 'models/with_features/logistic_regression_model.pkl',
        'SVM': 'models/with_features/svm_model.pkl',
        'LightGBM': 'models/with_features/lightgbm_model.pkl'
    }
    
    models_data = {}
    
    for model_name, filename in models.items():
        print(f"📂 Loading {model_name}...")
        data = load_model_results(filename)
        if data:
            models_data[model_name] = data
            print(f"✅ {model_name} loaded successfully!")
        else:
            print(f"❌ Failed to load {model_name}")
    
    if not models_data:
        print("❌ No models found! Please run the individual model scripts first.")
        exit(1)
    
    # แสดง confusion matrix แต่ละโมเดล
    for model_name, data in models_data.items():
        metrics = calculate_metrics_from_cm(data['confusion_matrix'])
        display_confusion_matrix_ascii_art(model_name, data['confusion_matrix'], metrics)
    
    # สร้างกราฟเปรียบเทียบ
    print("\n🎨 Creating comparison visualizations...")
    comparison_df = create_comparison_plot(models_data)
    
    # แสดงตารางเปรียบเทียบ
    print("\n📊 DETAILED COMPARISON TABLE:")
    print("=" * 80)
    print(comparison_df.to_string(index=False))
    
    # สรุปสุดยอด
    print_ultimate_summary(models_data)
    
    print("\n🎉 Analysis complete! Your models have been thoroughly compared! 🎉")
    print("🔥 Go forth and conquer the world of credit risk prediction! 🔥")
