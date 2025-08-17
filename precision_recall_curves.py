# ======================================================
# Credit Default Prediction - Precision-Recall Curves
# สร้างกราฟ Precision-Recall curves สำหรับ 3 โมเดล
# ======================================================

import pickle
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, average_precision_score
import matplotlib as mpl

# Set Thai font for matplotlib (optional)
mpl.rcParams['font.family'] = 'DejaVu Sans'

def load_model_data(filename):
    """Load model data from pickle file"""
    with open(filename, 'rb') as f:
        return pickle.load(f)

def plot_precision_recall_curves():
    """สร้างกราฟ Precision-Recall curves สำหรับ 3 โมเดล"""
    
    # Load test data (ground truth)
    try:
        with open('data/processed_data.pkl', 'rb') as f:
            processed_data = pickle.load(f)
        y_test_true = processed_data['y_test']
        print(f"✅ โหลดข้อมูล ground truth สำเร็จ: {len(y_test_true)} samples")
    except FileNotFoundError as e:
        print(f"❌ ไม่พบไฟล์ data/processed_data.pkl: {e}")
        return
    
    # Load model results
    try:
        logistic_data = load_model_data('models/with_features/logistic_regression_model.pkl')
        svm_data = load_model_data('models/with_features/svm_model.pkl')
        lightgbm_data = load_model_data('models/with_features/lightgbm_model.pkl')
    except FileNotFoundError as e:
        print(f"❌ ไม่พบไฟล์โมเดล: {e}")
        return
    
    # Extract test predictions (probabilities)
    models_data = {
        'Logistic Regression': {
            'y_true': y_test_true,
            'y_proba': logistic_data['predictions']['y_test_pred_proba'],
            'color': '#FF6B6B',
            'linestyle': '-'
        },
        'SVM': {
            'y_true': y_test_true,
            'y_proba': svm_data['predictions']['y_test_pred_proba'],
            'color': '#4ECDC4', 
            'linestyle': '--'
        },
        'LightGBM': {
            'y_true': y_test_true,
            'y_proba': lightgbm_data['predictions']['y_test_pred_proba'],
            'color': '#45B7D1',
            'linestyle': ':'
        }
    }
    
    # Create the plot
    plt.figure(figsize=(12, 8))
    
    # Plot PR curves for each model
    for model_name, data in models_data.items():
        # Calculate precision-recall curve
        precision, recall, thresholds = precision_recall_curve(
            data['y_true'], data['y_proba']
        )
        
        # Calculate average precision score (AUC-PR)
        avg_precision = average_precision_score(data['y_true'], data['y_proba'])
        
        # Plot the curve
        plt.plot(
            recall, precision, 
            label=f'{model_name} (AP = {avg_precision:.3f})',
            color=data['color'],
            linestyle=data['linestyle'],
            linewidth=2.5,
            marker='o',
            markersize=3,
            alpha=0.8
        )
        
        print(f"📈 {model_name}:")
        print(f"   Average Precision Score: {avg_precision:.4f}")
        print()
    
    # Customize the plot
    plt.xlabel('Recall (Sensitivity)', fontsize=12, fontweight='bold')
    plt.ylabel('Precision (PPV)', fontsize=12, fontweight='bold')
    plt.title('Precision-Recall Curves Comparison\n3 Models for Credit Default Prediction', 
              fontsize=14, fontweight='bold', pad=20)
    
    # Add baseline (random classifier)
    baseline = np.sum(models_data['Logistic Regression']['y_true']) / len(models_data['Logistic Regression']['y_true'])
    plt.axhline(y=baseline, color='gray', linestyle='-.', alpha=0.7, 
                label=f'Baseline (Random) = {baseline:.3f}')
    
    # Formatting
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.grid(True, alpha=0.3)
    plt.legend(loc='upper right', fontsize=10, frameon=True, shadow=True)
    
    # Add text box with interpretation
    textstr = '''
    Interpretation:
    • Curves closer to top-left are better
    • Higher AUC-PR (AP) is better
    • Compare against baseline
    '''
    
    props = dict(boxstyle='round', facecolor='lightblue', alpha=0.8)
    plt.text(0.02, 0.35, textstr, transform=plt.gca().transAxes, fontsize=9,
             verticalalignment='top', bbox=props)
    
    plt.tight_layout()
    plt.show()
    
    # Save the plot
    plt.savefig('results/precision_recall_curves.png', dpi=300, bbox_inches='tight', 
                facecolor='white', edgecolor='none')
    print("💾 กราฟถูกบันทึกเป็น 'results/precision_recall_curves.png'")

def print_detailed_metrics():
    """พิมพ์รายละเอียด metrics ของแต่ละโมเดล"""
    
    # Load test data (ground truth)
    try:
        with open('data/processed_data.pkl', 'rb') as f:
            processed_data = pickle.load(f)
        y_test_true = processed_data['y_test']
    except FileNotFoundError as e:
        print(f"❌ ไม่พบไฟล์ data/processed_data.pkl: {e}")
        return
    
    models = ['models/with_features/logistic_regression_model.pkl', 'models/with_features/svm_model.pkl', 'models/with_features/lightgbm_model.pkl']
    model_names = ['Logistic Regression', 'SVM', 'LightGBM']
    
    print("\n" + "="*60)
    print("📊 DETAILED PRECISION-RECALL METRICS COMPARISON")
    print("="*60)
    
    for model_file, model_name in zip(models, model_names):
        try:
            data = load_model_data(model_file)
            y_proba = data['predictions']['y_test_pred_proba']
            
            # Calculate metrics
            precision, recall, _ = precision_recall_curve(y_test_true, y_proba)
            avg_precision = average_precision_score(y_test_true, y_proba)
            
            # Find best F1-score threshold
            f1_scores = 2 * (precision * recall) / (precision + recall)
            f1_scores = np.nan_to_num(f1_scores)  # Handle division by zero
            best_f1_idx = np.argmax(f1_scores)
            
            print(f"\n🤖 {model_name}:")
            print(f"   Average Precision Score: {avg_precision:.4f}")
            print(f"   Max F1-Score: {f1_scores[best_f1_idx]:.4f}")
            print(f"   Precision at Max F1: {precision[best_f1_idx]:.4f}")
            print(f"   Recall at Max F1: {recall[best_f1_idx]:.4f}")
            
        except Exception as e:
            print(f"❌ Error processing {model_name}: {e}")

def create_pr_auc_comparison_bar_chart():
    """สร้างกราฟแท่งเปรียบเทียบ AUC-PR ของแต่ละโมเดล"""
    
    # Load test data (ground truth)
    try:
        with open('data/processed_data.pkl', 'rb') as f:
            processed_data = pickle.load(f)
        y_test_true = processed_data['y_test']
    except FileNotFoundError as e:
        print(f"❌ ไม่พบไฟล์ data/processed_data.pkl: {e}")
        return
    
    models = ['models/with_features/logistic_regression_model.pkl', 'models/with_features/svm_model.pkl', 'models/with_features/lightgbm_model.pkl']
    model_names = ['Logistic Regression', 'SVM', 'LightGBM']
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
    
    # คำนวณ PR-AUC (Average Precision) สำหรับแต่ละโมเดล
    pr_auc_scores = []
    
    for model_file in models:
        try:
            data = load_model_data(model_file)
            y_proba = data['predictions']['y_test_pred_proba']
            avg_precision = average_precision_score(y_test_true, y_proba)
            pr_auc_scores.append(avg_precision)
        except Exception as e:
            print(f"❌ Error processing {model_file}: {e}")
            pr_auc_scores.append(0)
    
    # สร้างกราฟแท่ง
    plt.figure(figsize=(10, 6))
    bars = plt.bar(model_names, pr_auc_scores, color=colors, alpha=0.8)
    
    # เพิ่มค่า AUC-PR บนแท่ง
    for bar, score in zip(bars, pr_auc_scores):
        plt.text(
            bar.get_x() + bar.get_width()/2, 
            bar.get_height() + 0.01,
            f'{score:.3f}', 
            ha='center', 
            fontweight='bold'
        )
    
    # ปรับแต่งกราฟ
    plt.ylim(0, 1.0)
    plt.title('AUC-PR (Average Precision) Comparison by Model', 
              fontsize=14, fontweight='bold', pad=20)
    plt.ylabel('AUC-PR Score', fontsize=12)
    plt.grid(axis='y', alpha=0.3)
    
    # บันทึกกราฟ
    plt.tight_layout()
    plt.savefig('results/pr_auc_comparison.png', dpi=300, bbox_inches='tight')
    print("💾 กราฟแท่งเปรียบเทียบถูกบันทึกเป็น 'results/pr_auc_comparison.png'")
    plt.show()

if __name__ == "__main__":
    print("🚀 สร้างกราฟ Precision-Recall Curves...")
    print()
    
    # Create and display the PR curves
    plot_precision_recall_curves()
    
    # Print detailed metrics
    print_detailed_metrics()
    
    # Create bar chart comparison
    print("\n📊 สร้างกราฟแท่งเปรียบเทียบ...")
    create_pr_auc_comparison_bar_chart()
    
    print("\n✅ เสร็จสิ้น! กราฟ Precision-Recall curves สำหรับ 3 โมเดลถูกสร้างเรียบร้อยแล้ว")
    print("💾 ไฟล์ที่ถูกสร้าง:")
    print("   - results/precision_recall_curves.png")
    print("   - results/pr_auc_comparison.png")
