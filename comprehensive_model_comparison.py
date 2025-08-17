# ======================================================
# Credit Default Prediction - Comprehensive Model Comparison
# เปรียบเทียบโมเดลที่มี Feature Engineering กับไม่มี แบบครบถ้วน
# ======================================================

import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    roc_curve, auc, precision_recall_curve, average_precision_score,
    confusion_matrix, classification_report
)
import warnings
warnings.filterwarnings('ignore')

# ตั้งค่าการแสดงผล
plt.style.use('default')
plt.rcParams['font.size'] = 8
plt.rcParams['figure.figsize'] = (24, 18)
plt.rcParams['axes.titlesize'] = 10
plt.rcParams['axes.labelsize'] = 9
plt.rcParams['legend.fontsize'] = 7

# ตั้งค่า font สำหรับภาษาไทย
import matplotlib.font_manager as fm
try:
    # ลองใช้ font ที่รองรับภาษาไทย
    plt.rcParams['font.family'] = ['Tahoma', 'DejaVu Sans', 'Arial Unicode MS', 'sans-serif']
except:
    # ถ้าไม่มี font ที่รองรับ ใช้ DejaVu Sans
    plt.rcParams['font.family'] = 'DejaVu Sans'

class ModelComparison:
    def __init__(self):
        self.models_with_fe = {}
        self.models_without_fe = {}
        self.comparison_data = []
        
    def load_models(self):
        """โหลดโมเดลทั้งหมด"""
        print("🔄 กำลังโหลดโมเดลทั้งหมด...")
        
        # โมเดลที่มี Feature Engineering
        models_with_fe_files = {
            'Logistic Regression': 'models/with_features/logistic_regression_model.pkl',
            'SVM': 'models/with_features/svm_model.pkl',
            'LightGBM': 'models/with_features/lightgbm_model.pkl'
        }
        
        # โมเดลที่ไม่มี Feature Engineering
        models_without_fe_files = {
            'Logistic Regression': 'models/without_features/logistic_regression_model_no_features.pkl',
            'SVM': 'models/without_features/svm_model_no_features.pkl',
            'LightGBM': 'models/without_features/lightgbm_model_no_features.pkl'
        }
        
        # โหลดโมเดลที่มี FE
        for name, file_path in models_with_fe_files.items():
            try:
                with open(file_path, 'rb') as f:
                    self.models_with_fe[name] = pickle.load(f)
                print(f"✅ {name} (มี FE) โหลดสำเร็จ")
            except Exception as e:
                print(f"❌ ไม่สามารถโหลด {name} (มี FE): {e}")
        
        # โหลดโมเดลที่ไม่มี FE
        for name, file_path in models_without_fe_files.items():
            try:
                with open(file_path, 'rb') as f:
                    self.models_without_fe[name] = pickle.load(f)
                print(f"✅ {name} (ไม่มี FE) โหลดสำเร็จ")
            except Exception as e:
                print(f"❌ ไม่สามารถโหลด {name} (ไม่มี FE): {e}")
    
    def extract_metrics(self):
        """สกัดข้อมูล metrics จากโมเดลทั้งหมด"""
        print("\n📊 กำลังสกัดข้อมูล metrics...")
        
        for model_name in self.models_with_fe.keys():
            # ข้อมูลโมเดลที่มี FE
            if model_name in self.models_with_fe:
                model_with = self.models_with_fe[model_name]
                cm_with = model_with['confusion_matrix']
                tn, fp, fn, tp = cm_with.ravel()
                
                metrics_with = {
                    'model': f"{model_name} (With FE)",
                    'accuracy': model_with['test_accuracy'],
                    'auc_roc': model_with['test_auc'],
                    'precision': tp / (tp + fp) if (tp + fp) > 0 else 0,
                    'recall': tp / (tp + fn) if (tp + fn) > 0 else 0,
                    'f1_score': 2 * (tp / (tp + fp)) * (tp / (tp + fn)) / ((tp / (tp + fp)) + (tp / (tp + fn))) if (tp + fp) > 0 and (tp + fn) > 0 else 0,
                    'has_fe': True,
                    'model_type': model_name,
                    'y_pred_proba': model_with['predictions']['y_test_pred_proba'],
                    'confusion_matrix': cm_with
                }
                self.comparison_data.append(metrics_with)
            
            # ข้อมูลโมเดลที่ไม่มี FE
            if model_name in self.models_without_fe:
                model_without = self.models_without_fe[model_name]
                cm_without = model_without['confusion_matrix']
                tn, fp, fn, tp = cm_without.ravel()
                
                metrics_without = {
                    'model': f"{model_name} (Without FE)",
                    'accuracy': model_without['test_accuracy'],
                    'auc_roc': model_without['test_auc'],
                    'precision': tp / (tp + fp) if (tp + fp) > 0 else 0,
                    'recall': tp / (tp + fn) if (tp + fn) > 0 else 0,
                    'f1_score': 2 * (tp / (tp + fp)) * (tp / (tp + fn)) / ((tp / (tp + fp)) + (tp / (tp + fn))) if (tp + fp) > 0 and (tp + fn) > 0 else 0,
                    'has_fe': False,
                    'model_type': model_name,
                    'y_pred_proba': model_without['predictions']['y_test_pred_proba'],
                    'confusion_matrix': cm_without
                }
                self.comparison_data.append(metrics_without)
    
    def load_test_data(self):
        """โหลดข้อมูล test set"""
        try:
            with open('data/processed_data.pkl', 'rb') as f:
                data = pickle.load(f)
            self.y_test = data['y_test']
            print(f"✅ โหลด test data สำเร็จ: {len(self.y_test)} samples")
        except Exception as e:
            print(f"❌ ไม่สามารถโหลด test data: {e}")
            return False
        return True
    
    def create_comprehensive_comparison(self):
        """สร้างกราฟเปรียบเทียบครบถ้วน"""
        if not self.load_test_data():
            return
            
        fig = plt.figure(figsize=(24, 18))
        
        # กำหนด GridSpec สำหรับการจัดวางที่ดีขึ้น
        from matplotlib.gridspec import GridSpec
        gs = GridSpec(4, 4, figure=fig, hspace=0.4, wspace=0.3)
        
        # 1. Performance Metrics Bar Chart (ขยายเป็น 2 คอลัมน์)
        ax1 = fig.add_subplot(gs[0, :2])
        self.plot_performance_metrics(ax1)
        
        # 2. ROC Curves
        ax2 = fig.add_subplot(gs[0, 2])
        self.plot_roc_curves(ax2)
        
        # 3. Precision-Recall Curves
        ax3 = fig.add_subplot(gs[0, 3])
        self.plot_precision_recall_curves(ax3)
        
        # 4-6. Confusion Matrices (With FE)
        for i, model_name in enumerate(['Logistic Regression', 'SVM', 'LightGBM']):
            ax = fig.add_subplot(gs[1, i])
            if model_name in self.models_with_fe:
                self.plot_confusion_matrix(ax, model_name, True)
        
        # 7. Feature Engineering Impact
        ax7 = fig.add_subplot(gs[1, 3])
        self.plot_fe_impact(ax7)
        
        # 8-10. Confusion Matrices (Without FE)
        for i, model_name in enumerate(['Logistic Regression', 'SVM', 'LightGBM']):
            ax = fig.add_subplot(gs[2, i])
            if model_name in self.models_without_fe:
                self.plot_confusion_matrix(ax, model_name, False)
        
        # 11. Model Performance Radar Chart
        ax11 = fig.add_subplot(gs[2, 3], projection='polar')
        self.plot_performance_radar_direct(ax11)
        
        # 12. Summary Table (ขยายเป็น 4 คอลัมน์)
        ax12 = fig.add_subplot(gs[3, :])
        self.plot_summary_table(ax12)
        
        plt.suptitle('COMPREHENSIVE MODEL COMPARISON: Feature Engineering Impact Analysis', 
                     fontsize=16, fontweight='bold', y=0.96)
        
        # บันทึกกราฟ
        plt.savefig('results/comprehensive_model_comparison.png', dpi=300, bbox_inches='tight')
        print("💾 บันทึกกราฟครบถ้วนเป็น 'results/comprehensive_model_comparison.png'")
        plt.show()
    
    def plot_performance_metrics(self, ax):
        """กราฟแท่งเปรียบเทียบ Performance Metrics"""
        df = pd.DataFrame(self.comparison_data)
        
        metrics = ['accuracy', 'auc_roc', 'precision', 'recall', 'f1_score']
        x = np.arange(len(metrics))
        width = 0.12
        
        colors_with = ['#FF6B6B', '#4ECDC4', '#45B7D1']
        colors_without = ['#FFB6B6', '#A4E8E0', '#95C7E1']
        
        model_types = ['Logistic Regression', 'SVM', 'LightGBM']
        
        for i, model_type in enumerate(model_types):
            # โมเดลที่มี FE
            with_fe_data = df[(df['model_type'] == model_type) & (df['has_fe'] == True)]
            if not with_fe_data.empty:
                values_with = [with_fe_data.iloc[0][metric] for metric in metrics]
                ax.bar(x + i*width - width*1.5, values_with, width, 
                      label=f'{model_type} (With FE)', color=colors_with[i], alpha=0.8)
            
            # โมเดลที่ไม่มี FE
            without_fe_data = df[(df['model_type'] == model_type) & (df['has_fe'] == False)]
            if not without_fe_data.empty:
                values_without = [without_fe_data.iloc[0][metric] for metric in metrics]
                ax.bar(x + i*width + width*1.5, values_without, width, 
                      label=f'{model_type} (Without FE)', color=colors_without[i], alpha=0.8)
        
        ax.set_xlabel('Metrics')
        ax.set_ylabel('Score')
        ax.set_title('Performance Metrics Comparison')
        ax.set_xticks(x)
        ax.set_xticklabels(['Accuracy', 'AUC-ROC', 'Precision', 'Recall', 'F1-Score'])
        ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=6)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1.1)
    
    def plot_roc_curves(self, ax):
        """กราฟ ROC Curves"""
        colors = {'Logistic Regression': '#FF6B6B', 'SVM': '#4ECDC4', 'LightGBM': '#45B7D1'}
        
        for data in self.comparison_data:
            fpr, tpr, _ = roc_curve(self.y_test, data['y_pred_proba'])
            roc_auc = auc(fpr, tpr)
            
            linestyle = '-' if data['has_fe'] else '--'
            fe_status = 'With FE' if data['has_fe'] else 'Without FE'
            label = f"{data['model_type']} ({fe_status}) (AUC = {roc_auc:.3f})"
            
            ax.plot(fpr, tpr, color=colors[data['model_type']], 
                   linestyle=linestyle, linewidth=2, label=label)
        
        ax.plot([0, 1], [0, 1], 'k--', alpha=0.5)
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title('ROC Curves Comparison')
        ax.legend(fontsize=6, loc='lower right')
        ax.grid(True, alpha=0.3)
    
    def plot_precision_recall_curves(self, ax):
        """กราฟ Precision-Recall Curves"""
        colors = {'Logistic Regression': '#FF6B6B', 'SVM': '#4ECDC4', 'LightGBM': '#45B7D1'}
        
        for data in self.comparison_data:
            precision, recall, _ = precision_recall_curve(self.y_test, data['y_pred_proba'])
            avg_precision = average_precision_score(self.y_test, data['y_pred_proba'])
            
            linestyle = '-' if data['has_fe'] else '--'
            fe_status = 'With FE' if data['has_fe'] else 'Without FE'
            label = f"{data['model_type']} ({fe_status}) (AP = {avg_precision:.3f})"
            
            ax.plot(recall, precision, color=colors[data['model_type']], 
                   linestyle=linestyle, linewidth=2, label=label)
        
        # Baseline
        baseline = np.sum(self.y_test) / len(self.y_test)
        ax.axhline(y=baseline, color='gray', linestyle='-.', alpha=0.7, 
                  label=f'Baseline = {baseline:.3f}')
        
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('Recall')
        ax.set_ylabel('Precision')
        ax.set_title('Precision-Recall Curves')
        ax.legend(fontsize=6, loc='lower right')
        ax.grid(True, alpha=0.3)
    
    def plot_confusion_matrix(self, ax, model_name, has_fe):
        """กราฟ Confusion Matrix"""
        if has_fe:
            if model_name in self.models_with_fe:
                cm = self.models_with_fe[model_name]['confusion_matrix']
                title = f'{model_name}\n(With Feature Engineering)'
        else:
            if model_name in self.models_without_fe:
                cm = self.models_without_fe[model_name]['confusion_matrix']
                title = f'{model_name}\n(Without Feature Engineering)'
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                   xticklabels=['No Default', 'Default'],
                   yticklabels=['No Default', 'Default'],
                   cbar=False)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
    
    def plot_fe_impact(self, ax):
        """กราฟผลกระทบของ Feature Engineering"""
        df = pd.DataFrame(self.comparison_data)
        
        # คำนวณการปรับปรุง
        improvements = []
        for model_type in ['Logistic Regression', 'SVM', 'LightGBM']:
            with_fe = df[(df['model_type'] == model_type) & (df['has_fe'] == True)]
            without_fe = df[(df['model_type'] == model_type) & (df['has_fe'] == False)]
            
            if not with_fe.empty and not without_fe.empty:
                improvement = {
                    'model': model_type,
                    'accuracy_improvement': (with_fe.iloc[0]['accuracy'] - without_fe.iloc[0]['accuracy']) * 100,
                    'auc_improvement': (with_fe.iloc[0]['auc_roc'] - without_fe.iloc[0]['auc_roc']) * 100,
                    'f1_improvement': (with_fe.iloc[0]['f1_score'] - without_fe.iloc[0]['f1_score']) * 100
                }
                improvements.append(improvement)
        
        if improvements:
            imp_df = pd.DataFrame(improvements)
            x = np.arange(len(imp_df))
            width = 0.25
            
            ax.bar(x - width, imp_df['accuracy_improvement'], width, label='Accuracy', alpha=0.8)
            ax.bar(x, imp_df['auc_improvement'], width, label='AUC-ROC', alpha=0.8)
            ax.bar(x + width, imp_df['f1_improvement'], width, label='F1-Score', alpha=0.8)
            
            ax.set_xlabel('Models')
            ax.set_ylabel('Improvement (%)')
            ax.set_title('Feature Engineering Impact\n(% Improvement)')
            ax.set_xticks(x)
            ax.set_xticklabels(imp_df['model'], rotation=45)
            ax.legend()
            ax.grid(True, alpha=0.3)
            ax.axhline(y=0, color='black', linestyle='-', alpha=0.5)
    
    def plot_performance_radar_direct(self, ax):
        """กราฟ Radar Chart เปรียบเทียบประสิทธิภาพ (สำหรับ GridSpec)"""
        df = pd.DataFrame(self.comparison_data)
        metrics = ['accuracy', 'auc_roc', 'precision', 'recall', 'f1_score']
        
        # คำนวณค่าเฉลี่ยของแต่ละกลุ่ม
        with_fe_avg = df[df['has_fe'] == True][metrics].mean()
        without_fe_avg = df[df['has_fe'] == False][metrics].mean()
        
        # สร้าง angles สำหรับ radar chart
        angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
        angles += angles[:1]  # ปิด circle
        
        # เพิ่มค่าแรกไปท้ายเพื่อปิด circle
        with_fe_values = with_fe_avg.tolist() + [with_fe_avg.iloc[0]]
        without_fe_values = without_fe_avg.tolist() + [without_fe_avg.iloc[0]]
        
        ax.plot(angles, with_fe_values, 'o-', linewidth=2, label='With FE', color='#FF6B6B')
        ax.fill(angles, with_fe_values, alpha=0.25, color='#FF6B6B')
        
        ax.plot(angles, without_fe_values, 'o-', linewidth=2, label='Without FE', color='#4ECDC4')
        ax.fill(angles, without_fe_values, alpha=0.25, color='#4ECDC4')
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(['Acc', 'AUC', 'Pre', 'Rec', 'F1'], fontsize=7)
        ax.set_ylim(0, 1)
        ax.set_title('Performance\nRadar Chart', fontsize=9, y=1.05)
        ax.legend(loc='upper right', bbox_to_anchor=(1.2, 1.0), fontsize=6)
    
    def plot_summary_table(self, ax):
        """ตารางสรุปผลลัพธ์"""
        ax.axis('off')
        
        df = pd.DataFrame(self.comparison_data)
        
        # สร้างตารางสรุป
        summary_data = []
        for model_type in ['Logistic Regression', 'SVM', 'LightGBM']:
            with_fe = df[(df['model_type'] == model_type) & (df['has_fe'] == True)]
            without_fe = df[(df['model_type'] == model_type) & (df['has_fe'] == False)]
            
            if not with_fe.empty and not without_fe.empty:
                row = {
                    'Model': model_type,
                    'Accuracy (With FE)': f"{with_fe.iloc[0]['accuracy']:.4f}",
                    'Accuracy (Without FE)': f"{without_fe.iloc[0]['accuracy']:.4f}",
                    'AUC (With FE)': f"{with_fe.iloc[0]['auc_roc']:.4f}",
                    'AUC (Without FE)': f"{without_fe.iloc[0]['auc_roc']:.4f}",
                    'F1 (With FE)': f"{with_fe.iloc[0]['f1_score']:.4f}",
                    'F1 (Without FE)': f"{without_fe.iloc[0]['f1_score']:.4f}"
                }
                summary_data.append(row)
        
        if summary_data:
            summary_df = pd.DataFrame(summary_data)
            
            # สร้างตาราง
            table = ax.table(cellText=summary_df.values,
                           colLabels=summary_df.columns,
                           cellLoc='center',
                           loc='center',
                           bbox=[0, 0, 1, 1])
            
            table.auto_set_font_size(False)
            table.set_fontsize(7)
            table.scale(1, 1.5)
            
            # ปรับสีหัวตาราง
            for i in range(len(summary_df.columns)):
                table[(0, i)].set_facecolor('#4ECDC4')
                table[(0, i)].set_text_props(weight='bold')
        
        ax.set_title('Summary Comparison Table', fontsize=10, fontweight='bold', pad=15)
    
    def print_detailed_comparison(self):
        """พิมพ์การเปรียบเทียบแบบละเอียด"""
        print("\n" + "="*80)
        print("🔥 DETAILED FEATURE ENGINEERING IMPACT ANALYSIS 🔥")
        print("="*80)
        
        df = pd.DataFrame(self.comparison_data)
        
        for model_type in ['Logistic Regression', 'SVM', 'LightGBM']:
            print(f"\n📊 {model_type}:")
            print("-" * 50)
            
            with_fe = df[(df['model_type'] == model_type) & (df['has_fe'] == True)]
            without_fe = df[(df['model_type'] == model_type) & (df['has_fe'] == False)]
            
            if not with_fe.empty and not without_fe.empty:
                print(f"  Accuracy:  {without_fe.iloc[0]['accuracy']:.4f} → {with_fe.iloc[0]['accuracy']:.4f} "
                      f"({(with_fe.iloc[0]['accuracy'] - without_fe.iloc[0]['accuracy'])*100:+.2f}%)")
                
                print(f"  AUC-ROC:   {without_fe.iloc[0]['auc_roc']:.4f} → {with_fe.iloc[0]['auc_roc']:.4f} "
                      f"({(with_fe.iloc[0]['auc_roc'] - without_fe.iloc[0]['auc_roc'])*100:+.2f}%)")
                
                print(f"  F1-Score:  {without_fe.iloc[0]['f1_score']:.4f} → {with_fe.iloc[0]['f1_score']:.4f} "
                      f"({(with_fe.iloc[0]['f1_score'] - without_fe.iloc[0]['f1_score'])*100:+.2f}%)")
        
        # หาโมเดลที่ดีที่สุด
        print(f"\n🏆 BEST MODELS:")
        print("-" * 50)
        
        best_with_fe = df[df['has_fe'] == True].loc[df[df['has_fe'] == True]['f1_score'].idxmax()]
        best_without_fe = df[df['has_fe'] == False].loc[df[df['has_fe'] == False]['f1_score'].idxmax()]
        
        print(f"  Best with FE:    {best_with_fe['model']} (F1: {best_with_fe['f1_score']:.4f})")
        print(f"  Best without FE: {best_without_fe['model']} (F1: {best_without_fe['f1_score']:.4f})")
        
        print("\n" + "="*80)

def main():
    print("🚀 เริ่มต้นการเปรียบเทียบโมเดลแบบครบถ้วน...")
    
    # สร้าง instance
    comparison = ModelComparison()
    
    # โหลดโมเดลทั้งหมด
    comparison.load_models()
    
    # สกัดข้อมูล metrics
    comparison.extract_metrics()
    
    # สร้างกราฟเปรียบเทียบครบถ้วน
    comparison.create_comprehensive_comparison()
    
    # พิมพ์การเปรียบเทียบแบบละเอียด
    comparison.print_detailed_comparison()
    
    print("\n✅ การเปรียบเทียบครบถ้วนเสร็จสิ้น!")
    print("💾 ไฟล์ที่สร้าง: results/comprehensive_model_comparison.png")

if __name__ == "__main__":
    main()
