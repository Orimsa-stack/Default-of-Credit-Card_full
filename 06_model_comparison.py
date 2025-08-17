# ======================================================
# Credit Default Prediction - Model Comparison
# สรุปและเปรียบเทียบผลการทำงานของโมเดล
# ======================================================

import pickle
import pandas as pd
import matplotlib.pyplot as plt

# Function to load results from pickle files
def load_results(filename):
    with open(filename, 'rb') as f:
        return pickle.load(f)

# Load model results
logistic_results = load_results('models/with_features/logistic_regression_model.pkl')
svm_results = load_results('models/with_features/svm_model.pkl')
lightgbm_results = load_results('models/with_features/lightgbm_model.pkl')

# Compare results
models = {
    'Logistic Regression': logistic_results,
    'SVM': svm_results,
    'LightGBM': lightgbm_results
}

comparison_df = pd.DataFrame({
    'Model': models.keys(),
    'Test Accuracy': [model['test_accuracy'] for model in models.values()],
    'Test AUC-ROC': [model['test_auc'] for model in models.values()],
    'F1-Score': [model['classification_report']['1']['f1-score'] for model in models.values()]
})

print("📊 Comparison of Model Performance:")
print(comparison_df)

# Plot comparison
plt.figure(figsize=(10, 5))
plt.title('Model Comparison')
plt.plot(comparison_df['Model'], comparison_df['Test Accuracy'], label='Test Accuracy', marker='o')
plt.plot(comparison_df['Model'], comparison_df['Test AUC-ROC'], label='Test AUC-ROC', marker='o')
plt.plot(comparison_df['Model'], comparison_df['F1-Score'], label='F1-Score', marker='o')
plt.ylim([0, 1])
plt.ylabel('Score')
plt.xlabel('Model')
plt.legend()
plt.grid(True)
plt.show()
