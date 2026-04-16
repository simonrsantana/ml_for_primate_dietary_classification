import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os
from sklearn.metrics import auc
from .preprocessing import standardize_data
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

def plot_roc_curves(metrics, model_name, dataset_name, target_name, output_dir='results/figures'):
    """Plots ROC curves for each class and the mean ROC."""
    if metrics['auc_roc'] is None:
        print(f"Skipping ROC plot for {model_name} as AUC-ROC is not available.")
        return
        
    plt.figure(figsize=(6, 5))
    class_names = metrics['class_names']
    fpr_dict = metrics['fpr']
    tpr_dict = metrics['tpr']
    
    # Calculate mean ROC
    mean_fpr = np.linspace(0, 1, 100)
    tprs = []
    
    for name in class_names:
        plt.plot(fpr_dict[name], tpr_dict[name], label=f"{name}", alpha=0.3)
        tprs.append(np.interp(mean_fpr, fpr_dict[name], tpr_dict[name]))
        
    mean_tpr = np.mean(tprs, axis=0)
    mean_auc = auc(mean_fpr, mean_tpr)
    
    plt.plot(mean_fpr, mean_tpr, color='black', label=f'Mean ROC (AUC = {mean_auc:.2f})', lw=2)
    plt.fill_between(mean_fpr, 0, mean_tpr, color='gray', alpha=0.1)
    
    plt.plot([0, 1], [0, 1], linestyle='--', color='red', alpha=0.5)
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curves: {model_name} on {dataset_name} ({target_name})')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, f"ROC_{model_name}_{dataset_name}_{target_name}.pdf")
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()

def plot_confusion_matrix(metrics, model_name, dataset_name, target_name, output_dir='results/figures'):
    """Plots the confusion matrix."""
    cm = metrics['confusion_matrix']
    class_names = metrics['class_names']
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title(f'Confusion Matrix: {model_name} on {dataset_name} ({target_name})')
    
    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, f"CM_{model_name}_{dataset_name}_{target_name}.pdf")
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()

def plot_correlation_heatmap(df, title, output_dir='results/figures'):
    """Plots a correlation heatmap for a subset of data."""
    # Only use numerical columns
    df_num = df.select_dtypes(include=[np.number])
    corr = df_num.corr()
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(corr, cmap='coolwarm', center=0, annot=False)
    plt.title(f'Correlation Heatmap: {title}')
    
    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, f"Corr_{title.replace(' ', '_')}.pdf")
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()

def plot_reduced_dim(df, target_col, method='pca', output_dir='results/figures'):
    """Plots PCA or LDA results."""
    # Separate features and target
    X = df.select_dtypes(include=[np.number])
    y = df[target_col]
    
    # Standardize first
    scaler = standardize_data(X)
    X_std = scaler
    
    if method == 'pca':
        reducer = PCA(n_components=2)
        X_red = reducer.fit_transform(X_std)
        explained_var = reducer.explained_variance_ratio_
        labels = [f'PC1 ({explained_var[0]:.2%})', f'PC2 ({explained_var[1]:.2%})']
    elif method == 'lda':
        reducer = LinearDiscriminantAnalysis(n_components=2)
        X_red = reducer.fit_transform(X_std, y)
        labels = ['LD1', 'LD2']
    else:
        raise ValueError("Method must be 'pca' or 'lda'")
        
    plt.figure(figsize=(10, 8))
    sns.scatterplot(x=X_red[:, 0], y=X_red[:, 1], hue=y, palette='viridis', s=100, alpha=0.7)
    plt.xlabel(labels[0])
    plt.ylabel(labels[1])
    plt.title(f'{method.upper()} Reduction - Grouped by {target_col}')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, f"{method.upper()}_{target_col.replace(' ', '_')}.pdf")
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
