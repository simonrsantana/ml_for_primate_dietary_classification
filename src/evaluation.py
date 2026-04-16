import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneOut, KFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, cohen_kappa_score, roc_auc_score, roc_curve, confusion_matrix
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm
from .models import get_model, save_model_checkpoint

def cross_validation(X, y, model_name=None, loocv=True, folds=5, hyperparams=None, random_seed=123):
    """Performs cross-validation for a given model."""
    np.random.seed(random_seed)
    
    if loocv:
        cv = LeaveOneOut()
    else:
        cv = KFold(n_splits=folds, shuffle=True, random_state=random_seed)
        
    y_true_values = []
    y_predicted_values = []
    probabilities = []
    
    # Universal label encoding to avoid mixed types (string vs number)
    le = LabelEncoder()
    y_encoded = pd.Series(le.fit_transform(y), index=y.index)
    class_names = le.classes_
        
    for train_index, val_index in tqdm(cv.split(X, y_encoded), total=cv.get_n_splits(X, y_encoded), desc=f"CV {model_name}"):
        X_train, X_val = X.iloc[train_index], X.iloc[val_index]
        y_train, y_val = y_encoded.iloc[train_index], y_encoded.iloc[val_index]
        
        # Instantiate model fresh for each fold with n_classes
        model = get_model(model_name, hyperparams=hyperparams, n_classes=len(class_names))
        
        # Fit and predict - use .values to avoid issues with pandas indices
        model.fit(X_train.values, y_train.values)
        
        # Consistent integer prediction
        if hasattr(model, 'predict_proba') and (model_name != 'SVM' or getattr(model, 'probability', False)):
            y_pred_proba = model.predict_proba(X_val.values)
            y_pred = np.argmax(y_pred_proba, axis=1)
        else:
            y_pred_proba = None
            y_pred = model.predict(X_val.values)
            
        y_true_values.extend(y_val)
        y_predicted_values.extend(y_pred)
        
        if y_pred_proba is not None:
            probabilities.extend(y_pred_proba)
        else:
            probabilities.extend([None]*len(y_val))
            
    # Compute metrics using the encoded integers and original class names
    metrics = compute_classification_metrics(y_true_values, y_predicted_values, probabilities, class_names)
    return metrics

def compute_classification_metrics(y_true, y_pred, y_pred_proba=None, class_names=None):
    """Computes various classification metrics."""
    # Convert to numpy arrays for safety
    y_true_arr = np.array(y_true)
    y_pred_arr = np.array(y_pred)
    
    if class_names is None:
        class_names = np.unique(y_true_arr)
    
    accuracy = accuracy_score(y_true_arr, y_pred_arr)
    
    acc_per_class = {}
    for i, name in enumerate(class_names):
        mask = (y_true_arr == i)
        if np.sum(mask) > 0:
            acc_per_class[str(name)] = accuracy_score(y_true_arr[mask], y_pred_arr[mask])
        else:
            acc_per_class[str(name)] = 0.0
            
    precision = precision_score(y_true_arr, y_pred_arr, average=None, zero_division=0)
    recall = recall_score(y_true_arr, y_pred_arr, average=None, zero_division=0)
    f1 = f1_score(y_true_arr, y_pred_arr, average=None, zero_division=0)
    kappa = cohen_kappa_score(y_true_arr, y_pred_arr)
    cm = confusion_matrix(y_true_arr, y_pred_arr)
    
    auc_roc = None
    fpr, tpr = None, None
    
    if y_pred_proba is not None and all(p is not None for p in y_pred_proba):
        y_pred_proba_arr = np.array(y_pred_proba)
        try:
            auc_roc = roc_auc_score(y_true_arr, y_pred_proba_arr, multi_class='ovr')
            fpr = {}
            tpr = {}
            for i, name in enumerate(class_names):
                fpr[str(name)], tpr[str(name)], _ = roc_curve((y_true_arr == i).astype(int), y_pred_proba_arr[:, i])
        except Exception:
            pass
            
    return {
        'accuracy': accuracy,
        'accuracy_per_class': acc_per_class,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'kappa': kappa,
        'confusion_matrix': cm,
        'auc_roc': auc_roc,
        'fpr': fpr,
        'tpr': tpr,
        'class_names': [str(c) for c in class_names]
    }

def auto_analysis(model_name, datasets, targets, loocv=True, hyperparams=None, save_checkpoints=True, checkpoint_path='models'):
    """Automated analysis over multiple datasets and targets."""
    results = {}
    
    for ds_name, ds_df in datasets.items():
        results[ds_name] = {}
        # Remove metadata cols to get features
        X = ds_df.select_dtypes(include=[np.number])
        
        for target_name, y in targets.items():
            print(f"Running {model_name} on {ds_name} for {target_name}...")
            
            # Match index to ensure we have same rows (after outliers removal)
            y_matched = y.reindex(X.index).dropna()
            X_matched = X.reindex(y_matched.index)
            
            metrics = cross_validation(X_matched, y_matched, model_name=model_name, loocv=loocv, hyperparams=hyperparams)
            results[ds_name][target_name] = metrics
            
            if save_checkpoints:
                # To save a representative model, fit on full matched data
                le = LabelEncoder()
                y_to_fit = le.fit_transform(y_matched)
                model = get_model(model_name, hyperparams=hyperparams, n_classes=len(le.classes_))
                
                model.fit(X_matched.values, y_to_fit)
                save_model_checkpoint(model, model_name, ds_name, target_name, checkpoint_path)
                
    return results
