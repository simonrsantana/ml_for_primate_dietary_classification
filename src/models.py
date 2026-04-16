from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn import svm
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from ngboost import NGBClassifier
from ngboost.distns import k_categorical
from ngboost.learners import default_tree_learner
import os
import json
import pickle
import numpy as np

class LDALogReg:
    """Custom model that fits LDA and then Logistic Regression on top of it."""
    def __init__(self, **kwargs):
        self.lda = None
        self.logreg = None
        self.kwargs = kwargs

    def fit(self, X, y):
        n_classes = len(np.unique(y))
        self.lda = LinearDiscriminantAnalysis(n_components=min(n_classes - 1, X.shape[1]))
        X_lda = self.lda.fit_transform(X, y)
        # As per original code, it takes only the first component? 
        # "X_train_lda = lda.fit_transform(X_train, y_train).iloc[:,0:1]"
        # I'll use only the first column if it exists.
        X_lda_input = X_lda[:, 0:1] if X_lda.shape[1] > 0 else X_lda
        
        self.logreg = LogisticRegression(multi_class='multinomial', solver='lbfgs', max_iter=1000)
        self.logreg.fit(X_lda_input, y)
        return self

    def predict(self, X):
        X_lda = self.lda.transform(X)
        X_lda_input = X_lda[:, 0:1] if X_lda.shape[1] > 0 else X_lda
        return self.logreg.predict(X_lda_input)

    def predict_proba(self, X):
        X_lda = self.lda.transform(X)
        X_lda_input = X_lda[:, 0:1] if X_lda.shape[1] > 0 else X_lda
        return self.logreg.predict_proba(X_lda_input)

    def get_params(self, deep=True):
        return self.kwargs

def get_model(model_name, hyperparams=None, n_classes=None):
    """Factory function for models."""
    if hyperparams is None:
        hyperparams = {}
    else:
        # Deep copy to avoid mutating the original config
        hyperparams = hyperparams.copy()
    
    # Extract model-specific hyperparams from the config dictionary if present
    if model_name in hyperparams:
        model_params = hyperparams[model_name].copy()
    else:
        model_params = {}
        
    if model_name == 'LDA':
        return LinearDiscriminantAnalysis(**model_params)
    elif model_name == 'QDA':
        return QuadraticDiscriminantAnalysis(**model_params)
    elif model_name == 'RF':
        return RandomForestClassifier(**model_params)
    elif model_name == 'LogReg':
        return LogisticRegression(**model_params)
    elif model_name == 'LogReg_Lasso':
        model_params['penalty'] = 'l1'
        model_params.setdefault('solver', 'saga')
        model_params.setdefault('max_iter', 10000)
        model_params.setdefault('C', 1.0)
        return LogisticRegression(**model_params)
    elif model_name == 'LogReg_ElasticNet':
        model_params['penalty'] = 'elasticnet'
        model_params.setdefault('solver', 'saga')
        model_params.setdefault('max_iter', 10000)
        model_params.setdefault('C', 1.0)
        model_params.setdefault('l1_ratio', 0.5)
        return LogisticRegression(**model_params)
    elif model_name == 'NB':
        return GaussianNB(**model_params)
    elif model_name == 'SVM':
        return svm.SVC(**model_params)
    elif model_name == 'XGB':
        return XGBClassifier(**model_params)
    elif model_name == 'NGB':
        if n_classes is not None:
            model_params['Dist'] = k_categorical(n_classes)
        # Default natural_gradient to False for robustness in multi-class
        model_params.setdefault('natural_gradient', False)
        return NGBClassifier(verbose=False, **model_params)
    elif model_name == 'LDA_LogReg':
        return LDALogReg(**model_params)
    else:
        raise ValueError(f"Unknown model: {model_name}")

def save_model_checkpoint(model, model_name, dataset_name, target_name, path):
    """Saves model object and hyperparameters."""
    os.makedirs(path, exist_ok=True)
    
    # Save the model object (contains learned parameters)
    model_file = os.path.join(path, f"{model_name}_{dataset_name}_{target_name}.pkl")
    with open(model_file, 'wb') as f:
        pickle.dump(model, f)
        
    # Save configuration hyperparameters
    if hasattr(model, 'get_params'):
        params = model.get_params()
        params_file = os.path.join(path, f"{model_name}_{dataset_name}_{target_name}_params.json")
        serializable_params = {}
        for k, v in params.items():
            try:
                json.dumps(v)
                serializable_params[k] = v
            except:
                serializable_params[k] = str(v)
        with open(params_file, 'w') as f:
            json.dump(serializable_params, f, indent=4)
