import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import shapiro, anderson, kstest
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.preprocessing import StandardScaler

def check_normality(df, alpha=0.05, method='shapiro'):
    """Checks normality of variables in a DataFrame."""
    count = 0
    non_gaussians = []
    
    for col in df.columns:
        if method == 'shapiro':
            _, p = shapiro(df[col])
        elif method == 'anderson':
            result = anderson(df[col])
            stat = result.statistic
            # Get the critical value for alpha (roughly)
            # anderson critical_values are for [15%, 10%, 5%, 2.5%, 1%]
            cv_map = {0.15: 0, 0.10: 1, 0.05: 2, 0.025: 3, 0.01: 4}
            idx = cv_map.get(alpha, 2)
            critical_value = result.critical_values[idx]
            if stat > critical_value:
                p = 0.0 # Just to mark as non-gaussian
            else:
                p = 1.0
        elif method == 'kstest':
            _, p = kstest(df[col], 'norm', args=(df[col].mean(), df[col].std()))
        else:
            raise ValueError(f"Unsupported method: {method}")
            
        if p < alpha:
            non_gaussians.append(col)
            count += 1
            
    # print(f'Proportion of non-Gaussian variables: {count / df.shape[1]:.2f}')
    return non_gaussians

def apply_yeo_johnson(df, columns=None):
    """Applies Yeo-Johnson transformation to specified columns."""
    df_transformed = df.copy()
    if columns is None:
        columns = df.columns
        
    for col in columns:
        transformed, _ = stats.yeojohnson(df_transformed[col])
        df_transformed[col] = transformed
        
    return df_transformed

def apply_box_cox(df, columns=None):
    """Applies Box-Cox transformation to specified columns."""
    df_transformed = df.copy()
    if columns is None:
        columns = df.columns
        
    for col in columns:
        # Box-Cox requires positive values
        if (df_transformed[col] <= 0).any():
            continue
        transformed, _ = stats.boxcox(df_transformed[col])
        df_transformed[col] = transformed
        
    return df_transformed

def handle_outliers(df, cutoff=3.0):
    """Removes outliers based on Z-score."""
    z = np.abs(stats.zscore(df.select_dtypes(include=[np.number])))
    # Fill NaN from constant columns with 0
    z = np.nan_to_num(z)
    mask = (z < cutoff).all(axis=1)
    df_filtered = df[mask]
    outliers_removed = df.index.difference(df_filtered.index)
    return df_filtered, outliers_removed

def vif_filter(df, threshold=2.0):
    """Filters variables based on Variance Inflation Factor."""
    # Work with numerical columns only
    df_num = df.select_dtypes(include=[np.number]).copy()
    df_num['const'] = 1
    
    variables = list(range(df_num.shape[1]))
    dropped = True
    
    while dropped:
        dropped = False
        # Calculate VIF for each variable except 'const'
        vifs = [variance_inflation_factor(df_num.iloc[:, variables].values, ix)
                for ix in range(df_num.iloc[:, variables].shape[1])]
        
        # Don't consider constant for removal
        max_vif = max(vifs[:-1])
        if max_vif > threshold:
            max_idx = vifs.index(max_vif)
            # print(f"Dropping variable {df_num.iloc[:, variables].columns[max_idx]} with VIF {max_vif}")
            del variables[max_idx]
            dropped = True
            
    # Return original df with only selected variables
    selected_cols = df_num.columns[variables[:-1]].tolist()
    return df[selected_cols]

def standardize_data(df):
    """Standardizes numerical variables (mean=0, std=1)."""
    df_std = df.copy()
    num_cols = df_std.select_dtypes(include=[np.number]).columns
    scaler = StandardScaler()
    df_std[num_cols] = scaler.fit_transform(df_std[num_cols])
    return df_std
