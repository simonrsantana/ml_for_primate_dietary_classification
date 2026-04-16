import pandas as pd
import numpy as np
import os

def load_main_dataset(file_path):
    """Loads the main dataset (Excel)."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset file not found: {file_path}")
    df = pd.read_excel(file_path)
    return df

def load_variable_lists(variables_dir):
    """Loads variable lists from text files in the variables directory."""
    variable_lists = {}
    
    mapping = {
        'iso': 'iso_variables.txt',
        'ssfa': 'ssfa_variables.txt',
        'extra': 'extra_variables.txt',
        'target': 'target_variables.txt'
    }
    
    for key, filename in mapping.items():
        path = os.path.join(variables_dir, filename)
        if not os.path.exists(path):
            print(f"Warning: Variable file not found: {path}")
            continue
            
        sep = "," if key == "target" else " "
        try:
            vars_list = pd.read_table(path, sep=sep, header=None).values[0]
            variable_lists[key] = vars_list
        except Exception as e:
            print(f"Error reading {path}: {e}")
            
    return variable_lists

def get_data_subsets(df, variable_lists):
    """Splits the dataset into subsets based on the variable lists."""
    iso_vars = variable_lists.get('iso', [])
    ssfa_vars = variable_lists.get('ssfa', [])
    extra_vars = variable_lists.get('extra', [])
    
    all_vars = np.unique(np.concatenate([iso_vars, ssfa_vars, extra_vars]))
    
    base_cols = ['GENNUS GROUP', 'SPECIES ', 'SPECIMEN']
    
    def get_subset(vars_to_keep):
        cols = [col for col in df.columns if col in vars_to_keep]
        # Remove variable 'FDimen' if present in subsets (as per original code)
        if 'FDimen' in cols:
            cols.remove('FDimen')
        return df[base_cols + cols]

    subsets = {
        'iso': get_subset(iso_vars),
        'ssfa': get_subset(ssfa_vars),
        'extra': get_subset(extra_vars),
        'all': get_subset(all_vars)
    }
    
    return subsets

def get_targets(df):
    """Extracts target variables (groups and species)."""
    # Assuming group is col 0 and species is col 1, based on original code.
    # However, it's safer to use names if available.
    y_group = df['GENNUS GROUP']
    y_species = df['SPECIES ']
    return y_group, y_species
