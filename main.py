import argparse
import os
import sys
import yaml
import json
import pandas as pd
from src.data_loader import load_main_dataset, load_variable_lists, get_data_subsets, get_targets
from src.preprocessing import (check_normality, apply_yeo_johnson, handle_outliers, 
                               standardize_data, vif_filter)
from src.evaluation import auto_analysis
from src.visualization import (plot_roc_curves, plot_confusion_matrix, 
                               plot_correlation_heatmap, plot_reduced_dim)
from src.utils import ensure_dir, save_pickle

def main():
    parser = argparse.ArgumentParser(description='ML Pipeline for Primate Classification')
    
    # Data arguments
    parser.add_argument('--data_path', type=str, default='data/raw/BDD_microexture_cercos_LM.xlsx')
    parser.add_argument('--variables_dir', type=str, default='data/variables')
    
    # Execution arguments
    parser.add_argument('--model', type=str, default='LDA', help="Model name or 'ALL' to run all supported models")
    parser.add_argument('--dataset', type=str, default='all', choices=['iso', 'ssfa', 'extra', 'all'])
    parser.add_argument('--target', type=str, default='both', choices=['group', 'species', 'both'])
    parser.add_argument('--cv_method', type=str, default='loocv', choices=['loocv', 'kfold'])
    parser.add_argument('--vif_threshold', type=float, default=2.0)
    
    # Output arguments
    parser.add_argument('--output_dir', type=str, default='results')
    parser.add_argument('--checkpoint_dir', type=str, default='models')
    
    # Flags
    parser.add_argument('--plots', action='store_true', help="Enable figure generation (ROC, CM)")
    parser.add_argument('--config', type=str, help='Path to a YAML config file with hyperparams')

    args = parser.parse_args()
    
    # 1. Setup
    ensure_dir(args.output_dir)
    ensure_dir(args.checkpoint_dir)
    
    # List of all supported models
    SUPPORTED_MODELS = ['LDA', 'QDA', 'RF', 'LogReg', 'LogReg_Lasso', 'LogReg_ElasticNet', 'NB', 'SVM', 'XGB', 'NGB', 'LDA_LogReg']
    
    if args.model.upper() == 'ALL':
        models_to_run = SUPPORTED_MODELS
    else:
        # Support comma-separated list or single model
        models_to_run = [m.strip() for m in args.model.split(',')]
        for m in models_to_run:
            if m not in SUPPORTED_MODELS:
                print(f"Error: Model '{m}' is not supported. Choose from {SUPPORTED_MODELS} or 'ALL'.")
                sys.exit(1)
    
    # 2. Load Data
    print("Loading data...")
    df = load_main_dataset(args.data_path)
    var_lists = load_variable_lists(args.variables_dir)
    subsets = get_data_subsets(df, var_lists)
    y_group, y_species = get_targets(df)
    
    # 3. Preprocessing
    print("Preprocessing data...")
    processed_subsets = {}
    
    # Select datasets to process
    datasets_to_process = list(subsets.keys()) if args.dataset == 'all' else [args.dataset]
        
    for name in datasets_to_process:
        ds = subsets[name]
        features = ds.select_dtypes(include=[float, int])
        metadata = ds.select_dtypes(exclude=[float, int])
        
        non_normals = check_normality(features, method='anderson')
        features_t = apply_yeo_johnson(features, columns=non_normals)
        
        ds_t = pd.concat([metadata, features_t], axis=1)
        ds_filt, outliers = handle_outliers(ds_t)
        
        filt_features = ds_filt.select_dtypes(include=[float, int])
        filt_metadata = ds_filt.select_dtypes(exclude=[float, int])
        features_std = standardize_data(filt_features)
        
        ds_final = pd.concat([filt_metadata, features_std], axis=1)
        processed_subsets[name] = ds_final
        
        if args.vif_threshold > 0:
            vif_features = vif_filter(features_std, threshold=args.vif_threshold)
            ds_vif = pd.concat([filt_metadata, vif_features], axis=1)
            processed_subsets[f"{name}_vif"] = ds_vif

    # 4. Define Targets
    targets = {}
    if args.target in ['group', 'both']:
        targets['group'] = y_group
    if args.target in ['species', 'both']:
        targets['species'] = y_species
        
    # 5. Load Hyperparams
    hyperparams = None
    if args.config:
        with open(args.config, 'r') as f:
            hyperparams = yaml.safe_load(f)
            
    # 6. Evaluation Loop
    all_results = {}
    
    # filter subsets to only those requested for the run
    run_datasets = {}
    for name in processed_subsets:
        # Include if base dataset was requested OR it's a VIF version of a requested base
        base_name = name.replace("_vif", "")
        if args.dataset == 'all' or base_name == args.dataset:
            run_datasets[name] = processed_subsets[name]

    for model_name in models_to_run:
        print(f"\n{'='*40}")
        print(f"Running model: {model_name}")
        print(f"{'='*40}")
        
        results = auto_analysis(
            model_name=model_name,
            datasets=run_datasets,
            targets=targets,
            loocv=(args.cv_method == 'loocv'),
            hyperparams=hyperparams,
            save_checkpoints=True,
            checkpoint_path=args.checkpoint_dir
        )
        all_results[model_name] = results
        
        # 7. Optional Visualization
        if args.plots:
            print(f"Generating plots for {model_name}...")
            for ds_name, target_results in results.items():
                for target_name, metrics in target_results.items():
                    plot_roc_curves(metrics, model_name, ds_name, target_name, output_dir=os.path.join(args.output_dir, 'figures'))
                    plot_confusion_matrix(metrics, model_name, ds_name, target_name, output_dir=os.path.join(args.output_dir, 'figures'))

    # 8. Save Aggregated Metrics (Summary)
    # We want a summary table similar to the original notebook output
    summary_data = []
    for model_name, model_res in all_results.items():
        for ds_name, target_res in model_res.items():
            for target_name, metrics in target_res.items():
                summary_data.append({
                    'Model': model_name,
                    'Dataset': ds_name,
                    'Target': target_name,
                    'Accuracy': metrics['accuracy'],
                    'Kappa': metrics['kappa'],
                    'AUC-ROC': metrics['auc_roc']
                })
    
    summary_df = pd.DataFrame(summary_data)
    summary_csv = os.path.join(args.output_dir, "summary_metrics.csv")
    summary_df.to_csv(summary_csv, index=False)
    print(f"\nSummary metrics saved to {summary_csv}")
    
    # Save full results dictionary
    results_path = os.path.join(args.output_dir, "full_results.pkl")
    save_pickle(all_results, results_path)
    print(f"Full results saved to {results_path}")
    print("\nPipeline completed successfully.")

if __name__ == "__main__":
    main()
