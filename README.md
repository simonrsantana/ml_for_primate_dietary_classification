# Primate Classification ML Pipeline

This repository contains a modular Machine Learning pipeline for classifying primate samples based on dental microtexture data.

## Project Structure

```
.
├── configs/            # Configuration files (YAML)
├── data/
│   ├── raw/            # Raw Excel data
│   ├── variables/      # Text files with variable lists
│   └── processed/      # Processed datasets (Pickle)
├── models/             # Model checkpoints and parameters
├── notebooks/          # Jupyter notebooks for interactive analysis
├── results/
│   ├── figures/        # Generated plots (ROC, Confusion Matrix, etc.)
│   └── results_*.pkl   # Saved evaluation metrics
├── src/                # Core source code
│   ├── data_loader.py  # Data ingestion
│   ├── preprocessing.py # Data transformations and cleaning
│   ├── models.py       # Model factory and checkpointing
│   ├── evaluation.py   # Cross-validation and metrics
│   ├── visualization.py # Plotting functions
│   └── utils.py        # Generic helpers
├── main.py             # CLI entry point
└── README.md
```

## Setup

Ensure you have Python 3.11+ installed. Install dependencies:

```bash
pip install pandas numpy matplotlib seaborn scipy scikit-learn xgboost ngboost pyyaml
```

## Usage

### Command Line Interface (CLI)

You can run the full pipeline from the command line:

```bash
# Run LDA on all variable subsets
python main.py --model LDA --dataset all --target both

# Run Logistic Regression with Lasso using a config file for hyperparameters
python main.py --model LogReg_Lasso --config configs/default_config.yaml
```

**Available CLI Flags:**
- `--model`: Model to use (LDA, QDA, RF, LogReg, LogReg_Lasso, LogReg_ElasticNet, NB, SVM, XGB, NGB).
- `--dataset`: Variable subset (iso, ssfa, extra, all).
- `--target`: Classification target (group, species, both).
- `--config`: Path to a YAML file with hyperparameters.
- `--no_plots`: Disable plot generation.

### Jupyter Notebook

For an interactive tutorial and step-by-step analysis, see:
`notebooks/pipeline_usage_example.ipynb`

## Features

- **Preprocessing**: Automatic normality testing (Anderson-Darling) and transformation (Yeo-Johnson), outlier removal, and standardization.
- **Dimensionality Reduction**: Support for PCA and LDA visualization.
- **Evaluation**: Robust Leave-One-Out Cross-Validation (LOOCV) or K-Fold CV.
- **Checkpointing**: Every run saves model parameters and hyperparameters to the `models/` directory.
- **Visualization**: Automatic generation of ROC curves and Confusion Matrices.
