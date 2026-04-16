# Machine Learning for Dietary Classification from Dental Microtexture

This repository provides the Python implementation for the methodology described in the article: **"Machine Learning Approaches to Dietary Classification from Dental Microtexture in Primates"**.

The pipeline is designed to automate the classification of primate samples into dietary groups and species using dental microtexture (DMT) data. It handles the full analytical workflow—from preprocessing and feature engineering to model evaluation and visualization.

## Getting Started

### Prerequisites
The code is tested with **Python 3.11.7**. Key dependencies include:
* `scikit-learn`, `xgboost`, `ngboost` (Modeling)
* `pandas`, `numpy`, `scipy` (Data processing)
* `statsmodels` (Statistical testing)
* `matplotlib`, `seaborn` (Visualization)

Install all requirements via pip:
```bash
pip install -r requirements.txt
```

### Quick Start
To reproduce the analysis using the default Linear Discriminant Analysis (LDA) model:
```bash
python3 main.py --model LDA --dataset all --target both
```

To run a more complex model like an ElasticNet Logistic Regression using a specific configuration:
```bash
python3 main.py --model LogReg_ElasticNet --config configs/default_config.yaml
```

## Pipeline Overview

The `main.py` script executes the following sequence:
1.  **Data Ingestion**: Loads raw DMT data and expert-curated variable lists.
2.  **Preprocessing**: Performs Anderson-Darling normality tests, applies Yeo-Johnson transformations where necessary, filters outliers (3σ), and standardizes features.
3.  **VIF Filtering**: Optional multi-collinearity check to remove redundant variables (default threshold = 2.0).
4.  **Cross-Validation**: Evaluation via Leave-One-Out (LOOCV) or K-Fold.
5.  **Checkpointing**: Saves the trained model objects and hyperparameter logs to the `models/` directory.

## Repository Layout

* `src/`: Core logic (data loading, preprocessing, model definitions, and evaluation).
* `data/`: Raw Excel datasets and variable definitions.
* `configs/`: YAML files for managing model hyperparameters.
* `notebooks/`: `pipeline_usage_example.ipynb` for step-by-step interactive analysis.
* `results/`: Output metrics (`.csv` and `.pkl`) and optional figures.

## Usage Details

Run all supported models at once:
```bash
python3 main.py --model ALL
```

Generate visualization plots (ROC curves and Confusion Matrices):
```bash
python3 main.py --model LDA --plots
```

---
*Note: This repository is intended for scientific use. For specific implementation details or to report issues, please consult the source code or open an issue.*
