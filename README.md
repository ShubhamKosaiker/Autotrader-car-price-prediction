# 🚗 Autotrader Car Price Prediction

An end-to-end Advanced Machine Learning pipeline for predicting used car prices from the Autotrader UK dataset — covering data preprocessing, feature engineering, dimensionality reduction, model building, hyperparameter tuning, and model explainability.

---

## 📊 Results

| Model | 10-Fold CV MAE | Std Dev |
|---|---|---|
| **Voting Ensemble (RF + KNN + HGB)** | **£6,098** | **£268** |
| K-Nearest Neighbors | £6,136 | £304 |
| HistGradientBoosting | £6,149 | £292 |
| Random Forest | £8,582 | £352 |
| Linear Regression (baseline) | £8,143 | — |

---

## 📂 Notebook Versions

| File | Description |
|---|---|
| `Autotrader_Car_Price_Prediction.ipynb` | Clean, fully documented portfolio version with markdown explanations for every decision |
| `Autotrader_Original_Workbook.ipynb` | Full exploratory workbook with outputs, iterations, hyperparameter search results, and raw experimentation |

> The original workbook shows the full iterative process — comparing outlier methods, progressive missing value imputation, dead ends, and model refinement. The clean version distils the final methodology and findings.

---

## 🗂️ Dataset

**Autotrader UK** — ~400,000 used car listings  
**Features:** 12 (9 categorical, 3 numerical)  
**Target:** `price` (GBP)

Key features: `mileage`, `year_of_registration`, `standard_make`, `standard_model`, `body_type`, `fuel_type`, `vehicle_condition`

> The dataset (`adverts.csv`) is not included in this repository. Place it in the root directory before running the notebooks.

---

## 🔧 Pipeline Overview

```
Raw Data (400k rows, 12 features)
        │
        ▼
Exploratory Data Analysis
  - Distribution analysis (price, mileage, year)
  - Missing value identification
        │
        ▼
Outlier Capping (Z-score, ±3 std)
  - price, mileage capped to boundary values
        │
        ▼
Missing Value Imputation
  - mileage      → median (USED cars)
  - colour       → mode
  - body_type    → back-fill
  - fuel_type    → forward-fill
  - year_of_reg  → reg_code decode → vehicle_condition → median
        │
        ▼
Feature Engineering
  - 10% stratified sample
  - K-Means Clustering (k=4) → cluster label as new feature
  - One-Hot Encoding pipeline (min_frequency=0.05, max_categories=7)
        │
        ▼
Feature Selection (compared 3 techniques)
  - SelectKBest  |  Sequential FS (forward + backward)  |  RFE
        │
        ▼
Dimensionality Reduction
  - PCA → 13 components → 92.7% cumulative variance retained
        │
        ▼
Model Building + Hyperparameter Tuning
  - Linear Regression (OLS, Ridge, Lasso)
  - Random Forest (RandomSearchCV → GridSearchCV)
  - HistGradientBoosting (RandomSearchCV)
  - KNN (RandomSearchCV)
  - Voting Ensemble (weight search via GridSearchCV)
        │
        ▼
Evaluation
  - 10-fold cross-validation (MAE + std dev)
  - True vs Predicted analysis
  - SHAP (global summary + local waterfall plots)
  - Partial Dependence Plots (1D + 2D interaction)
```

---

## 🔍 Key Findings

- **Mileage and year of registration are the strongest price drivers** — confirmed by both feature selection techniques and SHAP analysis
- **K-Means cluster membership as a feature** improved ensemble performance by capturing non-linear price groupings
- **Voting Ensemble works best when HistGradientBoosting is heavily weighted** (weight ratio 1:0.1:10 for RF:KNN:HGB)
- **High-price cars (>£40k) are consistently underestimated** across all models — likely due to data sparsity at the upper end
- **Pre-1990 vintage cars** show elevated predicted prices (avg ~£63,888 for 1980–1990 registrations) versus post-1990 equivalents (~£27,506)

---

## ⚙️ How to Run

### 1. Clone the repository
```bash
git clone https://github.com/ShubhamKosaiker/autotrader-car-price-prediction.git
cd autotrader-car-price-prediction
```

### 2. Create a virtual environment and install dependencies
```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Add the dataset
Place `adverts.csv` in the root directory of the project.

### 4. Run the notebook
```bash
jupyter notebook Autotrader_Car_Price_Prediction.ipynb
```

> **Tip:** For a faster run, reduce `n_iter` in RandomizedSearchCV calls from 20 to 10, and `cv` from 5 to 3. Results will be slightly less precise but the notebook will complete in ~15 minutes.

---

## 🧰 Tech Stack

| Category | Tools |
|---|---|
| Data manipulation | `pandas`, `numpy` |
| Visualisation | `matplotlib`, `seaborn` |
| Machine learning | `scikit-learn` |
| Statistical modelling | `statsmodels` |
| Explainability | `shap` |
| Environment | Python 3.9, Jupyter |

---

## 👤 Author

**Shubham Jagdish Kosaiker**  
MSc Data Science — Manchester Metropolitan University  
[LinkedIn](https://linkedin.com/in/shubhamkosaiker) · [GitHub](https://github.com/ShubhamKosaiker)
