# Machine Learning & Data Science Portfolio

This repository contains a curated collection of machine learning projects and exploratory data analysis (EDA) scripts. The projects cover a wide range of ML tasks, including binary/multiclass classification, regression, feature engineering, class imbalance handling, and deep learning (CNNs).

---

## 📂 Repository Structure

```directory
models/
├── data/
│   ├── raw/               # Original, unmodified datasets (CSV/Images)
│   └── clean/             # Preprocessed data ready for model training
├── src/
│   ├── reddit_bot_detection/     # Reddit bot identification project
│   ├── medical_insurance/        # Demographics & charges regression
│   ├── house_prices/             # Ames house prices prediction
│   ├── rain_forecasting/         # RainTomorrow prediction models (XGBoost/CatBoost)
│   ├── cats_dogs_classification/ # CNN classification on image data
│   ├── wine_quality/             # Wine quality classification project
│   └── sandbox/                  # Experimental / sandbox scripts
├── reports/               # Auto-generated plots, metrics, and visualization
└── requirements.txt       # Project dependencies
```

---

## 🚀 Projects Overview

| Project | Task Type | Key Algorithms / Frameworks | Key Techniques Demonstrated | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Reddit Bot Detection** | Binary Classification | Logistic Regression, Scikit-learn Pipelines | Custom column transformers, One-Hot Encoding, StandardScaler, K-Fold CV | Completed |
| **Australian Rain Forecasting** | Binary Classification | CatBoost, XGBoost | Domain-specific Feature Engineering, severe class imbalance handling, Early Stopping | Completed |
| **Medical Insurance Charges** | Regression | Linear Regression, Ridge, Lasso | Polynomial & Interaction features, outlier detection (IQR), L1/L2 regularization | Completed |
| **Ames House Prices** | Regression | Random Forest Regressor | Missing value imputation, ordinal mapping, ensemble learning | Completed |
| **Cats vs Dogs Classification** | Image Classification | PyTorch (CNN) | Custom CNN design, torchvision transforms, custom train/test loops, checkpointing | Completed |
| **Red Wine Quality** | Multiclass Classification | Logistic Regression | Class binning, confusion matrix evaluation, feature correlation analysis | Completed |

---

## 🔍 Detailed Project Summaries

### 1. Reddit Bot Detection (Dead Internet Analysis)
*   **Goal**: Identify automated bot accounts on Reddit based on user metrics and behavioral data.
*   **Dataset**: `reddit_dead_internet_analysis_2026.csv` (Account age, karma, word length, contains links, reply delay, sentiment score).
*   **Methodology**:
    *   Constructed a robust Scikit-learn `Pipeline` to prevent data leakage during preprocessing.
    *   Applied `StandardScaler` to numerical attributes and `OneHotEncoder` to categorical features (subreddits) inside a `ColumnTransformer`.
    *   Evaluated model stability using 5-Fold cross-validation.
*   **Outputs**:
    *   `reports/bot_detection/correlation_heatmap.png`
    *   `reports/bot_detection/feature_boxplots.png`
    *   `reports/bot_detection/model_coefficients.png` (feature importance)

### 2. Australian Rain Forecasting (RainTomorrow)
*   **Goal**: Predict whether it will rain tomorrow in Australia based on daily weather metrics.
*   **Dataset**: `weatherAUS.csv` (10+ years of daily weather observations from various locations).
*   **Methodology**:
    *   **Feature Engineering**: Created custom barometric tendency (`Pressure_Diff`), evening humidity accumulation (`Humidity_Diff`), diurnal temp range (`Temp_Range`), and daily warming (`Temp_Diff`).
    *   **Imbalance Handling**: Mitigated severe class imbalance using XGBoost's `scale_pos_weight` and CatBoost's `auto_class_weights='Balanced'`.
    *   **Overfitting Protection**: Used early stopping (`early_stopping_rounds=50`) evaluated on a validation split.
*   **Outputs**:
    *   `reports/weather/catboost_feature_importance.png`
    *   `reports/weather/xgboost_feature_importance.png`

### 3. Medical Insurance Cost Prediction
*   **Goal**: Predict the medical insurance charge amount using patient demographic profiles.
*   **Dataset**: `insurance.csv`
*   **Methodology**:
    *   Executed IQR (Interquartile Range) outlier filtering on BMI.
    *   Constructed non-linear interaction features: `age^2`, `bmi^2`, smoker interactions (`age_smoker`, `bmi_smoker`), and the combination `is_smoke_obese`.
    *   Compared standard OLS regression against Ridge and Lasso to regularize collinear variables and interpret feature coefficients.
*   **Outputs**:
    *   `reports/medical_insurance/age_vs_charges.png`
    *   `reports/medical_insurance/feature_importance.png`

### 4. Ames House Price Regression
*   **Goal**: Predict residential home sales prices in Ames, Iowa.
*   **Dataset**: Ames Housing Dataset (`house.csv`).
*   **Methodology**:
    *   Dropped sparse features (e.g., PoolQC, MiscFeature).
    *   Mapped qualitative ordinal ranks (Ex, Gd, TA, Fa, Po) to structured numbers.
    *   Trained a Random Forest Regressor and evaluated metrics including $R^2$, MAE, and RMSE.
*   **Outputs**:
    *   `reports/house_prices/actual_vs_predicted.png`
    *   `reports/house_prices/feature_importance.png`

### 5. Cats vs Dogs Classifier (PyTorch CNN)
*   **Goal**: Classify images of cats and dogs using deep learning.
*   **Dataset**: Image directories (`data/clean/Cat`, `data/clean/Dog`).
*   **Methodology**:
    *   Designed a convolutional neural network (`SimpleCNN`) with alternating Conv2D, ReLU, MaxPool2d, and Linear layers.
    *   Constructed dataloaders with standard torchvision transformations (resizing to 128x128).
    *   Logged train and validation losses and test accuracy per epoch to monitor convergence.
    *   Saved trained model parameters (`.pth` checkpoint).
*   **Outputs**:
    *   `reports/cats_dogs/learning_curves.png`
    *   `models/simple_cnn.pth` (Model weights)

---

## 🛠️ Setup & Installation

To run the scripts locally, make sure you have Python 3.10+ installed. Follow these steps:

1.  **Clone the repository** (if hosted on GitHub) or navigate to the directory:
    ```bash
    cd models/
    ```

2.  **Create and activate a virtual environment**:
    *   **Windows**:
        ```powershell
        python -m venv .venv
        .venv\Scripts\Activate.ps1
        ```
    *   **macOS/Linux**:
        ```bash
        python3 -m venv .venv
        source .venv/bin/activate
        ```

3.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

4.  **Execute the scripts**:
    *   To run the exploratory data analysis:
        ```bash
        python src/wine_quality/eda.py
        ```
    *   To train a model:
        ```bash
        python src/wine_quality/train.py
        ```
