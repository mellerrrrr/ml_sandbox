import pandas as pd
import numpy as np
from sklearn.model_selection import cross_val_score, KFold
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

try:
    DATA_PATH_CLEAN = Path(__file__).resolve().parents[2] / "data" / "clean"
    df = pd.read_csv(DATA_PATH_CLEAN / "data_clean.csv")
except Exception:
    df = pd.read_csv("data_clean.csv")

X = df.drop('charges', axis=1)
y = df['charges']
kf = KFold(n_splits=5, shuffle=True, random_state=42)

def evaluate_model(model, name):
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('regressor', model)
    ])

    r2_scores = cross_val_score(pipeline, X, y, cv=kf, scoring='r2')
    mae_scores = -cross_val_score(pipeline, X, y, cv=kf, scoring='neg_mean_absolute_error')

    print(f"Model: {name}")
    print(f"  R2: {r2_scores.mean():.4f}")
    print(f"  MAE: {mae_scores.mean():.2f}")
    print(f"  Std R2: {r2_scores.std():.4f}")
    print()

    pipeline.fit(X, y)
    return pipeline

evaluate_model(LinearRegression(), "OLS")
evaluate_model(Ridge(alpha=5.7), "Ridge")
lasso_pipeline = evaluate_model(Lasso(alpha=46), "Lasso")

final_pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('model', LinearRegression())
])
final_pipe.fit(X, y)

feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Weight': final_pipe.named_steps['model'].coef_
}).sort_values(by='Weight', ascending=False)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORTS_PATH = PROJECT_ROOT / "reports" / "medical_insurance"
REPORTS_PATH.mkdir(parents=True, exist_ok=True)

plt.figure(figsize=(10, 6))
sns.barplot(x='Weight', y='Feature', data=feature_importance, hue='Feature', palette='coolwarm', legend=False)
plt.title('Feature Weights')
plt.xlabel('Coefficient weight')
plt.tight_layout()

importance_file = REPORTS_PATH / "feature_importance.png"
plt.savefig(importance_file, dpi=300)
plt.close()
