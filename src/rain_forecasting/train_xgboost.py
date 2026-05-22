from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import numpy as np
import pandas as pd
from pathlib import Path
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns

try:
    DATA_PATH_CLEAN = Path(__file__).resolve().parents[2] / "data" / "clean"
    df = pd.read_csv(DATA_PATH_CLEAN / "data_clean_weather.csv")
except Exception:
    df = pd.read_csv("data_clean_weather.csv")

df = df.dropna(subset=['RainTomorrow'])
X = df.drop('RainTomorrow', axis=1)
y = df['RainTomorrow']

cat_features = X.select_dtypes(include=['object', 'string']).columns.tolist()
for col in cat_features:
    X[col] = X[col].fillna('Missing')
    X[col] = X[col].astype('category')

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

weight = (y_train == 0).sum() / (y_train == 1).sum()

xgb_model = xgb.XGBClassifier(
    n_estimators=1500,
    max_depth=8,
    learning_rate=0.1,
    scale_pos_weight=weight,
    enable_categorical=True,
    tree_method='hist',
    random_state=42,
    early_stopping_rounds=50,
    eval_metric='auc'
)

print("Training XGBoost model...")
xgb_model.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],
    verbose=100
)

preds_xgb = xgb_model.predict(X_test)
print("\nEvaluation Results:")
print(classification_report(y_test, preds_xgb))

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORTS_PATH = PROJECT_ROOT / "reports" / "weather"
REPORTS_PATH.mkdir(parents=True, exist_ok=True)

importance_xgb = xgb_model.feature_importances_
feature_names = X_train.columns

importance_df = pd.DataFrame({'Feature': feature_names, 'Importance': importance_xgb})
importance_df = importance_df.sort_values(by='Importance', ascending=False).head(10)

plt.figure(figsize=(10, 6))
sns.barplot(x='Importance', y='Feature', data=importance_df, hue='Feature', palette='magma', legend=False)
plt.title('Top 10 Most Important Features (XGBoost)')
plt.tight_layout()

feat_file = REPORTS_PATH / "xgboost_feature_importance.png"
plt.savefig(feat_file, dpi=300)
plt.close()
