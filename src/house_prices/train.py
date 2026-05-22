from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

try:
    DATA_PATH_CLEAN = Path(__file__).resolve().parents[2] / "data" / "clean"
    df = pd.read_csv(DATA_PATH_CLEAN / "data_clean_house.csv")
except Exception:
    df = pd.read_csv("data_clean_house.csv")

X = df.drop(columns=['SalePrice'])
y = df['SalePrice']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestRegressor(
    n_estimators=200,
    min_samples_leaf=2,
    max_features=0.7,
    random_state=42
)
model.fit(X_train, y_train)

y_pred_train = model.predict(X_train)
y_pred_test = model.predict(X_test)

r2_train = r2_score(y_train, y_pred_train)
r2_test = r2_score(y_test, y_pred_test)
mae_test = mean_absolute_error(y_test, y_pred_test)
rmse_test = np.sqrt(mean_squared_error(y_test, y_pred_test))

print(f"Train R2: {r2_train:.4f}")
print(f"Test R2: {r2_test:.4f}")
print(f"Test MAE: {mae_test:.2f}")
print(f"Test RMSE: {rmse_test:.2f}")

REPORTS_PATH = Path(__file__).resolve().parents[2] / "reports" / "house_prices"
REPORTS_PATH.mkdir(parents=True, exist_ok=True)

plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred_test, alpha=0.4, color='darkblue')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel('Actual SalePrice')
plt.ylabel('Predicted SalePrice')
plt.title('Actual vs Predicted Sale Price')
plt.tight_layout()

preds_file = REPORTS_PATH / "actual_vs_predicted.png"
plt.savefig(preds_file, dpi=300)
plt.close()

importances = model.feature_importances_
feat_importances = pd.Series(importances, index=X.columns)
top_feats = feat_importances.nlargest(10)

plt.figure(figsize=(10, 6))
sns.barplot(x=top_feats.values, y=top_feats.index, hue=top_feats.index, palette='viridis', legend=False)
plt.title('Top 10 Feature Importances')
plt.xlabel('Relative Importance')
plt.tight_layout()

feat_file = REPORTS_PATH / "feature_importance.png"
plt.savefig(feat_file, dpi=300)
plt.close()
