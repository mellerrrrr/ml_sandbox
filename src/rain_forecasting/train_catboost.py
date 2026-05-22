import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from catboost import CatBoostClassifier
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

cat_features = X.select_dtypes(include=['object', 'category']).columns.tolist()
X[cat_features] = X[cat_features].fillna('Missing')
X[cat_features] = X[cat_features].astype(str)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = CatBoostClassifier(
    iterations=846,
    depth=8,
    learning_rate=0.1,
    l2_leaf_reg=5,
    eval_metric='AUC',
    auto_class_weights='Balanced',
    cat_features=cat_features,
    random_seed=42,
    verbose=100
)

print("Training CatBoost model...")
model.fit(
    X_train, y_train,
    eval_set=(X_test, y_test),
    early_stopping_rounds=50
)

preds = model.predict(X_test)
print("\nEvaluation Results:")
print(classification_report(y_test, preds))

feature_importance = model.get_feature_importance()
feature_names = X_train.columns
importance_df = pd.DataFrame({'Feature': feature_names, 'Importance': feature_importance})
importance_df = importance_df.sort_values(by='Importance', ascending=False).head(10)

REPORTS_PATH = Path(__file__).resolve().parents[2] / "reports" / "weather"
REPORTS_PATH.mkdir(parents=True, exist_ok=True)

plt.figure(figsize=(10, 6))
sns.barplot(x='Importance', y='Feature', data=importance_df, hue='Feature', palette='viridis', legend=False)
plt.title('Top 10 Most Important Features (CatBoost)')
plt.tight_layout()

feat_file = REPORTS_PATH / "catboost_feature_importance.png"
plt.savefig(feat_file, dpi=300)
plt.close()
