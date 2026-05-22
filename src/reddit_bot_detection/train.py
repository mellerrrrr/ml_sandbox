import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, KFold
import matplotlib.pyplot as plt
import seaborn as sns

try:
    DATA_PATH_CLEAN = Path(__file__).resolve().parents[2] / "data" / "clean"
    df = pd.read_csv(DATA_PATH_CLEAN / "data_bot_clean.csv")
except Exception:
    df = pd.read_csv("data_bot_clean.csv")

num_features = ['account_age_days', 'user_karma', 'reply_delay_seconds',
                'sentiment_score', 'avg_word_length', 'contains_links']
cat_features = ['subreddit']

preprocessor = ColumnTransformer([
    ('num', StandardScaler(), num_features),
    ('cat', OneHotEncoder(handle_unknown='ignore'), cat_features)
])

pipe = Pipeline([
    ('preprocessor', preprocessor),
    ('model', LogisticRegression())
])

X = df.drop(columns=['is_bot_flag'])
y = df['is_bot_flag']

kf = KFold(n_splits=5, shuffle=True, random_state=42)

scores = cross_val_score(pipe, X, y, cv=kf, scoring='f1')
print(f"CV F1 Score: {scores.mean():.4f} (std={scores.std():.4f})")

pipe.fit(X, y)
model_step = pipe.named_steps['model']
preprocessor_step = pipe.named_steps['preprocessor']

cat_encoder = preprocessor_step.named_transformers_['cat']
encoded_cat_features = cat_encoder.get_feature_names_out(cat_features).tolist()
all_features = num_features + encoded_cat_features

coefficients = model_step.coef_[0]
coef_df = pd.DataFrame({
    'Feature': all_features,
    'Coefficient': coefficients
}).sort_values(by='Coefficient', key=abs, ascending=False)

print("\nModel Coefficients:")
print(coef_df.to_string(index=False))

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORTS_PATH = PROJECT_ROOT / "reports" / "bot_detection"
REPORTS_PATH.mkdir(parents=True, exist_ok=True)

plt.figure(figsize=(10, 6))
sns.barplot(x='Coefficient', y='Feature', data=coef_df, hue='Feature', palette='coolwarm', legend=False)
plt.title('Logistic Regression Coefficients')
plt.xlabel('Coefficient Value')
plt.tight_layout()

coef_file = REPORTS_PATH / "model_coefficients.png"
plt.savefig(coef_file, dpi=300)
plt.close()
print(f"Feature importance saved to: {coef_file}")
