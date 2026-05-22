import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "raw"
DATA_PATH_CLEAN = Path(__file__).resolve().parents[2] / "data" / "clean"

def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH / "insurance.csv")

df = load_data()
df['smoker'] = df['smoker'].map({'yes': 1, 'no': 0})
df['sex'] = df['sex'].map({'female': 1, 'male': 0})
df = pd.get_dummies(df, columns=['region'], drop_first=True, dtype=int)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORTS_PATH = PROJECT_ROOT / "reports" / "medical_insurance"
REPORTS_PATH.mkdir(parents=True, exist_ok=True)

corr = df.corr()
plt.figure(figsize=(12, 8))
sns.heatmap(
    corr,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    annot_kws={"size": 8}
)
plt.title("Medical Insurance Feature Correlation")
plt.tight_layout()
corr_file = REPORTS_PATH / "correlation_heatmap.png"
plt.savefig(corr_file, dpi=300)
plt.close()

plt.figure(figsize=(8, 6))
plt.scatter(df['age'], df['charges'], alpha=0.4, color='darkgreen')
plt.title("Charges vs Age")
plt.xlabel("Age")
plt.ylabel("Charges")
plt.tight_layout()
scatter_file = REPORTS_PATH / "age_vs_charges.png"
plt.savefig(scatter_file, dpi=300)
plt.close()

# Feature engineering
df['age2'] = df['age'] ** 2
df['bmi2'] = df['bmi'] ** 2
df['age_smoker'] = df['age'] * df['smoker']
df['bmi_smoker'] = df['bmi'] * df['smoker']
df['is_smoke_obese'] = ((df['smoker'] == 1) & (df['bmi'] > 30)).astype(int)
df['age_smoke_obese'] = df['age'] * df['is_smoke_obese']

# Outlier removal
df = df[df['bmi'] <= 48]

output_dir = PROJECT_ROOT / "data" / "clean"
output_file = output_dir / "data_clean.csv"
output_dir.mkdir(parents=True, exist_ok=True)
df.to_csv(output_file, index=False)

print(f"Cleaned dataset saved to: {output_file}")
