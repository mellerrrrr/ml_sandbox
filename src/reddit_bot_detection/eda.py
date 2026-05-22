import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "raw"
DATA_PATH_CLEAN = Path(__file__).resolve().parents[2] / "data" / "clean"

def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH / "reddit_dead_internet_analysis_2026.csv")

df = load_data()
df = df.drop(columns=['comment_id', 'bot_type_label', 'bot_probability'])
df['contains_links'] = df['contains_links'].astype(int)
df['is_bot_flag'] = df['is_bot_flag'].astype(int)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORTS_PATH = PROJECT_ROOT / "reports" / "bot_detection"
REPORTS_PATH.mkdir(parents=True, exist_ok=True)

corr = df.corr(numeric_only=True)
plt.figure(figsize=(12, 8))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm')
plt.title('Reddit Bot Detection Feature Correlation')
plt.tight_layout()
corr_file = REPORTS_PATH / "correlation_heatmap.png"
plt.savefig(corr_file, dpi=300)
plt.close()

df.hist(figsize=(12, 8), bins=30)
plt.tight_layout()
hist_file = REPORTS_PATH / "feature_distributions.png"
plt.savefig(hist_file, dpi=300)
plt.close()

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
sns.boxplot(y=df['account_age_days'], x=df['is_bot_flag'], ax=axes[0], hue=df['is_bot_flag'], palette='pastel', legend=False)
axes[0].set_title('Account Age by Bot Flag')
axes[0].set_xlabel('Is Bot')
axes[0].set_ylabel('Account Age (Days)')

sns.boxplot(y=df['avg_word_length'], x=df['is_bot_flag'], ax=axes[1], hue=df['is_bot_flag'], palette='pastel', legend=False)
axes[1].set_title('Avg Word Length by Bot Flag')
axes[1].set_xlabel('Is Bot')
axes[1].set_ylabel('Avg Word Length')

plt.tight_layout()
box_file = REPORTS_PATH / "feature_boxplots.png"
plt.savefig(box_file, dpi=300)
plt.close()

output_dir = PROJECT_ROOT / "data" / "clean"
output_file = output_dir / "data_bot_clean.csv"
output_dir.mkdir(parents=True, exist_ok=True)
df.to_csv(output_file, index=False)

print(f"Preprocessed data saved to: {output_file}")
