import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "raw"
DATA_PATH_CLEAN = Path(__file__).resolve().parents[2] / "data" / "clean"

def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH / "weatherAUS.csv")

df = load_data()

cols = ['RainToday', 'RainTomorrow']
for col in cols:
    df[col] = df[col].str.lower().map({'yes': 1, 'no': 0})

df['Date'] = pd.to_datetime(df['Date'])
df['Year'] = df['Date'].dt.year
df['Month'] = df['Date'].dt.month
df['Day'] = df['Date'].dt.day

objects = ['WindDir3pm', 'WindDir9am', 'WindGustDir', 'Location']
for obj in objects:
    df[obj] = df[obj].astype('category')

# Feature engineering
df['Pressure_Diff'] = df['Pressure3pm'] - df['Pressure9am']
df['Humidity_Diff'] = df['Humidity3pm'] - df['Humidity9am']
df['Temp_Range'] = df['MaxTemp'] - df['MinTemp']
df['Temp_Diff'] = df['Temp3pm'] - df['Temp9am']

PROJECT_ROOT = Path(__file__).resolve().parents[2]
output_dir = PROJECT_ROOT / "data" / "clean"
output_file = output_dir / "data_clean_weather.csv"
output_dir.mkdir(parents=True, exist_ok=True)
df.to_csv(output_file, index=False)

REPORTS_PATH = PROJECT_ROOT / "reports" / "weather"
REPORTS_PATH.mkdir(parents=True, exist_ok=True)

corr = df.corr(numeric_only=True)
plt.figure(figsize=(14, 10))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', annot_kws={"size": 8})
plt.title('Weather Dataset Correlation Heatmap')
plt.tight_layout()
corr_file = REPORTS_PATH / "correlation_heatmap.png"
plt.savefig(corr_file, dpi=300)
plt.close()

plt.figure(figsize=(8, 6))
sns.countplot(x='RainTomorrow', data=df, hue='RainTomorrow', palette='Set2', legend=False)
plt.title('Distribution of Target Variable (RainTomorrow)')
plt.tight_layout()
target_file = REPORTS_PATH / "target_distribution.png"
plt.savefig(target_file, dpi=300)
plt.close()

plt.figure(figsize=(8, 6))
sns.histplot(df['MaxTemp'], kde=True, bins=30, color='orange')
plt.title('Distribution of Max Temperature')
plt.tight_layout()
temp_file = REPORTS_PATH / "maxtemp_distribution.png"
plt.savefig(temp_file, dpi=300)
plt.close()

print(f"Preprocessed data saved to: {output_file}")
