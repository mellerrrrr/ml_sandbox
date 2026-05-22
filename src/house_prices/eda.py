import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "raw"
DATA_PATH_CLEAN = Path(__file__).resolve().parents[2] / "data" / "clean"

def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH / "house.csv")

df = load_data()

df.drop(columns=['Alley', 'PoolQC', 'MiscFeature', 'Fence', 'Street', 'Utilities'], inplace=True, errors='ignore')
df.drop(columns=['Condition2', 'RoofMatl', 'Heating', '3SsnPorch', 'PoolArea', 'LowQualFinSF', 'BsmtHalfBath', 'MiscVal'], inplace=True, errors='ignore')

qual_map = {'None': 0, 'Po': 1, 'Fa': 2, 'TA': 3, 'Gd': 4, 'Ex': 5}
ordinal_cols = ['ExterQual', 'ExterCond', 'BsmtQual', 'BsmtCond', 'HeatingQC', 'KitchenQual', 'FireplaceQu', 'GarageQual', 'GarageCond', 'PoolQC']

def encode_categorical(df):
    for col in df.select_dtypes(include='object').columns:
        df[col] = df[col].fillna('None')

    for col in ordinal_cols:
        if col in df.columns:
            df[col] = df[col].map(qual_map)

    remaining = df.select_dtypes(include='object').columns.tolist()
    df = pd.get_dummies(df, columns=remaining)
    return df

df = encode_categorical(df)
bool_cols = df.select_dtypes(include='bool').columns
df[bool_cols] = df[bool_cols].astype(int)

df.fillna(df.median(), inplace=True)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
output_dir = PROJECT_ROOT / "data" / "clean"
output_file = output_dir / "data_clean_house.csv"
output_dir.mkdir(parents=True, exist_ok=True)
df.to_csv(output_file, index=False)

REPORTS_PATH = PROJECT_ROOT / "reports" / "house_prices"
REPORTS_PATH.mkdir(parents=True, exist_ok=True)

plt.figure(figsize=(10, 6))
sns.histplot(df['SalePrice'], kde=True, color='blue', bins=30)
plt.title('Distribution of Sale Price')
plt.xlabel('SalePrice')
plt.ylabel('Count')
plt.tight_layout()

dist_plot_file = REPORTS_PATH / "saleprice_distribution.png"
plt.savefig(dist_plot_file, dpi=300)
plt.close()

print(f"Preprocessed data saved to: {output_file}")
