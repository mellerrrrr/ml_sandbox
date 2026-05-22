import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "raw"
DATA_PATH_CLEAN = PROJECT_ROOT / "data" / "clean"
REPORTS_PATH = PROJECT_ROOT / "reports" / "wine_quality"

def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH / "winequality-red.csv")

def run_eda():
    REPORTS_PATH.mkdir(parents=True, exist_ok=True)
    DATA_PATH_CLEAN.mkdir(parents=True, exist_ok=True)
    
    df = load_data()
    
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
    plt.title("Wine Quality Correlation Heatmap")
    plt.tight_layout()
    
    heatmap_file = REPORTS_PATH / "correlation_heatmap.png"
    plt.savefig(heatmap_file, dpi=300)
    plt.close()

    df['quality_group'] = pd.cut(df['quality'], bins=[2, 4, 6, 8], labels=[1, 2, 3])

    output_file = DATA_PATH_CLEAN / "data_clean_wine.csv"
    df.to_csv(output_file, index=False)
    print(f"Preprocessed data saved to: {output_file}")

if __name__ == "__main__":
    run_eda()
