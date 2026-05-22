from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH_CLEAN = PROJECT_ROOT / "data" / "clean"
REPORTS_PATH = PROJECT_ROOT / "reports" / "wine_quality"

def train_and_evaluate():
    REPORTS_PATH.mkdir(parents=True, exist_ok=True)
    
    try:
        df = pd.read_csv(DATA_PATH_CLEAN / "data_clean_wine.csv")
    except Exception:
        df = pd.read_csv("data_clean_wine.csv")

    X = df.drop(columns=['quality', 'quality_group'])
    y = df['quality_group']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    model = LogisticRegression(max_iter=1000, class_weight='balanced')
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    
    print("Classification Report:")
    print(classification_report(y_test, y_pred))

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(cmap='Blues', values_format='d')
    plt.title('Confusion Matrix - Wine Quality')
    plt.tight_layout()
    
    cm_file = REPORTS_PATH / "confusion_matrix.png"
    plt.savefig(cm_file, dpi=300)
    plt.close()

if __name__ == "__main__":
    train_and_evaluate()
