import os
from PIL import Image
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
data_dir = PROJECT_ROOT / 'data' / 'clean'
classes = ['Cat', 'Dog']

removed_count = 0
print("Scanning dataset for corrupted image files...")

for class_name in classes:
    folder_path = data_dir / class_name
    if not folder_path.exists():
        continue

    for filename in os.listdir(folder_path):
        file_path = folder_path / filename

        try:
            with Image.open(file_path) as img:
                img.verify()
        except (IOError, SyntaxError, Image.UnidentifiedImageError):
            os.remove(file_path)
            removed_count += 1

print(f"Cleanup finished. Removed {removed_count} files.")
print(f"CUDA available: {torch.cuda.is_available()}")
