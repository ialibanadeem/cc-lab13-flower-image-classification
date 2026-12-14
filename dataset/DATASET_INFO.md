# Dataset Information — Flowers Recognition (Kaggle)

## Source
- **Dataset Name:** Flowers Recognition
- **Author:** Alexander Mamaev
- **Kaggle Slug:** `alxmamaev/flowers-recognition`
- **Kaggle URL:** https://www.kaggle.com/datasets/alxmamaev/flowers-recognition
- **Archive Size:** ~236 MB (Version 2: 239.16 MB, 4,317 images across 5 directories)
- **Collection Source:** Scraped flower photographs from Flickr, Google Images, and Yandex Images (~320×240 px average resolution, varying aspect ratios).

> **Note:** The raw 236 MB image archive is intentionally excluded from Git version control (see `.gitignore`) and downloaded automatically at runtime using `kagglehub`.

---

## Class Distribution

| Index | Category | Image Count | Share (%) |
|------:|----------|------------:|----------:|
| 0 | `daisy` | 764 | 17.70% |
| 1 | `dandelion` | 1,052 | 24.37% |
| 2 | `rose` | 784 | 18.16% |
| 3 | `sunflower` | 733 | 16.98% |
| 4 | `tulip` | 984 | 22.79% |
| **Total** | **5 Categories** | **4,317** | **100.00%** |

See [`category_counts.csv`](./category_counts.csv) and [`class_names.json`](./class_names.json).

---

## Train / Validation / Test Split

The dataset is partitioned using stratified sampling (`random_state=42`):

| Split | Ratio | Images |
|-------|------:|-------:|
| Training (`train_ds`) | 70% | 3,021 |
| Validation (`val_ds`) | 15% | 648 |
| Testing (`test_ds`) | 15% | 648 |
| **Total** | **100%** | **4,317** |

---

## How to Download

### Option 1: Using the included helper script
```bash
python src/download_dataset.py
```

### Option 2: Directly in Python / Google Colab
```python
import kagglehub

path = kagglehub.dataset_download("alxmamaev/flowers-recognition")
print("Path to dataset files:", path)
```
