# Cloud Computing — Lab 13: Image Processing and Classification

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Google Colab](https://img.shields.io/badge/Google%20Colab-T4%20GPU-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/ialibanadeem/cc-lab13-flower-image-classification/blob/main/notebooks/Cloud_Computing_Image_Classification_Lab13.ipynb)
[![Kaggle Dataset](https://img.shields.io/badge/Kaggle-Flowers%20Recognition-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/alxmamaev/flowers-recognition)

An end-to-end **image processing and multi-class deep learning classification system** developed for **Cloud Computing Lab 13**, trained on a **Google Colab T4 GPU** using the Kaggle **Flowers Recognition** dataset (`4,317` images across `5` flower categories) and **MobileNetV2 Transfer Learning**.

---

## Table of Contents
1. [Lab Objective](#lab-objective)
2. [Project Overview & Workflow](#project-overview--workflow)
3. [Dataset Description](#dataset-description)
4. [Image Preprocessing & Augmentation](#image-preprocessing--augmentation)
5. [Model Architecture (MobileNetV2 Transfer Learning)](#model-architecture-mobilenetv2-transfer-learning)
6. [Results & Evaluation](#results--evaluation)
7. [Unseen Image Inference & Model Reload Verification](#unseen-image-inference--model-reload-verification)
8. [Repository Structure](#repository-structure)
9. [Setup & Usage](#setup--usage)

---

## Lab Objective

> **Lab 13 Objective:** *Image Processing and Classification Using Google Colab and Kaggle Dataset.*
>
> Implement an image processing and classification system using a large multi-category image dataset downloaded from Kaggle. Use Google Colab to upload, preprocess, augment, analyze, split, train, evaluate, save, reload, and test images with a deep learning model (MobileNetV2 via TensorFlow/Keras).

---

## Project Overview & Workflow

The complete 20-step lab pipeline implemented in [`notebooks/Cloud_Computing_Image_Classification_Lab13.ipynb`](notebooks/Cloud_Computing_Image_Classification_Lab13.ipynb) covers:

1. **Cloud Runtime Setup:** Google Colab notebook on an NVIDIA **T4 GPU** with Google Drive mounted (`/content/drive`).
2. **Dataset Acquisition:** Programmatic download of Kaggle's **Flowers Recognition** dataset via `kagglehub`.
3. **Exploratory Analysis:** Category discovery, per-class image counting, distribution visualization, and sample image inspection.
4. **Image Processing:** OpenCV BGR-to-RGB conversion, resizing to `160×160`, `3×3` Gaussian blur denoising, and normalization to `[0.0, 1.0]`.
5. **Data Augmentation:** Real-time Keras augmentation layers (`RandomFlip`, `RandomRotation`, `RandomZoom`, `RandomContrast`).
6. **Stratified Splitting & `tf.data` Pipelines:** `70%` Train (`3,021`), `15%` Validation (`648`), and `15%` Test (`648`) with parallel decoding and prefetching.
7. **Transfer Learning:** Frozen **MobileNetV2** (ImageNet weights) backbone paired with a lightweight custom classification head.
8. **Training & Evaluation:** 5-epoch GPU training (`88.18%` train acc, `86.57%` val acc, **`87.96%` test acc**), classification report, and confusion matrix.
9. **Persistence & Inference:** Saving the trained `.keras` model (`11.1 MB`), `class_names.json`, test predictions CSV, and processed image to Google Drive, followed by live inference on unseen local images (`test_sunflower.jpg` and `test_rose.jpg`).

---

## Dataset Description

- **Dataset:** [Flowers Recognition (Kaggle — `alxmamaev/flowers-recognition`)](https://www.kaggle.com/datasets/alxmamaev/flowers-recognition)
- **Total Images:** `4,317` RGB images (~236 MB archive)
- **Categories (5):** `daisy`, `dandelion`, `rose`, `sunflower`, `tulip`

| Class Index | Category | Image Count | Split: Train (70%) | Split: Val (15%) | Split: Test (15%) |
|------------:|----------|------------:|-------------------:|-----------------:|------------------:|
| 0 | `daisy` | 764 | 535 | 114 | 115 |
| 1 | `dandelion` | 1,052 | 736 | 158 | 158 |
| 2 | `rose` | 784 | 549 | 118 | 117 |
| 3 | `sunflower` | 733 | 513 | 110 | 110 |
| 4 | `tulip` | 984 | 688 | 148 | 148 |
| **Total** | **5 Classes** | **4,317** | **3,021** | **648** | **648** |

> Raw Kaggle images are excluded from Git via `.gitignore` and downloaded automatically via `kagglehub` (see [`dataset/DATASET_INFO.md`](dataset/DATASET_INFO.md)).

### Class Distribution & Sample Images

![Number of Images per Flower Category](outputs/class_distribution.png)

![Sample Images from Kaggle Flowers Recognition Dataset](outputs/sample_images.png)

---

## Image Preprocessing & Augmentation

Each image passes through:
- **Resizing:** Standardized to `160 × 160 × 3`
- **Noise Removal:** OpenCV `cv2.GaussianBlur(..., (3, 3), 0)`
- **Normalization:** Float32 pixel scaling into `[0.0, 1.0]` (rescaled internally to `[-1.0, 1.0]` for MobileNetV2)
- **Augmentation (Training Only):** Horizontal flip, ±15% rotation, ±15% zoom, and ±10% contrast adjustment

![Image Preprocessing Comparison](outputs/preprocessing_pipeline.png)

![Data Augmentation Examples](outputs/data_augmentation.png)

---

## Model Architecture (MobileNetV2 Transfer Learning)

**Model Name:** `Flower_MobileNetV2_Classifier`

| Layer (Type) | Output Shape | Parameters | Trainable |
|--------------|--------------|-----------:|-----------|
| `InputLayer` | `(None, 160, 160, 3)` | 0 | — |
| `image_augmentation` (`Sequential`) | `(None, 160, 160, 3)` | 0 | — |
| `Rescaling` (`2.0 * x - 1.0`) | `(None, 160, 160, 3)` | 0 | — |
| `mobilenetv2_1.00_160` (`Functional`, ImageNet) | `(None, 5, 5, 1280)` | 2,257,984 | Frozen |
| `GlobalAveragePooling2D` | `(None, 1280)` | 0 | — |
| `Dropout` (`rate=0.3`) | `(None, 1280)` | 0 | — |
| `Dense` (`128`, ReLU) | `(None, 128)` | 163,968 | Yes |
| `Dense` (`5`, Softmax) | `(None, 5)` | 645 | Yes |

- **Total Parameters:** `2,422,597` (`9.24 MB`)
- **Trainable Parameters:** `164,613` (`643.02 KB`)
- **Non-trainable Parameters:** `2,257,984` (`8.61 MB`)
- **Optimizer / Loss:** `Adam(learning_rate=1e-3)` | `sparse_categorical_crossentropy` | Batch Size `32` | Epochs `5`

---

## Results & Evaluation

### Training History (Google Colab T4 GPU)

| Epoch | Duration | Train Accuracy | Train Loss | Val Accuracy | Val Loss |
|------:|---------:|---------------:|-----------:|-------------:|---------:|
| 1 | 30s | 73.35% | 0.7130 | 83.95% | 0.4276 |
| 2 | 7s | 83.68% | 0.4359 | 83.33% | 0.4729 |
| 3 | 8s | 85.30% | 0.4023 | 85.80% | 0.3870 |
| 4 | 11s | 86.83% | 0.3341 | 85.96% | 0.3810 |
| **5** | **6s** | **88.18%** | **0.3239** | **86.57%** | **0.3877** |

![Training and Validation Curves](outputs/training_curves.png)

### Test Set Performance (`648` Held-Out Images)

- **Test Accuracy:** **`87.96%`** (`570 / 648` correctly classified)
- **Test Loss:** **`0.3447`**
- **Macro / Weighted F1-Score:** **`0.88`**

| Flower Class | Precision | Recall | F1-Score | Support |
|--------------|----------:|-------:|---------:|--------:|
| `daisy` | 0.92 | 0.84 | 0.88 | 115 |
| `dandelion` | 0.90 | 0.97 | 0.93 | 158 |
| `rose` | 0.79 | 0.85 | 0.82 | 117 |
| `sunflower` | 0.94 | 0.85 | 0.90 | 110 |
| `tulip` | 0.87 | 0.84 | 0.86 | 148 |
| **Macro Avg** | **0.88** | **0.87** | **0.88** | **648** |
| **Weighted Avg** | **0.88** | **0.88** | **0.88** | **648** |

![Test Set Classification Report and Confusion Matrix](outputs/confusion_matrix.png)

![Sample Test Set Predictions](outputs/test_set_predictions.png)

---

## Unseen Image Inference & Model Reload Verification

Two unseen flower images uploaded from local disk (included in [`test_images/`](test_images/)) were preprocessed and classified before and after reloading the saved `.keras` model (`11.1 MB`) from Google Drive:

| Test Image | Stage | Predicted Label | Confidence |
|------------|-------|-----------------|-----------:|
| [`test_images/test_sunflower.jpg`](test_images/test_sunflower.jpg) | Trained model (Steps 16–18) | **SUNFLOWER** | **99.88%** |
| [`test_images/test_rose.jpg`](test_images/test_rose.jpg) | Reloaded model from Google Drive (Step 20) | **ROSE** | **99.94%** |

![Unseen Sunflower Prediction](outputs/prediction_sunflower.png)

![Reloaded Model Rose Prediction](outputs/prediction_rose_reloaded.png)

---

## Repository Structure

```text
.
├── README.md                                            # Project documentation & results summary
├── requirements.txt                                     # Python dependencies
├── .gitignore                                           # Excludes raw datasets, large models, caches
├── notebooks/
│   └── Cloud_Computing_Image_Classification_Lab13.ipynb # Complete 20-step Google Colab notebook
├── src/
│   ├── download_dataset.py                              # KaggleHub dataset download & verification helper
│   ├── train_classifier.py                              # Standalone training & evaluation script
│   └── predict_image.py                                 # Single-image inference CLI for saved .keras models
├── dataset/
│   ├── DATASET_INFO.md                                  # Kaggle dataset metadata & download guide
│   ├── category_counts.csv                              # Per-category image count table (4,317 images)
│   └── class_names.json                                 # Ordered class label mapping
├── test_images/
│   ├── test_sunflower.jpg                               # Unseen sunflower test image (1152x864)
│   └── test_rose.jpg                                    # Unseen rose test image
└── outputs/
    ├── class_distribution.png                           # Category distribution bar chart
    ├── sample_images.png                                # Dataset sample grid across 5 classes
    ├── preprocessing_pipeline.png                       # Resizing, Gaussian blur & normalization visual
    ├── data_augmentation.png                            # Keras augmentation examples
    ├── training_curves.png                              # 5-epoch accuracy & loss curves
    ├── test_set_predictions.png                         # 10 sample test-set predictions (10/10 correct)
    ├── confusion_matrix.png                             # Test classification report & confusion matrix
    ├── prediction_sunflower.png                         # Unseen sunflower prediction (99.88%)
    └── prediction_rose_reloaded.png                     # Reloaded model rose prediction (99.94%)
```

---

## Setup & Usage

### Option 1: Run in Google Colab (Recommended — T4 GPU)
1. Open [`notebooks/Cloud_Computing_Image_Classification_Lab13.ipynb`](notebooks/Cloud_Computing_Image_Classification_Lab13.ipynb) in [Google Colab](https://colab.research.google.com/).
2. Select **Runtime → Change runtime type → T4 GPU**.
3. Run all cells sequentially. The notebook automatically mounts Google Drive, downloads the Kaggle dataset via `kagglehub`, trains MobileNetV2, evaluates the test set, saves `flower_mobilenetv2_model.keras` to Google Drive, and tests unseen images.

### Option 2: Run Locally via Python CLI

```bash
# 1. Clone the repository
git clone https://github.com/ialibanadeem/cc-lab13-flower-image-classification.git
cd cc-lab13-flower-image-classification

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download and verify the Kaggle Flowers Recognition dataset
python src/download_dataset.py

# 5. Train the MobileNetV2 classifier and save model + evaluation artifacts to models/
python src/train_classifier.py --epochs 5 --batch-size 32 --output-dir models

# 6. Run inference on an unseen image using the saved model
python src/predict_image.py \
    --image test_images/test_sunflower.jpg \
    --model models/flower_mobilenetv2_model.keras \
    --classes dataset/class_names.json \
    --save-plot outputs/local_prediction_sunflower.png
```
