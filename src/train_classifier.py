"""End-to-end Flower Image Classification training pipeline (CC Lab 13).

Reproduces the Lab 13 MobileNetV2 transfer-learning pipeline locally or on
cloud GPU runtimes:
  1. Downloads Kaggle Flowers Recognition (`alxmamaev/flowers-recognition`)
  2. Performs stratified 70% / 15% / 15% train/val/test split
  3. Builds tf.data pipelines with resizing (160x160) & normalization [0, 1]
  4. Applies Keras data augmentation + frozen MobileNetV2 ImageNet backbone
  5. Trains for 5 epochs, evaluates on test set, and saves model + artifacts
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from tensorflow import keras
from tensorflow.keras import layers

from download_dataset import VALID_EXTS, download_flowers_dataset

IMG_SIZE = 160
BATCH_SIZE = 32
DEFAULT_EPOCHS = 5
SEED = 42


def collect_image_paths(
    flowers_dir: str, class_names: list[str]
) -> tuple[list[str], list[int]]:
    """Collect image file paths and integer class indices."""
    pairs = [
        (os.path.join(flowers_dir, category, fname), idx)
        for idx, category in enumerate(class_names)
        for fname in sorted(os.listdir(os.path.join(flowers_dir, category)))
        if fname.lower().endswith(VALID_EXTS)
    ]
    image_paths = [p[0] for p in pairs]
    labels = [p[1] for p in pairs]
    return image_paths, labels


def build_datasets(
    image_paths: list[str],
    labels: list[int],
    img_size: int = IMG_SIZE,
    batch_size: int = BATCH_SIZE,
):
    """Create stratified 70/15/15 splits and optimized tf.data pipelines."""
    X_train_p, X_temp_p, y_train, y_temp = train_test_split(
        image_paths, labels, test_size=0.30, stratify=labels, random_state=SEED
    )
    X_val_p, X_test_p, y_val, y_test = train_test_split(
        X_temp_p, y_temp, test_size=0.50, stratify=y_temp, random_state=SEED
    )

    autotune = tf.data.AUTOTUNE

    def load_img(path: tf.Tensor, label: tf.Tensor):
        raw = tf.io.read_file(path)
        decoded = tf.image.decode_image(raw, channels=3, expand_animations=False)
        resized = tf.image.resize(decoded, [img_size, img_size])
        tensor = tf.reshape(resized, [img_size, img_size, 3]) / 255.0
        return tensor, label

    train_ds = (
        tf.data.Dataset.from_tensor_slices((X_train_p, y_train))
        .shuffle(1000, seed=SEED)
        .map(load_img, num_parallel_calls=autotune)
        .batch(batch_size)
        .prefetch(autotune)
    )
    val_ds = (
        tf.data.Dataset.from_tensor_slices((X_val_p, y_val))
        .map(load_img, num_parallel_calls=autotune)
        .batch(batch_size)
        .prefetch(autotune)
    )
    test_ds = (
        tf.data.Dataset.from_tensor_slices((X_test_p, y_test))
        .map(load_img, num_parallel_calls=autotune)
        .batch(batch_size)
        .prefetch(autotune)
    )

    splits = {
        "X_train_p": X_train_p,
        "X_val_p": X_val_p,
        "X_test_p": X_test_p,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
    }
    return train_ds, val_ds, test_ds, splits


def build_mobilenetv2_model(
    num_classes: int, img_size: int = IMG_SIZE
) -> keras.Model:
    """Build the Lab 13 MobileNetV2 transfer-learning classifier."""
    data_augmentation = keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.15),
            layers.RandomZoom(0.15),
            layers.RandomContrast(0.1),
        ],
        name="image_augmentation",
    )

    base_model = keras.applications.MobileNetV2(
        input_shape=(img_size, img_size, 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    inputs = keras.Input(shape=(img_size, img_size, 3))
    x = data_augmentation(inputs)
    x = layers.Rescaling(2.0, offset=-1.0)(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation="relu")(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = keras.Model(inputs, outputs, name="Flower_MobileNetV2_Classifier")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def save_training_plots(
    history: keras.callbacks.History,
    cm: np.ndarray,
    class_names: list[str],
    test_acc: float,
    output_dir: Path,
) -> None:
    """Save training accuracy/loss curves and confusion matrix heatmap."""
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
    axes[0].plot(history.history["accuracy"], marker="o", label="Train Accuracy")
    axes[0].plot(history.history["val_accuracy"], marker="o", label="Val Accuracy")
    axes[0].set_title("Model Accuracy per Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()

    axes[1].plot(history.history["loss"], marker="o", label="Train Loss")
    axes[1].plot(history.history["val_loss"], marker="o", label="Val Loss")
    axes[1].set_title("Model Loss per Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(output_dir / "training_curves_run.png", dpi=150)
    plt.close(fig)

    plt.figure(figsize=(6.5, 5.2))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.title(f"Confusion Matrix (Test Accuracy: {test_acc * 100:.2f}%)")
    plt.xlabel("Predicted Category")
    plt.ylabel("True Category")
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix_run.png", dpi=150)
    plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train MobileNetV2 flower classifier (CC Lab 13)."
    )
    parser.add_argument(
        "--epochs", type=int, default=DEFAULT_EPOCHS, help="Training epochs (default: 5)."
    )
    parser.add_argument(
        "--batch-size", type=int, default=BATCH_SIZE, help="Batch size (default: 32)."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("models"),
        help="Directory to save trained model and evaluation artifacts.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(f"TensorFlow version: {tf.__version__}")
    print(f"OpenCV version:     {cv2.__version__}")
    print(f"GPU Available:      {tf.config.list_physical_devices('GPU')}")

    flowers_dir, class_names, _ = download_flowers_dataset()
    image_paths, labels = collect_image_paths(flowers_dir, class_names)
    print(f"Loaded {len(image_paths)} images across {len(class_names)} categories: {class_names}")

    train_ds, val_ds, test_ds, splits = build_datasets(
        image_paths, labels, img_size=IMG_SIZE, batch_size=args.batch_size
    )
    print(
        f"Splits -> Train: {len(splits['X_train_p'])}, "
        f"Val: {len(splits['X_val_p'])}, Test: {len(splits['X_test_p'])}"
    )

    model = build_mobilenetv2_model(num_classes=len(class_names), img_size=IMG_SIZE)
    model.summary()

    history = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs)

    test_loss, test_acc = model.evaluate(test_ds, verbose=0)
    y_probs = model.predict(test_ds, verbose=0)
    y_pred = np.argmax(y_probs, axis=1)

    print(f"\nTest Loss: {test_loss:.4f} | Test Accuracy: {test_acc * 100:.2f}%\n")
    print("Classification Report:")
    print(classification_report(splits["y_test"], y_pred, target_names=class_names))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.output_dir / "flower_mobilenetv2_model.keras"
    model.save(model_path)

    with open(args.output_dir / "class_names.json", "w", encoding="utf-8") as fh:
        json.dump(class_names, fh, indent=2)

    results_df = pd.DataFrame(
        {
            "Image_Path": splits["X_test_p"],
            "True_Label": [class_names[i] for i in splits["y_test"]],
            "Predicted_Label": [class_names[i] for i in y_pred],
            "Confidence_Pct": [
                round(float(y_probs[idx][y_pred[idx]] * 100), 2)
                for idx in range(len(y_pred))
            ],
        }
    )
    results_df.to_csv(args.output_dir / "test_classification_results.csv", index=False)

    cm = confusion_matrix(splits["y_test"], y_pred)
    save_training_plots(history, cm, class_names, test_acc, args.output_dir)
    print(f"Saved model and artifacts to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
