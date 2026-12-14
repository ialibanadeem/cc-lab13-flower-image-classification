"""Run flower classification inference on a single image (CC Lab 13).

Applies the exact Lab 13 preprocessing pipeline (RGB conversion, 160x160
resizing, 3x3 Gaussian blur denoising, [0, 1] normalization) and predicts
flower category probabilities using a saved `.keras` model.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from tensorflow import keras

IMG_SIZE = 160


def preprocess_image(image_path: Path, img_size: int = IMG_SIZE) -> tuple[np.ndarray, np.ndarray]:
    """Load and preprocess an input image for MobileNetV2 inference."""
    raw_bgr = cv2.imread(str(image_path))
    if raw_bgr is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    orig_rgb = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB)
    denoised = cv2.GaussianBlur(cv2.resize(orig_rgb, (img_size, img_size)), (3, 3), 0)
    normalized = denoised.astype("float32") / 255.0
    return orig_rgb, normalized


def predict_single_image(
    model_path: Path,
    image_path: Path,
    classes_path: Path,
    save_plot: Path | None = None,
) -> tuple[str, float, dict[str, float]]:
    """Load saved model and classify an unseen flower image."""
    model = keras.models.load_model(model_path)
    with open(classes_path, "r", encoding="utf-8") as fh:
        class_names: list[str] = json.load(fh)

    _, proc_norm = preprocess_image(image_path, IMG_SIZE)
    probs = model.predict(np.expand_dims(proc_norm, axis=0), verbose=0)[0]
    pred_idx = int(np.argmax(probs))
    pred_label = class_names[pred_idx]
    pred_conf = float(probs[pred_idx] * 100.0)
    breakdown = {class_names[i]: float(probs[i] * 100.0) for i in range(len(class_names))}

    print(f"Model:              {model_path}")
    print(f"Input Image:        {image_path.name}")
    print(f"Predicted Category: {pred_label.upper()} ({pred_conf:.2f}%)")
    print(
        "All Class Probabilities:",
        {k: f"{v:.2f}%" for k, v in breakdown.items()},
    )

    if save_plot is not None:
        save_plot.parent.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
        axes[0].imshow(proc_norm)
        axes[0].set_title(
            f"Processed Image ({image_path.name})\nPredicted: {pred_label.upper()} ({pred_conf:.2f}%)",
            fontweight="bold",
            color="darkgreen",
        )
        axes[0].axis("off")

        sns.barplot(
            x=probs * 100.0,
            y=class_names,
            hue=class_names,
            palette="viridis",
            legend=False,
            ax=axes[1],
        )
        axes[1].set_xlim(0, 105)
        axes[1].set_xlabel("Confidence (%)")
        axes[1].set_title("Class Prediction Probabilities")
        plt.tight_layout()
        fig.savefig(save_plot, dpi=150)
        plt.close(fig)
        print(f"Saved prediction visualization to: {save_plot}")

    return pred_label, pred_conf, breakdown


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict flower class from a local image using saved Lab 13 model."
    )
    parser.add_argument(
        "--image",
        type=Path,
        required=True,
        help="Path to the input image (e.g., test_images/test_sunflower.jpg).",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("models/flower_mobilenetv2_model.keras"),
        help="Path to saved Keras model (.keras).",
    )
    parser.add_argument(
        "--classes",
        type=Path,
        default=Path("dataset/class_names.json"),
        help="Path to class_names.json.",
    )
    parser.add_argument(
        "--save-plot",
        type=Path,
        default=None,
        help="Optional output path to save the side-by-side prediction plot.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    predict_single_image(args.model, args.image, args.classes, args.save_plot)


if __name__ == "__main__":
    main()
