"""Download and verify the Kaggle Flowers Recognition dataset (Lab 13).

Uses `kagglehub` to fetch `alxmamaev/flowers-recognition` and prints the
discovered categories and image counts.
"""

from __future__ import annotations

import os
from pathlib import Path
import kagglehub

VALID_EXTS = (".jpg", ".jpeg", ".png")
DATASET_SLUG = "alxmamaev/flowers-recognition"


def resolve_flowers_dir(dataset_root: str) -> str:
    """Return the directory directly containing class subdirectories."""
    nested = os.path.join(dataset_root, "flowers")
    return nested if os.path.isdir(nested) else dataset_root


def download_flowers_dataset() -> tuple[str, list[str], dict[str, int]]:
    """Download the Flowers Recognition dataset and summarize class counts."""
    dataset_root = kagglehub.dataset_download(DATASET_SLUG)
    flowers_dir = resolve_flowers_dir(dataset_root)

    class_names = sorted(
        d
        for d in os.listdir(flowers_dir)
        if os.path.isdir(os.path.join(flowers_dir, d))
    )

    counts: dict[str, int] = {}
    for category in class_names:
        cat_dir = os.path.join(flowers_dir, category)
        counts[category] = sum(
            1
            for fname in os.listdir(cat_dir)
            if fname.lower().endswith(VALID_EXTS)
        )

    return flowers_dir, class_names, counts


def main() -> None:
    flowers_dir, class_names, counts = download_flowers_dataset()
    total = sum(counts.values())
    print(f"Dataset directory: {Path(flowers_dir).resolve()}")
    print(f"Number of categories: {len(class_names)}")
    print(f"Image categories: {class_names}")
    print(f"Total images: {total}")
    for category, count in counts.items():
        print(f"  - {category:<12} {count:>5}")


if __name__ == "__main__":
    main()
