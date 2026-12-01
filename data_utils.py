"""
Data utility functions for the Intelligent Ore Image Analysis System:
- Stratified dataset splitting (60% Train / 20% Val / 20% Test)
- Pipeline loading with tf.data
- Augmentation pipeline
- Dataset verification and integrity checks
"""

import os
import shutil
from pathlib import Path
from typing import Dict, Tuple, Optional
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split

import config


def find_valid_images_by_class(dataset_dir: Path) -> Dict[str, list]:
    """
    Scans the dataset directory and returns a dictionary mapping
    standardized class names to lists of image file paths.
    """
    valid_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    class_images = {cls_name: [] for cls_name in config.CLASS_NAMES}

    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    for entry in dataset_dir.iterdir():
        if entry.is_dir():
            folder_name_lower = entry.name.lower()
            matching_class = config.CLASS_MAPPING.get(folder_name_lower)
            if matching_class:
                for img_path in entry.iterdir():
                    if img_path.is_file() and img_path.suffix.lower() in valid_extensions:
                        class_images[matching_class].append(img_path)

    return class_images


def prepare_dataset_splits(
    source_dir: Path = config.DATASET_DIR,
    target_dir: Path = config.DATASET_SPLIT_DIR,
    train_ratio: float = config.TRAIN_RATIO,
    val_ratio: float = config.VAL_RATIO,
    test_ratio: float = config.TEST_RATIO,
    random_state: int = config.RANDOM_SEED,
    force_recreate: bool = False
) -> Dict[str, Dict[str, int]]:
    """
    Creates stratified Train / Val / Test splits (default 60/20/20)
    avoiding data leakage across subsets.
    """
    train_dir = target_dir / "train"
    val_dir = target_dir / "val"
    test_dir = target_dir / "test"

    # Check if split already exists and is non-empty
    if not force_recreate and train_dir.exists() and val_dir.exists() and test_dir.exists():
        existing_counts = {}
        for split_name, s_dir in [("train", train_dir), ("val", val_dir), ("test", test_dir)]:
            existing_counts[split_name] = {}
            for cls_name in config.CLASS_NAMES:
                cls_folder = s_dir / cls_name
                if not cls_folder.exists():
                    cls_folder = s_dir / cls_name.lower()
                count = len(list(cls_folder.glob("*.*"))) if cls_folder.exists() else 0
                existing_counts[split_name][cls_name] = count

        total_existing = sum(sum(v.values()) for v in existing_counts.values())
        if total_existing > 0:
            print(f"[data_utils] Using existing split at {target_dir} ({total_existing} total images).")
            return existing_counts

    print(f"[data_utils] Creating new stratified split from {source_dir} -> {target_dir}...")
    class_images = find_valid_images_by_class(source_dir)

    all_paths = []
    all_labels = []
    for cls_name, paths in class_images.items():
        all_paths.extend(paths)
        all_labels.extend([cls_name] * len(paths))

    if not all_paths:
        raise ValueError(f"No valid images found in {source_dir} across classes: {config.CLASS_NAMES}")

    all_paths = np.array(all_paths)
    all_labels = np.array(all_labels)

    # First split: train+val vs test
    test_size_frac = test_ratio
    train_val_paths, test_paths, train_val_labels, test_labels = train_test_split(
        all_paths, all_labels,
        test_size=test_size_frac,
        stratify=all_labels,
        random_state=random_state
    )

    # Second split: train vs val
    val_size_frac = val_ratio / (train_ratio + val_ratio)
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        train_val_paths, train_val_labels,
        test_size=val_size_frac,
        stratify=train_val_labels,
        random_state=random_state
    )

    # Recreate target directories
    if target_dir.exists() and force_recreate:
        shutil.rmtree(target_dir)

    splits_data = {
        "train": (train_paths, train_labels, train_dir),
        "val": (val_paths, val_labels, val_dir),
        "test": (test_paths, test_labels, test_dir),
    }

    split_counts = {}
    for split_name, (paths, labels, dest_dir) in splits_data.items():
        dest_dir.mkdir(parents=True, exist_ok=True)
        split_counts[split_name] = {cls_name: 0 for cls_name in config.CLASS_NAMES}

        for path, label in zip(paths, labels):
            class_folder = dest_dir / label
            class_folder.mkdir(parents=True, exist_ok=True)
            dest_file = class_folder / Path(path).name
            shutil.copy2(path, dest_file)
            split_counts[split_name][label] += 1

    print(f"[data_utils] Stratified split complete!")
    print(f"  Train: {len(train_paths)} | Val: {len(val_paths)} | Test: {len(test_paths)} | Total: {len(all_paths)}")
    return split_counts


def get_data_augmentation() -> tf.keras.Sequential:
    """
    Data augmentation pipeline for training ore images.
    Applies geometric and photometric transformations to combat overfitting.
    """
    return tf.keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical", name="aug_flip"),
        layers.RandomRotation(0.15, fill_mode="reflect", name="aug_rotation"),
        layers.RandomZoom(0.15, fill_mode="reflect", name="aug_zoom"),
        layers.RandomTranslation(0.1, 0.1, fill_mode="reflect", name="aug_translation"),
        layers.RandomContrast(0.2, name="aug_contrast"),
    ], name="data_augmentation")


def load_datasets(
    split_dir: Path = config.DATASET_SPLIT_DIR,
    batch_size: int = config.BATCH_SIZE,
    img_size: Tuple[int, int] = config.IMG_SIZE,
    augment: bool = True
) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]:
    """
    Loads Train, Validation, and Test datasets using tf.keras.utils.image_dataset_from_directory.
    Applies data augmentation to training set if augment=True.
    Test set is deterministic (shuffle=False) for reproducible metric calculations.
    """
    train_dir = split_dir / "train"
    val_dir = split_dir / "val"
    test_dir = split_dir / "test"

    if not (train_dir.exists() and val_dir.exists() and test_dir.exists()):
        raise FileNotFoundError(
            f"Dataset splits not found in {split_dir}. Run prepare_dataset_splits() first."
        )

    # Verify matching classes in directory
    # Sort directory class names to ensure consistent label order
    raw_class_names = sorted([d.name for d in train_dir.iterdir() if d.is_dir()])

    # Load Train Dataset
    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        labels="inferred",
        label_mode="categorical",
        class_names=raw_class_names,
        color_mode="rgb",
        batch_size=batch_size,
        image_size=img_size,
        shuffle=True,
        seed=config.RANDOM_SEED
    )

    # Load Validation Dataset
    val_ds = tf.keras.utils.image_dataset_from_directory(
        val_dir,
        labels="inferred",
        label_mode="categorical",
        class_names=raw_class_names,
        color_mode="rgb",
        batch_size=batch_size,
        image_size=img_size,
        shuffle=False
    )

    # Load Test Dataset (shuffle=False for evaluation)
    test_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        labels="inferred",
        label_mode="categorical",
        class_names=raw_class_names,
        color_mode="rgb",
        batch_size=batch_size,
        image_size=img_size,
        shuffle=False
    )

    # Apply Augmentation to Training Set
    if augment:
        aug_layer = get_data_augmentation()
        train_ds = train_ds.map(
            lambda x, y: (aug_layer(x, training=True), y),
            num_parallel_calls=tf.data.AUTOTUNE
        )

    train_ds = train_ds.prefetch(buffer_size=tf.data.AUTOTUNE)
    val_ds = val_ds.prefetch(buffer_size=tf.data.AUTOTUNE)
    test_ds = test_ds.prefetch(buffer_size=tf.data.AUTOTUNE)

    return train_ds, val_ds, test_ds


def get_test_labels_and_predictions(model: tf.keras.Model, test_ds: tf.data.Dataset) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Evaluates model on test_ds and returns:
    - true_classes: 1D numpy array of true class indices
    - pred_classes: 1D numpy array of predicted class indices
    - pred_probs: 2D numpy array of predicted class probabilities
    """
    true_labels = []
    for _, y_batch in test_ds:
        true_labels.append(y_batch.numpy())
    true_labels = np.vstack(true_labels)
    true_classes = np.argmax(true_labels, axis=1)

    pred_probs = model.predict(test_ds, verbose=0)
    pred_classes = np.argmax(pred_probs, axis=1)

    return true_classes, pred_classes, pred_probs


if __name__ == "__main__":
    print("Testing data_utils pipeline...")
    # Test split preparation
    counts = prepare_dataset_splits(force_recreate=False)
    print("Split summary:", counts)
