"""
Modular dataset loading pipeline for Ore Image Classification.
Enforces model-specific preprocessing, zero double-normalization, and strict test data isolation.
"""

import sys
from pathlib import Path
from typing import Dict, Tuple

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from src.utils.config_loader import load_config


def get_preprocessing_function(model_name: str):
    """
    Returns the appropriate model-specific preprocessing function to avoid
    double-normalization bugs (e.g. dividing by 255 twice).
    """
    model_name_lower = model_name.lower()
    if "efficientnet" in model_name_lower:
        from tensorflow.keras.applications.efficientnet import preprocess_input
        return preprocess_input, None
    elif "mobilenet_v2" in model_name_lower or "mobilenetv2" in model_name_lower:
        from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
        return preprocess_input, None
    elif "mobilenet" in model_name_lower:
        from tensorflow.keras.applications.mobilenet import preprocess_input
        return preprocess_input, None
    elif "alexnet" in model_name_lower:
        # AlexNet from scratch uses standard [0, 1] normalization
        return None, 1.0 / 255.0
    else:
        # Default fallback
        return None, 1.0 / 255.0


def create_data_generators(
    model_name: str,
    config: Dict = None
) -> Tuple[ImageDataGenerator, ImageDataGenerator, ImageDataGenerator]:
    """
    Constructs train, validation, and test data generators.
    Enforces shuffle=False for validation and test generators to maintain label alignment.
    """
    if config is None:
        config = load_config()

    train_dir = Path(config["dataset"]["train_dir"])
    val_dir = Path(config["dataset"]["val_dir"])
    test_dir = Path(config["dataset"]["test_dir"])
    img_size = tuple(config["dataset"]["image_size"])
    batch_size = config["dataset"]["batch_size"]
    seed = config["project"]["seed"]

    prep_fn, rescale = get_preprocessing_function(model_name)
    aug_cfg = config["augmentation"]

    # Training generator with geologically valid domain augmentation
    train_datagen = ImageDataGenerator(
        preprocessing_function=prep_fn,
        rescale=rescale,
        rotation_range=aug_cfg["rotation_range"],
        width_shift_range=aug_cfg["width_shift_range"],
        height_shift_range=aug_cfg["height_shift_range"],
        shear_range=aug_cfg["shear_range"],
        zoom_range=aug_cfg["zoom_range"],
        horizontal_flip=aug_cfg["horizontal_flip"],
        vertical_flip=aug_cfg["vertical_flip"],
        fill_mode=aug_cfg["fill_mode"]
    )

    # Validation and Test generators strictly without augmentation
    eval_datagen = ImageDataGenerator(
        preprocessing_function=prep_fn,
        rescale=rescale
    )

    train_generator = train_datagen.flow_from_directory(
        str(train_dir),
        target_size=img_size,
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=True,
        seed=seed
    )

    val_generator = eval_datagen.flow_from_directory(
        str(val_dir),
        target_size=img_size,
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=False
    )

    test_generator = eval_datagen.flow_from_directory(
        str(test_dir),
        target_size=img_size,
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=False
    )

    return train_generator, val_generator, test_generator


def get_dataset_distribution(config: Dict = None) -> pd.DataFrame:
    """
    Scans the dataset directory and returns a DataFrame summarizing counts per class and split.
    """
    if config is None:
        config = load_config()

    classes = config["dataset"]["classes"]
    splits = {
        "Train": Path(config["dataset"]["train_dir"]),
        "Val": Path(config["dataset"]["val_dir"]),
        "Test": Path(config["dataset"]["test_dir"])
    }

    records = []
    for split_name, split_path in splits.items():
        row = {"Split": split_name}
        total = 0
        for c in classes:
            c_dir = split_path / c
            count = len(list(c_dir.glob("*.*"))) if c_dir.exists() else 0
            row[c] = count
            total += count
        row["Total"] = total
        records.append(row)

    return pd.DataFrame(records)


if __name__ == "__main__":
    df_summary = get_dataset_distribution()
    print("Dataset Distribution Summary:")
    print(df_summary.to_string(index=False))

    print("\nTesting Generator instantiation for MobileNetV2...")
    tr, vl, ts = create_data_generators("MobileNetV2")
    print(f"Train samples: {tr.samples}, Classes: {tr.num_classes}")
    print(f"Val samples  : {vl.samples}")
    print(f"Test samples : {ts.samples}")
