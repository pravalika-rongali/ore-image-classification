"""
Configuration loader and validator for the Ore Image Classification Thesis.
Loads parameters from configs/config.yaml and validates hardware/environment constraints.
"""

from pathlib import Path
from typing import Any, Dict
import yaml


def get_project_root() -> Path:
    """Returns the absolute root directory of the project."""
    return Path(__file__).resolve().parent.parent.parent


def load_config(config_path: Path = None) -> Dict[str, Any]:
    """
    Loads and parses YAML configuration file.
    Validates essential dataset paths and directories.
    """
    if config_path is None:
        config_path = get_project_root() / "configs" / "config.yaml"

    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found at: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # Validate essential dataset paths
    train_p = Path(config["dataset"]["train_dir"])
    val_p = Path(config["dataset"]["val_dir"])
    test_p = Path(config["dataset"]["test_dir"])

    for name, p in [("Train", train_p), ("Val", val_p), ("Test", test_p)]:
        if not p.exists():
            raise FileNotFoundError(f"Dataset path for {name} does not exist: {p}")

    # Ensure output directories exist
    for dir_key in ["saved_models_dir", "plots_dir", "reports_dir", "gradcam_dir"]:
        p = Path(config["paths"][dir_key])
        p.mkdir(parents=True, exist_ok=True)

    return config


if __name__ == "__main__":
    cfg = load_config()
    print("Configuration loaded successfully!")
    print(f"Project Name : {cfg['project']['name']}")
    print(f"Num Classes  : {cfg['dataset']['num_classes']}")
    print(f"Classes      : {cfg['dataset']['classes']}")
