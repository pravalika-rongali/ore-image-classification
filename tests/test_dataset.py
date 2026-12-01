"""
Unit test suite verifying dataset integrity, split isolation, and generator behavior.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import unittest
from src.utils.config_loader import load_config
from src.data.dataset_loader import create_data_generators, get_dataset_distribution


class TestDatasetIntegrity(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.config = load_config()
        cls.train_dir = Path(cls.config["dataset"]["train_dir"])
        cls.val_dir = Path(cls.config["dataset"]["val_dir"])
        cls.test_dir = Path(cls.config["dataset"]["test_dir"])
        cls.classes = cls.config["dataset"]["classes"]

    def test_classes_exist_in_all_splits(self):
        """Verify each class folder exists in train, val, and test splits."""
        for split_dir, split_name in [(self.train_dir, "Train"), (self.val_dir, "Val"), (self.test_dir, "Test")]:
            for c in self.classes:
                class_path = split_dir / c
                self.assertTrue(class_path.exists(), f"Missing class '{c}' in {split_name} split.")
                count = len(list(class_path.glob("*.*")))
                self.assertGreater(count, 0, f"Class '{c}' in {split_name} split has 0 images.")

    def test_zero_data_leakage(self):
        """Verify absolute isolation between train, val, and test image samples."""
        train_files = {f"{p.parent.name}/{p.name}" for p in self.train_dir.glob("*/*.*")}
        val_files = {f"{p.parent.name}/{p.name}" for p in self.val_dir.glob("*/*.*")}
        test_files = {f"{p.parent.name}/{p.name}" for p in self.test_dir.glob("*/*.*")}

        train_val_overlap = train_files.intersection(val_files)
        train_test_overlap = train_files.intersection(test_files)
        val_test_overlap = val_files.intersection(test_files)

        self.assertEqual(len(train_val_overlap), 0, f"Data leakage between Train and Val: {train_val_overlap}")
        self.assertEqual(len(train_test_overlap), 0, f"Data leakage between Train and Test: {train_test_overlap}")
        self.assertEqual(len(val_test_overlap), 0, f"Data leakage between Val and Test: {val_test_overlap}")

    def test_generator_output_shapes(self):
        """Verify batch tensor dimensions and one-hot label dimensions."""
        tr_gen, val_gen, test_gen = create_data_generators("MobileNetV2", self.config)

        x_batch, y_batch = next(test_gen)
        self.assertEqual(x_batch.shape[1:], (224, 224, 3), f"Unexpected image shape: {x_batch.shape}")
        self.assertEqual(y_batch.shape[1], 7, f"Unexpected label shape: {y_batch.shape}")
        self.assertFalse(test_gen.shuffle, "Test generator must have shuffle=False.")


if __name__ == "__main__":
    unittest.main()
