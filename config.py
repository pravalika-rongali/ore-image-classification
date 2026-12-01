"""
Configuration module for Intelligent Ore Image Analysis System.
Contains dataset specifications, model hyperparameters, directory paths,
and geological metadata for the 7 ore classes.
"""

from pathlib import Path

# Base Paths
BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
DATASET_SPLIT_DIR = BASE_DIR / "dataset_split"
SAVED_MODELS_DIR = BASE_DIR / "saved_models"
RESULTS_DIR = BASE_DIR / "results"
REPORTS_DIR = BASE_DIR / "reports"
LOGS_DIR = BASE_DIR / "logs"

# Ensure runtime directories exist
for directory in [SAVED_MODELS_DIR, RESULTS_DIR, REPORTS_DIR, LOGS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Dataset Specifications
CLASS_NAMES = [
    "Biotite",
    "Bornite",
    "Chrysocolla",
    "Malachite",
    "Muscovite",
    "Pyrite",
    "Quartz",
]

# Case-insensitive mapping from directory names to standardized class names
CLASS_MAPPING = {name.lower(): name for name in CLASS_NAMES}
NUM_CLASSES = len(CLASS_NAMES)

# Image Dimensions
IMG_HEIGHT = 224
IMG_WIDTH = 224
IMG_CHANNELS = 3
IMG_SIZE = (IMG_HEIGHT, IMG_WIDTH)
INPUT_SHAPE = (IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS)

# Data Splitting Strategy (60% Train, 20% Val, 20% Test)
TRAIN_RATIO = 0.60
VAL_RATIO = 0.20
TEST_RATIO = 0.20
RANDOM_SEED = 42

# Training Hyperparameters
BATCH_SIZE = 16
# Phase 1: Feature extractor frozen, train classification head
EPOCHS_PHASE1 = 15
LR_PHASE1 = 1e-3

# Phase 2: Fine-tuning top backbone layers
EPOCHS_PHASE2 = 15
LR_PHASE2 = 1e-4

DROPOUT_RATE = 0.3
L2_REG = 1e-4

# Supported Attention Mechanisms
ATTENTION_TYPES = ["baseline", "se", "eca", "cbam"]
DEFAULT_ATTENTION = "se"

# Uncertainty Detection Settings
DEFAULT_CONFIDENCE_THRESHOLD = 0.65
UNCERTAIN_LABEL = "Unknown / Uncertain"

# Geological Metadata for Detailed Ore Profiling & Reports
ORE_METADATA = {
    "Biotite": {
        "formula": "K(Mg,Fe)3(AlSi3O10)(OH,F)2",
        "category": "Phyllosilicate / Mica Group",
        "color": "Dark brown, greenish-black to black",
        "streak": "White to grey",
        "luster": "Vitreous to pearly / splendent",
        "hardness": "2.5 - 3.0 (Mohs)",
        "crystal_system": "Monoclinic (platy/flaky crystal sheets)",
        "economic_uses": "Geological thermochronology, heat insulator, lubricant additive.",
        "visual_features": "Perfect basal cleavage producing thin, flexible, elastic sheets with reflective dark sheen."
    },
    "Bornite": {
        "formula": "Cu5FeS4",
        "category": "Sulfide Mineral / Copper Ore",
        "color": "Copper-red to bronze brown on fresh surface; iridescent purple-blue tarnish ('Peacock Ore')",
        "streak": "Dark grey to grayish-black",
        "luster": "Metallic",
        "hardness": "3.0 (Mohs)",
        "crystal_system": "Orthorhombic (pseudocubic)",
        "economic_uses": "Major high-grade copper ore mineral (~63.3% Cu by weight).",
        "visual_features": "Striking purple, violet, magenta, and peacock-blue iridescent tarnish upon oxidation."
    },
    "Chrysocolla": {
        "formula": "(Cu,Al)2H2Si2O5(OH)4·nH2O",
        "category": "Hydrous Copper Silicate",
        "color": "Bright cyan, sky-blue to bluish-green",
        "streak": "White to pale blue",
        "luster": "Vitreous to waxy or earthy",
        "hardness": "2.5 - 3.5 (Mohs)",
        "crystal_system": "Orthorhombic (often cryptocrystalline/botryoidal)",
        "economic_uses": "Minor copper ore, popular ornamental gemstone and cabochon material.",
        "visual_features": "Vivid turquoise/cyan shades with smooth, botryoidal (grape-like) crusts and chalcedonic appearance."
    },
    "Malachite": {
        "formula": "Cu2CO3(OH)2",
        "category": "Basic Copper Carbonate",
        "color": "Vibrant emerald green to deep forest green",
        "streak": "Pale light green",
        "luster": "Silky, velvety, adamantine to dull",
        "hardness": "3.5 - 4.0 (Mohs)",
        "crystal_system": "Monoclinic (frequently fibrous or concentric banded)",
        "economic_uses": "Copper extraction source, ornamental stone, historical mineral pigment.",
        "visual_features": "Distinctive concentric alternating dark and light green concentric banding patterns."
    },
    "Muscovite": {
        "formula": "KAl2(AlSi3O10)(OH)2",
        "category": "Phyllosilicate / Common White Mica",
        "color": "Colorless, silvery-white, pale yellow or light brown",
        "streak": "White",
        "luster": "Vitreous, pearly or silky",
        "hardness": "2.0 - 2.5 (Mohs)",
        "crystal_system": "Monoclinic (platy/sheet-like)",
        "economic_uses": "High-voltage electrical insulators, capacitors, joint filler, cosmetic glitter.",
        "visual_features": "Transparent to translucent paper-thin flexible sheets with brilliant silvery reflective luster."
    },
    "Pyrite": {
        "formula": "FeS2",
        "category": "Iron Sulfide / 'Fool's Gold'",
        "color": "Brass-yellow to pale gold",
        "streak": "Greenish-black to brownish-black",
        "luster": "High metallic / brilliant",
        "hardness": "6.0 - 6.5 (Mohs)",
        "crystal_system": "Isometric (cubic, pyritohedron, striated crystal faces)",
        "economic_uses": "Sulfur and sulfuric acid production, gold indicator in hydrothermal veins.",
        "visual_features": "Well-formed sharp cubic or pyritohedral crystals, striking metallic brass sheen, striations on faces."
    },
    "Quartz": {
        "formula": "SiO2",
        "category": "Silicate / Tectosilicate Framework",
        "color": "Clear colorless, milky white, smoky grey, amethyst purple, rose pink",
        "streak": "White",
        "luster": "Vitreous (glassy)",
        "hardness": "7.0 (Mohs - Reference standard)",
        "crystal_system": "Trigonal / Hexagonal prisms terminated with rhombohedra",
        "economic_uses": "Semiconductors, piezoelectric oscillators in watches/electronics, optics, glassmaking.",
        "visual_features": "Hexagonal prism terminations, glassy vitreous luster, conchoidal fracturing without cleavage planes."
    }
}
