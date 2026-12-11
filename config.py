"""
Central configuration file for TGL experiments

This file contains all machine-specific paths and settings.
Copy this to other machines and update paths as needed.
"""

from pathlib import Path
import os

# ============================================================================
# DATA PATHS - Update these for your machine
# ============================================================================

# FFCV beton files location
# Structure: FFCV_ROOT / "{dataset}_train.beton" and "{dataset}_test.beton"
FFCV_ROOT = Path(os.environ.get(
    'FFCV_ROOT',
    '/path/to/ffcv'  # set FFCV_ROOT env var to point at your beton dir
))

# Alternative common paths (uncomment the one for your machine):
# FFCV_ROOT = Path('/data/ffcv')
# FFCV_ROOT = Path('~/data/ffcv').expanduser()

# ============================================================================
# EXPERIMENT SETTINGS
# ============================================================================

# Default number of data loading workers
NUM_WORKERS = 4

# Default device
DEFAULT_DEVICE = 'cuda'

# Results directory
RESULTS_ROOT = Path(__file__).parent / 'repro_outputs'

# ============================================================================
# DATASET SETTINGS
# ============================================================================

CIFAR10_CLASSES = 10
CIFAR100_CLASSES = 100

# Image size
CIFAR_IMAGE_SIZE = 32

# ============================================================================
# TRAINING DEFAULTS
# ============================================================================

DEFAULT_BATCH_SIZE = 128
DEFAULT_LR = 0.1
DEFAULT_MOMENTUM = 0.9
DEFAULT_WEIGHT_DECAY = 5e-4

# ============================================================================
# VALIDATION
# ============================================================================

def validate_config():
    """Check if paths exist and are valid"""
    if not FFCV_ROOT.exists():
        print(f"WARNING: FFCV_ROOT does not exist: {FFCV_ROOT}")
        print(f"Please set the correct path in config.py or via FFCV_ROOT environment variable")
        return False
    return True


if __name__ == '__main__':
    print("=" * 70)
    print("TGL Configuration")
    print("=" * 70)
    print(f"FFCV Root: {FFCV_ROOT}")
    print(f"  Exists: {FFCV_ROOT.exists()}")
    if FFCV_ROOT.exists():
        beton_files = list(FFCV_ROOT.glob("*.beton"))
        print(f"  Beton files found: {len(beton_files)}")
        for f in beton_files[:5]:
            print(f"    - {f.name}")
        if len(beton_files) > 5:
            print(f"    ... and {len(beton_files) - 5} more")
    print(f"Results Root: {RESULTS_ROOT}")
    print(f"  Exists: {RESULTS_ROOT.exists()}")
    print("=" * 70)

    if validate_config():
        print("✓ Configuration valid")
    else:
        print("✗ Configuration needs attention")
