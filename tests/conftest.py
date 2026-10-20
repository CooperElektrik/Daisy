"""
Shared pytest fixtures for the face_tracker test suite.
"""

from pathlib import Path
import cv2
import numpy as np
import pytest

FIXTURES_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="session")
def fixtures_path() -> Path:
    """Return the Path to the test fixtures directory."""
    return FIXTURES_DIR


@pytest.fixture(scope="session")
def sample_image(fixtures_path) -> np.ndarray:
    """Load sample image containing a face for testing."""
    img_path = fixtures_path / "sample_face.jpg"
    assert img_path.is_file(), f"Sample image not found at {img_path}"
    img = cv2.imread(str(img_path))
    assert img is not None, "Failed to decode sample image"
    return img


@pytest.fixture(scope="session")
def blank_image() -> np.ndarray:
    """Create a black 640x480 test image with no face."""
    return np.zeros((480, 640, 3), dtype=np.uint8)
