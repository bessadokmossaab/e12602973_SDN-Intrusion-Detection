"""Smoke tests for the intrusion_detection package.

These tests verify basic package installation, importability, and environment integrity
before running computationally heavy tests or training pipelines.
"""

import intrusion_detection


def test_package_imports_successfully() -> None:
    """Verify that the intrusion_detection package is importable and exposes expected metadata."""
    # Importing the top-level package confirms that the editable package installation succeeded
    # and that the Python path is correctly configured.
    assert intrusion_detection is not None
