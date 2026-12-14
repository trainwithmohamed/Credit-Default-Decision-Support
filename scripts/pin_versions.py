"""Print a pinned requirements.txt from the CURRENT environment.

Run it in the same environment that trained the model (where notebooks 03 and 04 ran):
    python scripts/pin_versions.py > requirements.txt
"""
import platform
from importlib import metadata

PACKAGES = ["streamlit", "pandas", "numpy", "scipy", "scikit-learn", "lightgbm", "shap", "joblib", "matplotlib"]

print(f"# Generated with Python {platform.python_version()} - choose the same Python version when deploying.")
for name in PACKAGES:
    try:
        print(f"{name}=={metadata.version(name)}")
    except metadata.PackageNotFoundError:
        print(f"# {name} is not installed in this environment")
