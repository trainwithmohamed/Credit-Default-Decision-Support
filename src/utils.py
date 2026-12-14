"""Shared configuration and path utilities for Task 3."""
from pathlib import Path
import pandas as pd

RANDOM_STATE = 42
TARGET_COL = "TARGET"
ID_COL = "SK_ID_CURR"


def get_task3_root() -> Path:
    """Return the Task 3 folder root regardless of current working directory."""
    return Path(__file__).resolve().parent.parent


def resolve_clean_data_path(task3_root: Path | None = None) -> Path:
    """Locate the cleaned dataset produced by Task 1 across local or parent folders."""
    root = task3_root or get_task3_root()
    project_root = root.parent

    candidates = [
        root / "data" / "interim" / "application_clean.parquet",
        root / "data" / "interim" / "application_clean.csv",
        project_root / "data" / "interim" / "application_clean.parquet",
        project_root / "data" / "interim" / "application_clean.csv",
        project_root / "task2_package" / "data" / "interim" / "application_clean.parquet",
        project_root / "task2_package" / "data" / "interim" / "application_clean.csv",
    ]
    for path in candidates:
        if path.exists():
            return path

    raise FileNotFoundError(
        "Cleaned dataset not found. Expected application_clean.parquet or "
        "application_clean.csv in data/interim/ or ../task2_package/data/interim/."
    )


def load_clean_data(path: Path) -> pd.DataFrame:
    """Load cleaned application dataset from Parquet or CSV."""
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)
