"""Dataset loading, validation, and popularity score engineering.

Preserves the exact feature engineering logic from the original notebook:
    popularity_score = (
        0.20 * views
        + 0.30 * likes
        + 0.15 * shares
        + 0.20 * reposts
        + 0.15 * comments
    )
    scaler = MinMaxScaler()
    content[['popularity_score']] = scaler.fit_transform(content[['popularity_score']])
"""

from __future__ import annotations

from pathlib import Path
from typing import BinaryIO, Union

import pandas as pd
from sklearn.preprocessing import MinMaxScaler

REQUIRED_COLUMNS = [
    "content_id",
    "title",
    "content_type",
    "category",
    "subcategory",
    "views",
    "likes",
    "comments",
    "shares",
    "reposts",
]

NUMERIC_COLUMNS = ["content_id", "views", "likes", "comments", "shares", "reposts"]
TEXT_COLUMNS = ["title", "content_type", "category", "subcategory"]


class DatasetLoadError(Exception):
    """Raised when the CSV dataset cannot be loaded or fails validation."""


def load_and_process_dataset(
    source: Union[str, Path, BinaryIO],
    save_updated_path: Union[str, Path, None] = None,
) -> pd.DataFrame:
    """Load, validate, and engineer popularity_score on the recommendation dataset.

    Args:
        source: Path to content_recommendation.csv or an uploaded file-like buffer.
        save_updated_path: Optional path to export updated_content.csv before scaling,
            matching the notebook's content.to_csv('updated_content.csv', index=False).

    Returns:
        Validated DataFrame containing original columns plus MinMax-scaled popularity_score.
    """
    try:
        content = pd.read_csv(source)
    except FileNotFoundError as exc:
        raise DatasetLoadError(
            f"Dataset file not found: {source}. Place content_recommendation.csv in the project root."
        ) from exc
    except pd.errors.EmptyDataError as exc:
        raise DatasetLoadError("The CSV file is empty. Provide a valid dataset with headers and rows.") from exc
    except pd.errors.ParserError as exc:
        raise DatasetLoadError(f"Could not parse CSV file: {exc}") from exc
    except Exception as exc:
        raise DatasetLoadError(f"Unexpected error while reading dataset: {exc}") from exc

    if content.empty:
        raise DatasetLoadError("The dataset contains headers but no content rows.")

    # Normalize accidental whitespace around headers
    content.columns = [str(col).strip() for col in content.columns]

    missing = [col for col in REQUIRED_COLUMNS if col not in content.columns]
    if missing:
        raise DatasetLoadError(
            f"Dataset is missing required column(s): {', '.join(missing)}."
        )

    # Trim string columns and guard against null text values
    for col in TEXT_COLUMNS:
        if content[col].isna().any():
            raise DatasetLoadError(
                f"Column '{col}' contains missing values. Please clean the dataset before training."
            )
        content[col] = content[col].astype(str).str.strip()
        if (content[col] == "").any():
            raise DatasetLoadError(
                f"Column '{col}' contains blank entries. Please clean the dataset before training."
            )

    # Ensure engagement metrics are valid numeric values
    for col in NUMERIC_COLUMNS:
        numeric_series = pd.to_numeric(content[col], errors="coerce")
        if numeric_series.isna().any():
            raise DatasetLoadError(
                f"Column '{col}' contains non-numeric or missing values."
            )
        if (numeric_series < 0).any():
            raise DatasetLoadError(
                f"Column '{col}' contains negative values, which are not valid engagement counts."
            )
        content[col] = numeric_series.astype(int)

    if len(content) < 4:
        raise DatasetLoadError(
            "Dataset must contain at least 4 rows to split into training and test sets."
        )

    # Exact popularity_score formula from the original notebook
    content["popularity_score"] = (
        0.20 * content["views"]
        + 0.30 * content["likes"]
        + 0.15 * content["shares"]
        + 0.20 * content["reposts"]
        + 0.15 * content["comments"]
    )

    if save_updated_path is not None:
        try:
            content.to_csv(save_updated_path, index=False)
        except OSError:
            # Read-only deployment environments may disallow disk writes; ignore safely.
            pass

    scaler = MinMaxScaler()
    content[["popularity_score"]] = scaler.fit_transform(content[["popularity_score"]])

    return content


def get_updated_csv_bytes(content: pd.DataFrame) -> bytes:
    """Serialize the processed dataset to UTF-8 CSV bytes for download."""
    return content.to_csv(index=False).encode("utf-8")
