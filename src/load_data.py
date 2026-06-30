"""
load_data.py
============
CodeAlpha Internship — Task 1: Iris Flower Classification

Purpose:
    Automatically load the Iris dataset using scikit-learn,
    perform basic preprocessing, and save raw + cleaned CSV files.

Outputs:
    - data/raw_iris.csv       : Raw dataset (150 rows × 5 columns)
    - data/cleaned_iris.csv   : Cleaned dataset (no duplicates, validated)
    - logs/data_loading.log   : Detailed execution log

Usage:
    python src/load_data.py

Author: CodeAlpha Intern
Date  : June 2025
"""

# ---------------------------------------------------------------------------
# Standard Library Imports
# ---------------------------------------------------------------------------
import os
import sys
import logging
from pathlib import Path
from datetime import datetime

# ---------------------------------------------------------------------------
# Third-Party Imports
# ---------------------------------------------------------------------------
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris


# ---------------------------------------------------------------------------
# Path Configuration
# ---------------------------------------------------------------------------
# Project root is one level above src/
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR     = PROJECT_ROOT / "data"
LOGS_DIR     = PROJECT_ROOT / "logs"

# Ensure directories exist
DATA_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Logging Configuration
# ---------------------------------------------------------------------------
LOG_FILE = LOGS_DIR / "data_loading.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.FileHandler(LOG_FILE, mode="w", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger("load_data")


# ---------------------------------------------------------------------------
# Functions
# ---------------------------------------------------------------------------

def load_iris_dataset() -> pd.DataFrame:
    """
    Load the Iris dataset from scikit-learn and return a clean DataFrame.

    The Iris dataset contains 150 samples of 3 species of Iris flowers
    (Setosa, Versicolour, Virginica), with 4 features each:
      - sepal_length_cm
      - sepal_width_cm
      - petal_length_cm
      - petal_width_cm

    Returns:
        pd.DataFrame: Raw Iris dataset with feature columns and 'species' label.

    Raises:
        RuntimeError: If the dataset cannot be loaded.
    """
    logger.info("=" * 60)
    logger.info("Loading Iris dataset from scikit-learn ...")
    logger.info("=" * 60)

    try:
        iris = load_iris(as_frame=False)

        # Build DataFrame with readable column names
        df = pd.DataFrame(
            data=iris.data,
            columns=["sepal_length_cm", "sepal_width_cm",
                     "petal_length_cm", "petal_width_cm"]
        )

        # Map integer targets to species names
        species_map = {0: "setosa", 1: "versicolor", 2: "virginica"}
        df["species"] = [species_map[t] for t in iris.target]

        logger.info("Dataset loaded successfully.")
        logger.info(f"  Shape          : {df.shape}")
        logger.info(f"  Columns        : {list(df.columns)}")
        logger.info(f"  Species counts : {df['species'].value_counts().to_dict()}")
        logger.info(f"  Memory usage   : {df.memory_usage(deep=True).sum() / 1024:.2f} KB")

        return df

    except Exception as exc:
        logger.error(f"Failed to load Iris dataset: {exc}", exc_info=True)
        raise RuntimeError(f"Dataset loading failed: {exc}") from exc


def save_raw_csv(df: pd.DataFrame) -> Path:
    """
    Save the raw (unmodified) Iris dataset to data/raw_iris.csv.

    Args:
        df (pd.DataFrame): Raw Iris DataFrame.

    Returns:
        Path: Path to the saved CSV file.

    Raises:
        IOError: If the file cannot be written.
    """
    output_path = DATA_DIR / "raw_iris.csv"
    try:
        df.to_csv(output_path, index=False, encoding="utf-8")
        logger.info(f"Raw CSV saved  -> {output_path}")
        return output_path
    except Exception as exc:
        logger.error(f"Failed to save raw CSV: {exc}", exc_info=True)
        raise IOError(f"Could not save raw CSV: {exc}") from exc


def preprocess_and_clean(df: pd.DataFrame) -> pd.DataFrame:
    """
    Perform basic data quality checks and cleaning on the Iris dataset.

    Steps:
        1. Check for and report missing values
        2. Check for and remove duplicate rows
        3. Validate feature value ranges
        4. Confirm species label integrity
        5. Reset the index

    Args:
        df (pd.DataFrame): Raw Iris DataFrame.

    Returns:
        pd.DataFrame: Cleaned Iris DataFrame.
    """
    logger.info("-" * 50)
    logger.info("Starting data preprocessing & cleaning ...")

    df_clean = df.copy()
    original_shape = df_clean.shape

    # 1. Missing Values
    missing = df_clean.isnull().sum()
    if missing.any():
        logger.warning(f"Missing values detected:\n{missing[missing > 0]}")
        df_clean.dropna(inplace=True)
        logger.info(f"  Rows dropped (NaN)  : {original_shape[0] - len(df_clean)}")
    else:
        logger.info("  Missing values      : None [OK]")

    # 2. Duplicate Rows
    n_duplicates = df_clean.duplicated().sum()
    if n_duplicates > 0:
        logger.warning(f"  Duplicate rows found: {n_duplicates}. Removing ...")
        df_clean.drop_duplicates(inplace=True)
        logger.info(f"  Rows after dedup    : {len(df_clean)}")
    else:
        logger.info(f"  Duplicate rows      : {n_duplicates} ✓")

    # 3. Feature Range Validation
    feature_cols = ["sepal_length_cm", "sepal_width_cm",
                    "petal_length_cm", "petal_width_cm"]
    for col in feature_cols:
        if (df_clean[col] < 0).any():
            logger.warning(f"  Negative values in column: {col}")
        else:
            logger.info(f"  {col:<22} range: [{df_clean[col].min():.2f}, "
                        f"{df_clean[col].max():.2f}] [OK]")

    # 4. Species Label Integrity
    valid_species = {"setosa", "versicolor", "virginica"}
    actual_species = set(df_clean["species"].unique())
    if actual_species == valid_species:
        logger.info(f"  Species labels      : {sorted(actual_species)} [OK]")
    else:
        logger.warning(f"  Unexpected species  : {actual_species}")

    # 5. Reset Index
    df_clean.reset_index(drop=True, inplace=True)

    logger.info(f"Preprocessing complete. Shape: {original_shape} -> {df_clean.shape}")
    return df_clean


def save_cleaned_csv(df: pd.DataFrame) -> Path:
    """
    Save the cleaned Iris dataset to data/cleaned_iris.csv.

    Args:
        df (pd.DataFrame): Cleaned Iris DataFrame.

    Returns:
        Path: Path to the saved CSV file.

    Raises:
        IOError: If the file cannot be written.
    """
    output_path = DATA_DIR / "cleaned_iris.csv"
    try:
        df.to_csv(output_path, index=False, encoding="utf-8")
        logger.info(f"Cleaned CSV saved  -> {output_path}")
        return output_path
    except Exception as exc:
        logger.error(f"Failed to save cleaned CSV: {exc}", exc_info=True)
        raise IOError(f"Could not save cleaned CSV: {exc}") from exc


def log_dataset_summary(df: pd.DataFrame) -> None:
    """
    Log a detailed statistical summary of the final cleaned dataset.

    Args:
        df (pd.DataFrame): Cleaned Iris DataFrame.
    """
    logger.info("=" * 60)
    logger.info("DATASET SUMMARY")
    logger.info("=" * 60)
    logger.info(f"  Total samples   : {len(df)}")
    logger.info(f"  Total features  : {len(df.columns) - 1}")
    logger.info(f"  Target classes  : {sorted(df['species'].unique())}")
    logger.info("")
    logger.info("Descriptive Statistics:")
    desc = df.describe().round(4)
    logger.info(f"\n{desc.to_string()}")
    logger.info("=" * 60)


# ---------------------------------------------------------------------------
# Main Entry Point
# ---------------------------------------------------------------------------

def main() -> None:
    """
    Main execution function for the data loading pipeline.

    Steps:
        1. Load raw Iris dataset from scikit-learn
        2. Save raw CSV
        3. Preprocess and clean data
        4. Save cleaned CSV
        5. Log summary statistics
    """
    start_time = datetime.now()
    logger.info(f"Data loading pipeline started at {start_time.strftime('%Y-%m-%d %H:%M:%S')}")

    try:
        # Step 1: Load dataset
        df_raw = load_iris_dataset()

        # Step 2: Save raw CSV
        raw_path = save_raw_csv(df_raw)

        # Step 3: Clean data
        df_clean = preprocess_and_clean(df_raw)

        # Step 4: Save cleaned CSV
        clean_path = save_cleaned_csv(df_clean)

        # Step 5: Summary
        log_dataset_summary(df_clean)

        end_time = datetime.now()
        elapsed = (end_time - start_time).total_seconds()
        logger.info(f"Pipeline completed successfully in {elapsed:.2f} seconds.")
        logger.info("Outputs:")
        logger.info(f"  -> {raw_path}")
        logger.info(f"  -> {clean_path}")

    except Exception as exc:
        logger.critical(f"Pipeline failed: {exc}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
