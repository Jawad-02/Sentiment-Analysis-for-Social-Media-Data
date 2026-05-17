#!/usr/bin/env python3
"""
Sentiment Analysis on Social Media Data
Machine Learning Course Project

Pipeline:
  1. Load Sentiment140 dataset
  2. Preprocess text (URLs, handles, emojis, stop words, stemming)
  3. Extract features with TF-IDF
  4. Train Multinomial NB, Logistic Regression, and Linear SVM
  5. Evaluate and generate plots
"""

import logging
import sys

import numpy as np

from src.config import ExperimentConfig
from src.data_loader import load_data
from src.features import extract_features
from src.models import train_all_models
from src.preprocess import preprocess_pipeline
from src.visualize import generate_all_plots


def setup_logging(config: ExperimentConfig) -> None:
    logging.basicConfig(
        level=config.log_level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
    )


def run_pipeline(config: ExperimentConfig) -> None:
    logger = logging.getLogger(__name__)
    logger.info("=" * 60)
    logger.info("Sentiment Analysis on Social Media Data")
    logger.info("=" * 60)

    logger.info("Step 1/5: Loading dataset ...")
    df = load_data(config)

    logger.info("Step 2/5: Preprocessing text ...")
    df = preprocess_pipeline(df, config)

    logger.info("Step 3/5: Extracting features (TF-IDF) ...")
    X_train, X_test, y_train, y_test, vectorizer = extract_features(
        np.array(df["processed_text"].tolist()),
        np.array(df["target"].tolist()),
        config,
    )

    logger.info("Step 4/5: Training models ...")
    results = train_all_models(X_train, y_train, X_test, y_test)

    logger.info("\n--- Classification Reports ---")
    for name, result in results.items():
        logger.info("\n%s:\n%s", name, result.classification_report)

    logger.info("Step 5/5: Generating visualizations ...")
    generate_all_plots(results, config.plots_dir)

    best_model = max(results.values(), key=lambda r: r.accuracy)
    logger.info("=" * 60)
    logger.info("Best model: %s with accuracy %.4f", best_model.name, best_model.accuracy)
    logger.info("=" * 60)
    logger.info("Pipeline complete. Plots saved to %s", config.plots_dir)


def main() -> None:
    config = ExperimentConfig()
    setup_logging(config)
    run_pipeline(config)


if __name__ == "__main__":
    main()
