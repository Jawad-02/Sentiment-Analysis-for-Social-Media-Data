import logging
from pathlib import Path

import pandas as pd

from src.config import ExperimentConfig
from src.exceptions import DataLoadError

logger = logging.getLogger(__name__)

SAMPLE_CSV = "data/sentiment140_sample.csv"


def load_data(config: ExperimentConfig) -> pd.DataFrame:
    if config.use_full_dataset:
        df = _try_load_huggingface(config)
        if df is not None:
            if config.max_samples is not None and len(df) > config.max_samples:
                df = df.sample(n=config.max_samples, random_state=config.random_state)
                logger.info("Sampled %d rows", config.max_samples)
            return df.reset_index(drop=True)

        logger.warning("Full dataset unavailable; falling back to sample")

    csv_path = Path(SAMPLE_CSV)
    if not csv_path.exists():
        raise DataLoadError(
            "Sample CSV not found. Ensure data/sentiment140_sample.csv exists "
            "or set use_full_dataset=True in config and run on a faster connection."
        )

    df = pd.read_csv(csv_path)
    df["target"] = df["target"].astype(int)
    logger.info("Loaded sample dataset: %s", df.shape)
    logger.info("Label distribution:\n%s", df["target"].value_counts().to_string())
    return df.reset_index(drop=True)


def _try_load_huggingface(config: ExperimentConfig) -> pd.DataFrame | None:
    try:
        from datasets import load_dataset

        logger.info("Loading Sentiment140 via HuggingFace datasets ...")
        dataset = load_dataset("sentiment140", split="train", trust_remote_code=True)
        df = dataset.to_pandas()
        df = df[["sentiment", "text"]].rename(columns={"sentiment": "target"})
        df["target"] = df["target"].map({0: 0, 2: 0, 4: 1})

        logger.info("Dataset shape: %s", df.shape)
        logger.info(
            "Label distribution:\n%s",
            df["target"].value_counts().to_string(),
        )
        return df

    except Exception as e:
        logger.warning("HuggingFace load failed: %s", e)
        return None
