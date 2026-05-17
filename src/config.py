import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class ExperimentConfig:
    # Paths
    data_dir: Path = Path("data")
    plots_dir: Path = Path("plots")
    results_dir: Path = Path("data")

    # Dataset
    use_full_dataset: bool = False
    max_samples: Optional[int] = None

    # Preprocessing
    remove_urls: bool = True
    remove_handles: bool = True
    remove_emojis: bool = True
    remove_punctuation: bool = True
    lowercase: bool = True
    use_stemming: bool = True

    # TF-IDF
    tfidf_max_features: int = 5000
    tfidf_ngram_range: tuple = (1, 2)
    tfidf_max_df: float = 0.85
    tfidf_min_df: int = 5

    # Train/Test split
    test_size: float = 0.2
    random_state: int = 42

    # Logging
    log_level: int = logging.INFO
