import logging
from typing import Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

from src.config import ExperimentConfig
from src.exceptions import VectorizationError

logger = logging.getLogger(__name__)


def extract_features(
    texts: np.ndarray,
    labels: np.ndarray,
    config: ExperimentConfig,
) -> Tuple:
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            texts,
            labels,
            test_size=config.test_size,
            random_state=config.random_state,
            stratify=labels,
        )

        logger.info(
            "Train size: %d, Test size: %d",
            len(X_train),
            len(X_test),
        )

        vectorizer = TfidfVectorizer(
            max_features=config.tfidf_max_features,
            ngram_range=config.tfidf_ngram_range,
            max_df=config.tfidf_max_df,
            min_df=config.tfidf_min_df,
            stop_words="english",
        )

        X_train_vec = vectorizer.fit_transform(X_train)
        X_test_vec = vectorizer.transform(X_test)

        logger.info(
            "TF-IDF matrix shape — Train: %s, Test: %s",
            X_train_vec.shape,
            X_test_vec.shape,
        )

        return X_train_vec, X_test_vec, y_train, y_test, vectorizer

    except Exception as e:
        raise VectorizationError(f"TF-IDF vectorization failed: {e}") from e
