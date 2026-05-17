from copy import deepcopy

import pytest
from scipy.sparse import csr_matrix

from src.features import extract_features


class TestExtractFeatures:
    @pytest.fixture
    def test_config(self, config):
        cfg = deepcopy(config)
        cfg.tfidf_min_df = 1
        return cfg

    def test_returns_correct_shapes(self, sample_texts_labels, test_config):
        texts, labels = sample_texts_labels
        X_train, X_test, y_train, y_test, vectorizer = extract_features(
            texts, labels, test_config
        )

        assert isinstance(X_train, csr_matrix)
        assert isinstance(X_test, csr_matrix)
        assert X_train.shape[1] <= test_config.tfidf_max_features
        assert X_train.shape[1] == X_test.shape[1]

    def test_train_test_split_proportions(self, sample_texts_labels, test_config):
        texts, labels = sample_texts_labels
        _, X_test, _, y_test, _ = extract_features(texts, labels, test_config)

        expected_ratio = len(y_test) / len(texts)
        assert abs(expected_ratio - test_config.test_size) < 0.1

    def test_vectorizer_is_fitted(self, sample_texts_labels, test_config):
        texts, labels = sample_texts_labels
        _, _, _, _, vectorizer = extract_features(texts, labels, test_config)

        assert hasattr(vectorizer, "vocabulary_")
        assert len(vectorizer.vocabulary_) > 0
