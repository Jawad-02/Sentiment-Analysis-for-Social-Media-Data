import numpy as np
import pytest

from src.models import (
    train_naive_bayes,
    train_logistic_regression,
    train_svm,
    train_all_models,
)


@pytest.fixture
def sample_data():
    rng = np.random.RandomState(42)
    X_train = rng.rand(80, 100)
    y_train = rng.randint(0, 2, 80)
    X_test = rng.rand(20, 100)
    y_test = rng.randint(0, 2, 20)
    return X_train, y_train, X_test, y_test


class TestTrainNaiveBayes:
    def test_returns_model_result(self, sample_data):
        X_train, y_train, X_test, y_test = sample_data
        result = train_naive_bayes(X_train, y_train, X_test, y_test)

        assert result.name == "Multinomial Naive Bayes"
        assert 0 <= result.accuracy <= 1
        assert result.confusion.shape == (2, 2)

    def test_non_negative_input_required(self, sample_data):
        X_train, y_train, X_test, y_test = sample_data
        X_train_neg = X_train - 1

        with pytest.raises(Exception):
            train_naive_bayes(X_train_neg, y_train, X_test, y_test)


class TestTrainLogisticRegression:
    def test_returns_model_result(self, sample_data):
        X_train, y_train, X_test, y_test = sample_data
        result = train_logistic_regression(X_train, y_train, X_test, y_test)

        assert result.name == "Logistic Regression"
        assert 0 <= result.accuracy <= 1
        assert result.confusion.shape == (2, 2)


class TestTrainSVM:
    def test_returns_model_result(self, sample_data):
        X_train, y_train, X_test, y_test = sample_data
        result = train_svm(X_train, y_train, X_test, y_test)

        assert result.name == "Support Vector Machine"
        assert 0 <= result.accuracy <= 1
        assert result.confusion.shape == (2, 2)


class TestTrainAllModels:
    def test_returns_three_models(self, sample_data):
        X_train, y_train, X_test, y_test = sample_data
        results = train_all_models(X_train, y_train, X_test, y_test)

        assert len(results) == 3
        assert "Multinomial Naive Bayes" in results
        assert "Logistic Regression" in results
        assert "Support Vector Machine" in results

    def test_all_models_have_metrics(self, sample_data):
        X_train, y_train, X_test, y_test = sample_data
        results = train_all_models(X_train, y_train, X_test, y_test)

        for name, result in results.items():
            assert result.accuracy is not None
            assert result.precision is not None
            assert result.recall is not None
            assert result.f1 is not None
