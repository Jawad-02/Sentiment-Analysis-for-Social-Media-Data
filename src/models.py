import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from src.config import ExperimentConfig
from src.exceptions import EvaluationError, TrainingError

logger = logging.getLogger(__name__)


@dataclass
class ModelResult:
    name: str
    model: Any
    accuracy: float
    precision: float
    recall: float
    f1: float
    confusion: np.ndarray
    classification_report: str


ModelResults = Dict[str, ModelResult]


def _compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, Any]:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average="weighted"),
        "recall": recall_score(y_true, y_pred, average="weighted"),
        "f1": f1_score(y_true, y_pred, average="weighted"),
        "confusion": confusion_matrix(y_true, y_pred),
        "report": classification_report(y_true, y_pred, digits=4),
    }


def _build_result(
    name: str,
    model: Any,
    y_test: np.ndarray,
    y_pred: np.ndarray,
) -> ModelResult:
    metrics = _compute_metrics(y_test, y_pred)
    return ModelResult(
        name=name,
        model=model,
        accuracy=metrics["accuracy"],
        precision=metrics["precision"],
        recall=metrics["recall"],
        f1=metrics["f1"],
        confusion=metrics["confusion"],
        classification_report=metrics["report"],
    )


def train_naive_bayes(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> ModelResult:
    logger.info("Training Multinomial Naive Bayes ...")
    try:
        model = MultinomialNB()
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        result = _build_result("Multinomial Naive Bayes", model, y_test, y_pred)
        logger.info("NB Accuracy: %.4f", result.accuracy)
        return result
    except Exception as e:
        raise TrainingError(f"Naive Bayes training failed: {e}") from e


def train_logistic_regression(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> ModelResult:
    logger.info("Training Logistic Regression ...")
    try:
        model = LogisticRegression(
            max_iter=1000,
            random_state=42,
        )
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        result = _build_result("Logistic Regression", model, y_test, y_pred)
        logger.info("LR Accuracy: %.4f", result.accuracy)
        return result
    except Exception as e:
        raise TrainingError(f"Logistic Regression training failed: {e}") from e


def train_svm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> ModelResult:
    logger.info("Training Linear SVM ...")
    try:
        model = LinearSVC(
            random_state=42,
            dual="auto",
            max_iter=2000,
        )
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        result = _build_result("Support Vector Machine", model, y_test, y_pred)
        logger.info("SVM Accuracy: %.4f", result.accuracy)
        return result
    except Exception as e:
        raise TrainingError(f"SVM training failed: {e}") from e


def train_all_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> ModelResults:
    results: ModelResults = {}

    nb_result = train_naive_bayes(X_train, y_train, X_test, y_test)
    results[nb_result.name] = nb_result

    lr_result = train_logistic_regression(X_train, y_train, X_test, y_test)
    results[lr_result.name] = lr_result

    svm_result = train_svm(X_train, y_train, X_test, y_test)
    results[svm_result.name] = svm_result

    return results
