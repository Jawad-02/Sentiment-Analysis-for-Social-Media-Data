class DataLoadError(Exception):
    """Raised when dataset download or loading fails."""


class PreprocessingError(Exception):
    """Raised when text preprocessing fails."""


class VectorizationError(Exception):
    """Raised when feature extraction (TF-IDF) fails."""


class TrainingError(Exception):
    """Raised when model training fails."""


class EvaluationError(Exception):
    """Raised when model evaluation fails."""
