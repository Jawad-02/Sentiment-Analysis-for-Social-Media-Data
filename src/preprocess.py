import logging
import re
from typing import List, Optional

import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer

from src.config import ExperimentConfig
from src.exceptions import PreprocessingError

logger = logging.getLogger(__name__)

_URL_PATTERN = re.compile(r"http\S+|www\S+|https\S+")
_HANDLE_PATTERN = re.compile(r"@\w+")
_EMOJI_PATTERN = re.compile(
    "["
    "\U0001F600-\U0001F64F"
    "\U0001F300-\U0001F5FF"
    "\U0001F680-\U0001F6FF"
    "\U0001F1E0-\U0001F1FF"
    "\U00002702-\U000027B0"
    "\U000024C2-\U0001F251"
    "\U0001F900-\U0001F9FF"
    "\U0001FA00-\U0001FA6F"
    "\U0001FA70-\U0001FAFF"
    "\U00002600-\U000026FF"
    "\U0000FE00-\U0000FE0F"
    "]+",
    re.UNICODE,
)
_PUNCTUATION_PATTERN = re.compile(r"[^\w\s]")
_MULTISPACE_PATTERN = re.compile(r"\s+")


def _download_nltk_resources() -> None:
    resources = ["stopwords", "wordnet"]
    for resource in resources:
        try:
            nltk.data.find(f"corpora/{resource}")
        except LookupError:
            nltk.download(resource, quiet=True)


_download_nltk_resources()

_stop_words: Optional[List[str]] = None
_stemmer: Optional[PorterStemmer] = None
_lemmatizer: Optional[WordNetLemmatizer] = None


def _get_stop_words() -> set:
    global _stop_words
    if _stop_words is None:
        _stop_words = set(stopwords.words("english"))
    return _stop_words


def _get_stemmer() -> PorterStemmer:
    global _stemmer
    if _stemmer is None:
        _stemmer = PorterStemmer()
    return _stemmer


def _get_lemmatizer() -> WordNetLemmatizer:
    global _lemmatizer
    if _lemmatizer is None:
        _lemmatizer = WordNetLemmatizer()
    return _lemmatizer


def clean_text(text: str, config: ExperimentConfig) -> str:
    if not isinstance(text, str):
        return ""

    if config.remove_urls:
        text = _URL_PATTERN.sub("", text)

    if config.remove_handles:
        text = _HANDLE_PATTERN.sub("", text)

    if config.remove_emojis:
        text = _EMOJI_PATTERN.sub("", text)

    if config.remove_punctuation:
        text = _PUNCTUATION_PATTERN.sub("", text)

    if config.lowercase:
        text = text.lower()

    text = _MULTISPACE_PATTERN.sub(" ", text).strip()

    return text


def remove_stopwords(tokens: List[str]) -> List[str]:
    stop_words = _get_stop_words()
    return [t for t in tokens if t not in stop_words]


def stem_text(tokens: List[str]) -> List[str]:
    stemmer = _get_stemmer()
    return [stemmer.stem(t) for t in tokens]


def lemmatize_text(tokens: List[str]) -> List[str]:
    lemmatizer = _get_lemmatizer()
    return [lemmatizer.lemmatize(t) for t in tokens]


def preprocess_pipeline(df: pd.DataFrame, config: ExperimentConfig) -> pd.DataFrame:
    logger.info("Applying text preprocessing pipeline ...")

    try:
        df = df.copy()
        df["cleaned_text"] = df["text"].apply(
            lambda t: clean_text(t, config)
        )

        df["tokens"] = df["cleaned_text"].apply(lambda t: t.split())

        df["tokens"] = df["tokens"].apply(remove_stopwords)

        if config.use_stemming:
            df["tokens"] = df["tokens"].apply(stem_text)
        else:
            df["tokens"] = df["tokens"].apply(lemmatize_text)

        df["processed_text"] = df["tokens"].apply(lambda t: " ".join(t))

    except Exception as e:
        raise PreprocessingError(f"Preprocessing failed: {e}") from e

    logger.info("Preprocessing complete")
    return df
