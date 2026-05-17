from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import ExperimentConfig


@pytest.fixture
def sample_tweets() -> pd.DataFrame:
    return pd.DataFrame({
        "target": [0, 1, 0, 1, 0],
        "text": [
            "I hate this product so much @badservice http://example.com 😡",
            "Absolutely love this! Great work @team 🎉 https://test.com",
            "This is terrible, worst experience ever 😠",
            "Amazing quality and fast delivery! So happy 😊",
            "Not good at all, very disappointed 👎",
        ],
    })


@pytest.fixture
def config() -> ExperimentConfig:
    return ExperimentConfig(
        data_dir=Path("/tmp/sentiment_test_data"),
        plots_dir=Path("/tmp/sentiment_test_plots"),
        results_dir=Path("/tmp/sentiment_test_data"),
        use_full_dataset=False,
        remove_urls=True,
        remove_handles=True,
        remove_emojis=True,
        remove_punctuation=True,
        lowercase=True,
        use_stemming=True,
    )


@pytest.fixture
def sample_texts_labels() -> tuple:
    texts = np.array([
        "this movie is great and wonderful",
        "terrible movie worst ever boring",
        "amazing film loved every minute",
        "hate this film waste of time",
        "pretty good not bad at all",
        "fantastic show absolutely brilliant",
        "worst thing i have ever watched",
        "loved every second of this film",
        "boring and predictable storyline",
        "excellent acting and great script",
        "complete waste of time and money",
        "highly recommend this to everyone",
        "not worth watching at all",
        "superb direction and cinematography",
        "poorly executed and poorly written",
        "outstanding performance by the cast",
        "disappointing and overhyped movie",
        "thoroughly enjoyed every moment",
        "mediocre at best nothing special",
        "absolutely phenomenal and captivating",
        "dreadful acting and terrible plot",
        "masterpiece of modern cinema",
        "skip this one not worth it",
        "beautifully crafted and emotionally moving",
    ])
    labels = np.array([
        1, 0, 1, 0, 1,
        1, 0, 1, 0, 1,
        0, 1, 0, 1, 0,
        1, 0, 1, 0, 1,
        0, 1, 0, 1,
    ])
    return texts, labels
