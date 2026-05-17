# Sentiment Analysis on Social Media Data

Machine Learning Course Project — Comparing Multinomial Naive Bayes, Logistic Regression, and Support Vector Machine for tweet sentiment classification using the Sentiment140 dataset.

## Setup

**Linux / macOS:**
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

**Windows (PowerShell):**
```powershell
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Windows (Command Prompt):**
```cmd
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Running

**Linux / macOS:**
```bash
source venv/bin/activate
python -m src.main
```

**Windows:**
```cmd
venv\Scripts\activate
python -m src.main
```

## Project Structure

```
├── src/
│   ├── config.py       # Experiment configuration dataclass
│   ├── data_loader.py  # Sentiment140 download and loading
│   ├── preprocess.py   # Text cleaning, stop words, stemming
│   ├── features.py     # TF-IDF vectorization
│   ├── models.py       # NB, LR, SVM training and evaluation
│   ├── visualize.py    # Confusion matrices, accuracy plots
│   └── main.py         # Pipeline orchestrator
├── tests/              # pytest unit tests
├── data/               # Downloaded dataset + results
├── plots/              # Generated visualizations
└── requirements.txt
```

## Results

The pipeline outputs:
- Confusion matrices for all three models
- Accuracy comparison bar chart
- Metrics heatmap (Precision, Recall, F1)
- Classification reports in logs
