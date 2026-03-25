# Assignment 2

This repository contains two scripts:
- `B22CS027_prob1.py` (Word2Vec experiments on IITJ text corpus)
- `B22CS027_prob2.py` (Character-level name generation with RNN/BLSTM/Attention)

## Files
- `B22CS027_prob1.py`
- `B22CS027_prob2.py`
- `corpus.txt`
- `TrainingNames.txt`

## Prerequisites
- Python 3.9+ recommended
- Internet connection for first-time run of Problem 1 (if scraping is used)

Install dependencies:

```bash
pip install requests beautifulsoup4 pdfplumber nltk numpy gensim scikit-learn matplotlib wordcloud torch
```

## Problem 1: Run

### Option A: Use existing `corpus.txt` (faster, no scraping)

```bash
python B22CS027_prob1.py --use_corpus
```

### Option B: Scrape and rebuild corpus

```bash
python B22CS027_prob1.py
```

This will:
- Scrape configured IITJ web/PDF links
- Save processed text to `corpus.txt`
- Train CBOW and Skip-Gram models
- Run hyperparameter experiments
- Print nearest-neighbor and analogy results
- Show word cloud and TSNE plots

## Problem 2: Run

```bash
python B22CS027_prob2.py
```

This will:
- Load names from `TrainingNames.txt`
- Train 3 models: RNN, BLSTM, and Attention RNN
- Generate sample names
- Print novelty/diversity metrics
