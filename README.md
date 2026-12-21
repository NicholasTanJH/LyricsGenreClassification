# Lyric Genre Classification: Word Context and Chorus-Noise Filtering

STAT 4910 Natural Language Processing, Fall 2026

**Authors:** Sheikh Mohammad Wasif Zaman, Nicholas Tan Jian Hau

## Overview

This project predicts a song's primary genre from its lyrics (10 classes: Rock, Pop, Hip-Hop, Country, Folk, R&B, Electronic, Jazz, Blues, Classical). We use TF-IDF features with multinomial logistic regression and test two questions:

1. **Main question:** Does adding bigram features to TF-IDF improve macro-F1 over a unigram baseline?
2. **Extension:** Does removing vocal fillers ("yeah", "oh", "la", "na", "woo", ...) help or hurt?

## Results (test set, 54,912 songs)

| Model | Selected C | Accuracy | Macro-F1 |
|---|---|---|---|
| Unigram | 10 | 0.5752 | 0.5027 |
| Unigram + Bigram | 10 | 0.5779 | 0.5095 |
| Unigram, fillers removed | 10 | 0.5730 | 0.5004 |

Bigrams gave a small improvement (+0.007 macro-F1). Removing fillers made no meaningful difference. We used one data split and one random seed, and we did not run a significance test. See the report for per-genre results, confusion matrices, the 50-song error analysis, and limitations.

## Repository contents

| File | Description |
|---|---|
| `genreClassification.ipynb` | Full pipeline: cleaning, splitting, TF-IDF, tuning, test evaluation, filler filtering, error analysis |
| `STAT4910_Genre_Classification.pdf` | Project report |

## Dataset (not included)

The dataset is not in this repository because of its size (about 817 MB) and its license. Download it from Kaggle:

**[550K Spotify Songs: Audio, Lyrics & Genres](https://www.kaggle.com/datasets/serkantysz/550k-spotify-songs-audio-lyrics-and-genres)** (license: CC BY-NC-SA 4.0)

Download the `songs.csv` file in the project folder, next to the notebook, or in the root of your Google Drive when using Colab. The notebook uses the `lyrics`, `genre`, and `name` columns.

## Setup

Requires Python 3 and these packages:

```bash
pip install pandas numpy scikit-learn matplotlib jupyter
```

The notebook was developed in Google Colab. To run it locally, set the data path in the first cell to your local file (for example `file_path = "songs.csv"`) and remove the Google Drive mounting code. In Colab, mount Google Drive and put `songs.csv` in `MyDrive`.

The dataset has about 550,000 songs with full lyrics, so loading it takes several GB of RAM.

## How to run

1. Clone the repository and install the packages (see Setup).
2. Download and save the `songs.csv` dataset (next to the notebook when running locally, or in the root of your Google Drive when using Colab)
3. In the notebook's first cell, set the data path to `songs.csv` when running locally, or mount Google Drive when using Colab.
4. Run all cells from top to bottom in order. The notebook prints all of the results.

## Method summary

- **Cleaning:** Unicode normalization, removal of non-Latin scripts, lowercase, contraction expansion, removal of bracketed annotations, and removal of songs with fewer than 20 words (1,508 removed, 549,114 kept).
- **Split:** 80/10/10 train/development/test, stratified by genre, random seed 4910.
- **Features:** TF-IDF with a 10,000-feature cap, `min_df=5`, `max_df=0.90`, sublinear TF, L2 normalization. The vectorizer is fitted on the training set only.
- **Model:** Logistic regression with C chosen from {0.1, 1, 10} by development macro-F1. The test set is scored once, after all settings are fixed.
- **Filler filter:** A fixed regex list of vocal fillers, removed before TF-IDF.
