# Predicting Yelp Sentiment from Review Text

**Shajedul Hasan Arman, John Casavant, Ethan Goedelman**
Department of Computer Science, University of Central Florida

Code for a comparison of four neural text classifiers on Yelp reviews: a multi-layer perceptron on TF-IDF features, a 1D CNN, a bidirectional LSTM and fine-tuned DistilBERT, next to a logistic regression baseline.

Every model is trained twice, on five star classes and on three sentiment classes (1-2 stars Negative, 3 Neutral, 4-5 Positive). The study asks:

1. How do the models compare on reviews with Yelp's natural rating mix?
2. Is a separate three-class model needed, or can the predictions of the five-class model be merged?
3. How much of the difference between validation and test scores comes from the class mix?

The project began as a group project in CAP5610 (Machine Learning), Fall 2026. The manuscript is in preparation and has not been peer reviewed. Result figures will be added here after Yelp has reviewed them, as its dataset terms require.

## Repository

| Path | Contents |
|---|---|
| `notebooks/yelp_sentiment.ipynb` | The full study: data checks, all runs, test results, merging and class-mix analysis |
| `yelp_sentiment/data.py` | Loading, the shared train/validation split, tokenizing |
| `yelp_sentiment/models.py`, `transformer.py` | The four networks |
| `yelp_sentiment/training.py` | Training loop, early stopping, grid search |
| `yelp_sentiment/run.py` | Command line: tune, train and test one model |
| `yelp_sentiment/metrics.py` | Metrics and the paired bootstrap |
| `yelp_sentiment/confusion_analysis.py` | Intervals, merging and reweighting from confusion matrices alone |
| `yelp_sentiment/reconstruct.py` | Recovers a confusion matrix from printed metrics |
| `data_prep/build_datasets.py` | Builds the training and test files from the raw Yelp reviews |
| `tests/` | Tests on synthetic reviews; no Yelp data or download needed |

## Setup

Python 3.10 or newer. A GPU is needed in practice for the CNN, LSTM and DistilBERT; the original runs used a 16 GB Tesla T4 on Google Colab.

```
git clone https://github.com/sh-arman/yelp-sentiment-comparison
cd yelp-sentiment-comparison
pip install -r requirements.txt
python -m pytest
```

## Data

No Yelp data is included. Yelp's terms allow academic use and forbid redistribution, so please get the files yourself and read the terms first.

1. Download `yelp_academic_dataset_review.json` from [Yelp](https://business.yelp.com/data/resources/open-dataset/) or the [April 2024 copy on Kaggle](https://www.kaggle.com/datasets/adamamer2001/yelp-complete-open-dataset-2024). The study used the April 2024 release.
2. Build the two files:

```
python data_prep/build_datasets.py yelp_academic_dataset_review.json --out-dir data
```

The training file holds the first 40,000 non-empty reviews of each star rating (200,000 in all). The test file holds the last 20,000 reviews, which keep the natural rating mix. The script stops if the files overlap and reports how many test reviews share a user or business with the training file.

## Running the study

**Notebook.** Open `notebooks/yelp_sentiment.ipynb` and run it from top to bottom. On Colab, choose a T4 runtime and put the two data files in `MyDrive/yelp_sentiment`. Finished runs are saved and skipped, so it can be restarted after a disconnect.

**Command line.** One model at a time:

```
python -m yelp_sentiment.run --model mlp --task 3class --data-dir data --out-dir runs
```

`--model` is `logreg`, `mlp`, `cnn`, `lstm` or `distilbert`; `--task` is `5class` or `3class`. Add `--limit 3000` for a dry run. `--seed` changes the training seed and leaves the data split alone, which is the way to measure seed variation. Each run writes a JSON file with settings, search table, history and metrics, and an `.npz` file with the predicted probabilities.

## Reproducibility

- All models share one 80/20 split, stratified by star, with seed 63.
- The code here is a cleaned-up version of the six course notebooks. On synthetic data it gives the same losses and scores as those notebooks to five decimals for the settings that did not change.
- One setting did change. The original three-class LSTM notebook stratified its split by sentiment class, so its validation reviews differed from the other models'. Here every model uses the same split. The three-class search subsets of the LSTM and DistilBERT are likewise stratified by star.
- GPU kernels are not fully deterministic, so expect small differences between machines.

## Citation

See `CITATION.cff`, or use the "Cite this repository" button.

## License

No license has been chosen yet, so the usual copyright rules apply until the authors add one. The Yelp data is covered by Yelp's own terms.
