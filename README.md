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

| File | Contents |
|---|---|
| `yelp_sentiment.ipynb` | The complete study in one notebook: data checks, the models, training, test results, merging and class-mix analysis |
| `requirements.txt` | Python packages |
| `CITATION.cff` | How to cite this work |
| `data/` | The review files (not included, see below) |
| `runs/`, `runs_quick/` | Made by the notebook when it runs (not included) |

## Data

No Yelp data is included. Yelp's terms allow academic use and forbid redistribution, so please get the files yourself and read the terms first.

1. Download `yelp_academic_dataset_review.json` from the official [Yelp Open Dataset](https://business.yelp.com/data/resources/open-dataset/) page. The study used the April 2024 release.
2. Put it in a folder named `data` next to the notebook. Cell 3 then builds the two files that the study uses:
   - `yelp_training_reviews_balanced-with-text.json`: the first 40,000 non-empty reviews of each star rating (200,000 in all)
   - `yelp_test_reviews.json`: the last 20,000 reviews, which keep the natural rating mix

If you already have these two files, put them in `data/` and the raw file is not needed.

## Running the notebook

Python 3.10 or newer.

```
git clone https://github.com/sh-arman/Yelp-sentiment-comparison
cd Yelp-sentiment-comparison
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows, use `.venv\Scripts\activate` in the fourth line.

**VS Code:** open this folder, open `yelp_sentiment.ipynb`, choose the `.venv` kernel and press **Run All**. The first run downloads DistilBERT from Hugging Face (about 270 MB).

**Google Colab:** upload this folder, with `data/`, to Google Drive as `MyDrive/yelp-sentiment-comparison`, open the notebook from there, choose a T4 GPU runtime and run all cells. The single-notebook version has not been tested on Colab yet.

| Setting in Cell 2 | What it does |
|---|---|
| `quickTest = True` (default) | Reads 1,000 reviews per file and tries two settings per network, to check that everything works. Takes a few minutes. The scores are not results. |
| `quickTest = False` | The full study: all ten runs. Use a GPU; the original runs took roughly 2.5 hours on a 16 GB Tesla T4. |
| `modelNames` | The models to run. Keep `logreg`, which the others are compared with. |
| `trainSeed` | Changes the training seed and leaves the data split alone, which is the way to measure seed variation. |

Finished runs are saved and skipped, so the notebook can be stopped and started again.

Do not publish a copy of the notebook with its results before Yelp has reviewed them.

## Reproducibility

- All models share one 80/20 split, stratified by star, with seed 63.
- The code is a cleaned-up version of the six course notebooks. On synthetic data, an earlier version of it gave the same losses and scores as those notebooks to five decimals for the settings that did not change. The single notebook gives exactly the same predictions as that version for all ten runs, tested on 500 real reviews per file (with a small stand-in for DistilBERT).
- One setting did change. The original three-class LSTM notebook stratified its split by sentiment class, so its validation reviews differed from the other models'. Here every model uses the same split. The three-class search subsets of the LSTM and DistilBERT are likewise stratified by star.
- The full study has not been repeated on the real reviews since the code was reorganized.
- GPU calculations are not fully deterministic, so expect small differences between machines.

## Citation

See `CITATION.cff`, or use the "Cite this repository" button.

## License

No license has been chosen yet, so the usual copyright rules apply until the authors add one. The Yelp data is covered by Yelp's own terms.
