# nba-beg-ml

A beginner machine-learning project that predicts an NBA player's season
**win shares (WS)** from their per-game and advanced statistics. Principal
component analysis (PCA) and linear regression are implemented from scratch
with NumPy rather than taken from a library.

## Approach

1. **Data:** season statistics for players who received MVP votes. The
   features (age, games, minutes, shooting splits, rebounds, assists, PER,
   offensive/defensive win shares, box plus-minus, team win %, and so on)
   are min-max scaled to [0, 1] and split 70/30 into training and test sets.
2. **Dimensionality reduction:** a hand-written `PCA` class projects the 35
   features onto the top 14 principal components. An explained-variance
   plot shows how much information each added component keeps.
3. **Regression:** a hand-written `LinearRegrssion` class fits the reduced
   features with batch gradient descent and ridge (L2) regularization.
4. **Evaluation:** mean squared error and a mean percentage accuracy on the
   test set, plus a predicted-against-actual scatter plot.

## Getting started

```bash
python -m venv .venv && source .venv/bin/activate
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
jupyter notebook main.ipynb
```

NumPy 2.0 or newer is needed (the notebook uses `np.concat`).

### Data

The datasets are not committed. Download them from Kaggle (links are in
`datasets/kaggle_url.txt`) and place them as follows:

| Path | Source | Used when |
|---|---|---|
| `datasets/mvp_voting_advanced/NBA_Dataset.csv` | [NBA Player Season Statistics with MVP Win Share](https://www.kaggle.com/datasets/robertsunderhaft/nba-player-season-statistics-with-mvp-win-share) | `OPTION = 2` (default) |
| `datasets/mvp_voting/*.csv` | [NBA MVP Voting Dataset 2000-2021](https://www.kaggle.com/datasets/parthdande/nba-mvp-voting-dataset-2000-2021) | `OPTION = 1` |

### Settings

Set these in the first cell:

- `OPTION`: which dataset to load (see above).
- `DEV`: `True` runs the exploration cells at the end (single-player lookup,
  scatter matrix, pair plots).

The training cell asks for confirmation (`y`) before running gradient
descent, which can take a while.

## Repository layout

```
.
├── main.ipynb              # Full pipeline: load, PCA, regression, results
└── datasets/
    └── kaggle_url.txt      # Where to download the data
```

## Author

Christian Pedrigal
