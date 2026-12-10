from sklearn.base import clone
from sklearn.metrics import mean_absolute_error


def evaluate(estimator, X, y, folds):
    """Return validation MAE in ILS for each supplied train/validation split."""
    scores = []
    for train_rows, validation_rows in folds:
        model = clone(estimator)
        model.fit(X.iloc[train_rows], y.iloc[train_rows])
        predictions = model.predict(X.iloc[validation_rows])
        scores.append(mean_absolute_error(y.iloc[validation_rows], predictions))
    return scores
