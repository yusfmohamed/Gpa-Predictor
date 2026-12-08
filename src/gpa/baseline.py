"""Baseline 'model' in its own module.

Why a separate file? joblib/pickle saves a class by its import path. If Baseline
lived in train.py and we ran `python -m gpa.train`, the path would be saved as
`__main__.Baseline` - and predict.py could not find it when loading the model.
"""


class Baseline:
    """Not really a model: always answers with one feature (e.g. your cumulative GPA).
    If ML cannot beat this, ML is not worth it."""

    def __init__(self, column: str):
        self.column = column

    def fit(self, X, y):
        return self                       # nothing to learn

    def predict(self, X):
        return X[self.column].to_numpy()