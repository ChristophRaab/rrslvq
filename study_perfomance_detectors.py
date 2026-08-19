"""Study the performance of the concept-drift aware classifiers.

This script compares the ``cdnb`` (concept-drift Naive Bayes) and ``cdht``
(concept-drift Hoeffding Tree) wrappers.

Running it used to raise a ``ModuleNotFoundError`` because ``cd_naive_bayes.py``
lives in the ``study`` sub-folder while this script and ``cd_hoeffding_tree.py``
live in the repository root. Instead of moving files around, the required
folders are simply added to ``sys.path`` below, so the script can be run from
any working directory.
"""
import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
for _path in (_here, os.path.join(_here, "study")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import numpy as np
from sklearn.datasets import make_classification

from cd_naive_bayes import cdnb
from cd_hoeffding_tree import cdht


def _evaluate(clf, X, y, batch_size=10):
    """Fit ``clf`` on ``X``/``y`` in a prequential fashion and return its accuracy."""
    clf.partial_fit(X[:batch_size], y[:batch_size], classes=np.unique(y))
    correct = 0
    total = 0
    for i in range(batch_size, len(X), batch_size):
        Xb = X[i:i + batch_size]
        yb = y[i:i + batch_size]
        pred = clf.predict(Xb)
        correct += int(np.sum(pred == yb))
        total += yb.size
        clf.partial_fit(Xb, yb)
    return correct / max(total, 1)


if __name__ == "__main__":
    X, y = make_classification(n_samples=500, n_features=4,
                               n_informative=3, n_redundant=0,
                               n_classes=2, random_state=112)

    for name, clf in [("cdnb (Naive Bayes)", cdnb()),
                      ("cdht (Hoeffding Tree)", cdht())]:
        acc = _evaluate(clf, X, y)
        print("{name}: accuracy = {acc:.4f}".format(name=name, acc=acc))
