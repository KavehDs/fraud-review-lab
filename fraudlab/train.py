"""Rebuild forward validation scores and the final candidates. Run from the repository root."""

from fraudlab.features import FOLDS, reference
from fraudlab.rolling_additive import fit_additive
from fraudlab.rolling_select import validate
from fraudlab.rolling_trees import fit_trees
from fraudlab.transfer import freeze, tune


def train():
    reference(2)
    for end in (*FOLDS, 6):
        reference(end)
        fit_additive(end)
        fit_trees(end)
    validate()
    tune()
    freeze()


if __name__ == "__main__":
    train()
