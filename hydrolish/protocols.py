"""Outer splits. Every split is a pair of recording index arrays."""
import numpy as np


def condition_holdout(a):
    return [(c, np.flatnonzero(a.condition != c), np.flatnonzero(a.condition == c)) for c in np.unique(a.condition)]


def flow_holdout(a):
    return [(f, np.flatnonzero(a.flow != f), np.flatnonzero(a.flow == f)) for f in np.unique(a.flow)]


def layout_holdout(a):
    return [(f"to_{t}", np.flatnonzero(a.layout != t), np.flatnonzero(a.layout == t)) for t in np.unique(a.layout)]


def inner_groups(a, protocol):
    """The inner split repeats the outer grouping; layout transfer uses conditions
    of the source layout because one layout cannot be split by layout."""
    return {"condition": a.condition, "flow": a.flow, "layout": a.condition}[protocol]


OUTER = {"condition": condition_holdout, "flow": flow_holdout, "layout": layout_holdout}
