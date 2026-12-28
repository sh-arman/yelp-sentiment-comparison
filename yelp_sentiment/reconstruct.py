"""Recover test confusion matrices from metrics that the notebooks printed.

Some notebooks saved only rounded percentages and summary metrics for a run. Every one of
those numbers is a linear constraint on the integer confusion matrix, so an integer program
finds a matrix that agrees with all of them and bounds any cell sum that is not pinned down.
"""
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


class Reconstruction:
    """`eps` is the rounding error of a printed metric: half a unit in the fourth decimal.

    Just under half a unit reproduces the printed value exactly; just over also admits true
    values that fall on a rounding boundary.
    """

    def __init__(self, support, eps=5.1e-5):
        self.eps = eps
        self.support = np.asarray(support)
        self.k = len(self.support)
        self.n = int(self.support.sum())
        self.rows, self.lo, self.hi = [], [], []
        for i, s in enumerate(self.support):
            self._add(self._mask(lambda r, c, i=i: r == i), s, s)

    def _mask(self, fn):
        return np.array([[float(fn(r, c)) for c in range(self.k)] for r in range(self.k)])

    def _add(self, coef, lo, hi):
        self.rows.append(np.ravel(coef))
        self.lo.append(lo)
        self.hi.append(hi)

    def cells(self, cells, value):
        coef = np.zeros((self.k, self.k))
        for cell in cells:
            coef[cell] = 1
        self._add(coef, value, value)

    def accuracy(self, value):
        self._add(np.eye(self.k), self.n * (value - self.eps), self.n * (value + self.eps))

    def recall(self, values):
        for i, v in enumerate(values):
            self._add(self._mask(lambda r, c: r == c == i), self.support[i] * (v - self.eps), self.support[i] * (v + self.eps))

    def precision(self, values):
        for i, v in enumerate(values):
            tp, col = self._mask(lambda r, c: r == c == i), self._mask(lambda r, c: c == i)
            self._add(tp - (v - self.eps) * col, 0, np.inf)
            self._add(tp - (v + self.eps) * col, -np.inf, 0)

    def f1(self, values):
        for i, v in enumerate(values):
            tp, col = self._mask(lambda r, c: r == c == i), self._mask(lambda r, c: c == i)
            self._add(2 * tp - (v - self.eps) * col, (v - self.eps) * self.support[i], np.inf)
            self._add(2 * tp - (v + self.eps) * col, -np.inf, (v + self.eps) * self.support[i])

    def macro_recall(self, value):
        self._add(np.diag(1 / self.support) / self.k, value - self.eps, value + self.eps)

    def mae(self, value):
        distance = np.abs(np.subtract.outer(np.arange(self.k), np.arange(self.k)))
        self._add(distance, self.n * (value - self.eps), self.n * (value + self.eps))

    def quadratic_kappa(self, value):
        """1 - kappa = observed / expected; expected is linear in the column sums."""
        d = np.subtract.outer(np.arange(self.k), np.arange(self.k)) ** 2.0
        expected = np.tile(self.support @ d / self.n, (self.k, 1))
        self._add(d - (1 - value - self.eps) * expected, 0, np.inf)
        self._add(d - (1 - value + self.eps) * expected, -np.inf, 0)

    def row_percent(self, table):
        for r, row in enumerate(table):
            for c, pct in enumerate(row):
                coef = np.zeros((self.k, self.k))
                coef[r, c] = 1
                self._add(coef, self.support[r] * (pct - 0.501) / 100, self.support[r] * (pct + 0.501) / 100)

    def _solve(self, objective):
        res = milp(np.ravel(objective), integrality=np.ones(self.k**2), bounds=Bounds(0, self.n),
                   constraints=LinearConstraint(np.array(self.rows), self.lo, self.hi),
                   options={"time_limit": 60})
        if res.x is None:
            raise ValueError(f"No matrix satisfies the constraints: {res.message}")
        return np.rint(res.x).astype(int).reshape(self.k, self.k)

    def bounds(self, coef):
        coef = np.asarray(coef, float)
        return int((self._solve(coef) * coef).sum()), int((self._solve(-coef) * coef).sum())

    def matrix(self):
        """Any one matrix that satisfies every constraint."""
        return self._solve(np.zeros((self.k, self.k)))
