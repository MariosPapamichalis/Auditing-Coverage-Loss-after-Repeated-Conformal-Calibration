"""Prespecified score menus and exact set-size evaluations for frozen classifiers."""

import numpy as np

REGULARIZATION = np.array([.045, .0475, .05, .0525, .055], dtype=np.float32)


class ScorePool:
    """All scores use increasing nonconformity and include labels at the cutoff.

    Rows use the stored input order and class-index tie breaking. Each row gets
    one fixed independent pseudo-uniform used by APS, RAPS and SAPS across all
    protocols. Score values are defined on float32, thresholds may be float64.
    """

    names = ('raps_045', 'raps_0475', 'raps_05', 'raps_0525', 'raps_055',
             'lac', 'lac_t2', 'aps', 'saps')
    menus = {'near': (0, 1, 2, 3, 4), 'diverse': (5, 6, 7, 2, 8)}

    def __init__(self, raw, labels, input_kind='logits', seed=777, row_keys=None):
        self.n, self.k = raw.shape
        self.labels = np.asarray(labels, dtype=np.int64).reshape(-1)
        if len(self.labels) != self.n or np.any((self.labels < 0) | (self.labels >= self.k)):
            raise ValueError("One class index in [0,K) is required per row")
        self.p = np.empty((self.n, self.k), dtype=np.float32)
        self.aps = np.empty_like(self.p)
        self.inv_temper = np.empty(self.n, dtype=np.float32)
        if row_keys is None:
            row_keys = np.random.default_rng(seed).uniform(size=self.n)
        self.u = np.asarray(row_keys, dtype=np.float32)
        if self.u.shape != (self.n,) or np.any((self.u < 0) | (self.u > 1)):
            raise ValueError("Expected one uniform key per input case")
        self.u = np.minimum(self.u, np.nextafter(np.float32(1), np.float32(0)))
        self.true_rank = np.empty(self.n, dtype=np.int32)
        self.rank_axis = np.arange(self.k, dtype=np.int32)
        self.reg_axis = np.maximum(self.rank_axis - 4, 0).astype(np.float32)
        if input_kind not in ('logits', 'probabilities', 'probs', 'prob'):
            raise ValueError('input_kind must be logits or probabilities')
        for start in range(0, self.n, 512):
            sl = slice(start, min(start + 512, self.n))
            a = np.asarray(raw[sl], dtype=np.float64)
            if not np.all(np.isfinite(a)):
                raise ValueError('Nonfinite model output')
            if input_kind == 'logits':
                a = np.exp(a - np.max(a, axis=1, keepdims=True))
            elif np.any(a < 0) or not np.allclose(a.sum(1), 1., atol=.003):
                raise ValueError('Model probabilities must be nonnegative with unit row sums')
            p = a / a.sum(axis=1, keepdims=True)
            order = np.argsort(-p, kind='stable', axis=1)
            p = np.take_along_axis(p, order, axis=1)
            self.true_rank[sl] = np.argmax(order == self.labels[sl, None], axis=1)
            self.p[sl] = p
            self.aps[sl] = np.cumsum(p, axis=1) - self.u[sl,None] * p
            self.inv_temper[sl] = 1. / np.sqrt(self.p[sl]).sum(axis=1, dtype=np.float64)
        rows = np.arange(self.n)
        self.true_scores = np.column_stack([
            self._at(rows, self.true_rank, j) for j in range(len(self.names))])

    def _at(self, rows, ranks, j):
        if 0 <= j < 5:
            return self.aps[rows, ranks] + REGULARIZATION[j] * self.reg_axis[ranks]
        if j == 5:
            return np.float32(1) - self.p[rows, ranks]
        if j == 6:
            return np.float32(1) - np.sqrt(self.p[rows, ranks]) * self.inv_temper[rows]
        if j == 7:
            return self.aps[rows, ranks]
        if j == 8:
            # First rank has mass p_max, later ranks each have mass 0.2.
            top = self.p[rows, 0]
            return np.where(
                ranks == 0, top * (np.float32(1) - self.u[rows]),
                top + np.float32(.2) * (ranks.astype(np.float32) - self.u[rows]))
        raise IndexError(j)

    def by_rank(self, rows, score_id, max_rank=None):
        rows = np.asarray(rows, dtype=np.int64)
        ranks = self.rank_axis[:max_rank]
        return self._at(rows[:,None], ranks[None,:], int(score_id))

    def hits(self, rows, score_id, threshold):
        return self.true_scores[rows, score_id].astype(np.float64) <= threshold

    def counts(self, rows, score_id, threshold):
        """Binary search the rank axis of each row independently, exactly."""
        rows = np.asarray(rows, dtype=np.int64)
        lo = np.zeros(len(rows), dtype=np.int32)
        hi = np.full(len(rows), self.k, dtype=np.int32)
        while np.any(lo < hi):
            mid = (lo + hi) // 2
            value = self._at(rows, np.minimum(mid, self.k-1), int(score_id))
            advance = (mid < self.k) & (value.astype(np.float64) <= threshold)
            lo = np.where(advance, mid + 1, lo)
            hi = np.where(advance, hi, mid)
        return lo

    def widths(self, rows):
        return WidthBank(self, rows)

    def mean_over_rules(self, rows, score_ids, thresholds, weights=None):
        rows = np.asarray(rows, dtype=np.int64)
        score_ids = np.asarray(score_ids).reshape(-1)
        thresholds = np.asarray(thresholds, dtype=np.float64).reshape(-1)
        if not len(score_ids) or len(score_ids) != len(thresholds):
            raise ValueError('Require nonempty, equally sized rule vectors')
        w = np.ones(len(score_ids)) if weights is None else np.asarray(weights, dtype=float)
        if np.any(w < 0) or not w.sum() > 0 or w.shape != score_ids.shape:
            raise ValueError('Require nonnegative nonzero weights, one per rule')
        w = w / w.sum()
        width = np.zeros(len(rows))
        hit = np.zeros(len(rows))
        for j in np.unique(score_ids):
            chosen = score_ids == j
            ts, idx = np.unique(thresholds[chosen], return_inverse=True)
            agg = np.bincount(idx, weights=w[chosen])
            for t, mass in zip(ts, agg):
                if mass:
                    width += mass * self.counts(rows, int(j), t)
                    hit += mass * self.hits(rows, int(j), t)
        return width, hit


class WidthBank:
    """Exact pooled distribution of label scores on a label-free feature sample.

    For memory efficiency the frequent low thresholds have a sorted lookup
    table. Any threshold above the table is evaluated by exact binary searches
    across the ranked labels. The cutoff used for this implementation detail
    depends only on the feature sample, never on its labels.
    """
    def __init__(self, pool, rows):
        self.pool = pool
        self.rows = np.asarray(rows, dtype=np.int64)
        self.n_rows = len(self.rows)
        if not self.n_rows:
            raise ValueError('Empty width-estimation sample')
        self._tables = {}
        self._tail_counts = {}

    def _table(self, j):
        if j not in self._tables:
            sample_rows = self.rows[np.linspace(0, self.n_rows - 1, min(128,self.n_rows), dtype=int)]
            subscores = self.pool.by_rank(sample_rows, j).ravel()
            kept_width = min(110., .45 * self.pool.k)
            pos = min(len(subscores)-1, int(len(sample_rows) * kept_width))
            cap = np.partition(subscores, pos)[pos]
            # Exclude the atom at 1 when finite precision conflates very small probabilities.
            if j in (5,6,7) and cap >= 1:
                cap = np.nextafter(np.float32(1), np.float32(0))
            parts = []
            for start in range(0,self.n_rows,512):
                values = self.pool.by_rank(self.rows[start:start+512], j)
                parts.append(values[values <= cap])
            flat = np.concatenate(parts)
            flat.sort()
            self._tables[j] = cap, flat
        return self._tables[j]

    def mean(self, score_id, thresholds):
        j = int(score_id)
        q = np.asarray(thresholds, dtype=np.float64)
        cap, flat = self._table(j)
        qs = q.ravel()
        # Values are float32. Search at the greatest float32 <= threshold.
        keys = qs.astype(np.float32)
        too_large = keys.astype(np.float64) > qs
        keys[too_large] = np.nextafter(keys[too_large], np.float32(-np.inf))
        counts = np.searchsorted(flat, keys, side='right')
        tail = keys > cap
        if np.any(tail):
            unique, inv = np.unique(keys[tail], return_inverse=True)
            self._tail_counts[j, np.inf] = self.n_rows * self.pool.k
            missing = np.asarray([v for v in unique if (j, float(v)) not in self._tail_counts], dtype=np.float32)
            if len(missing) > 12:
                totals = np.zeros(len(missing),dtype=np.int64)
                for start in range(0,self.n_rows,512):
                    block = self.pool.by_rank(self.rows[start:start+512], j).ravel()
                    block.sort()
                    totals += np.searchsorted(block,missing,side='right')
                self._tail_counts.update({(j,float(v)): int(total) for v,total in zip(missing,totals)})
            else:
                for val in missing:
                    self._tail_counts[j,float(val)] = int(self.pool.counts(self.rows,j,float(val)).sum())
            totals = np.asarray([self._tail_counts[j,float(v)] for v in unique])
            counts[tail] = totals[inv]
        out = (counts / self.n_rows).reshape(q.shape)
        return out.item() if out.ndim == 0 else out

    def order(self, score_id, index):
        """Exact zero-based flattened order statistic; vector or scalar index."""
        j = int(score_id)
        _, flat = self._table(j)
        k = np.asarray(index, dtype=np.int64)
        if np.any(k < 0) or np.any(k >= self.n_rows * self.pool.k):
            raise IndexError('Out-of-bounds flattened order statistic')
        ks = k.ravel()
        result = np.empty(len(ks), dtype=np.float32)
        fast = ks < len(flat)
        result[fast] = flat[ks[fast]]
        for idx in np.unique(ks[~fast]):
            # Positive float32 scores have monotonically ordered bit patterns.
            lo = 0
            hi = int(np.float32(np.inf).view(np.uint32))
            while lo < hi:
                mid = (lo + hi) // 2
                t = np.uint32(mid).view(np.float32)
                count = round(self.mean(j, float(t)) * self.n_rows)
                if count <= idx:
                    lo = mid + 1
                else:
                    hi = mid
            result[ks == idx] = np.uint32(lo).view(np.float32)
        out = result.reshape(k.shape)
        return out.item() if out.ndim == 0 else out
