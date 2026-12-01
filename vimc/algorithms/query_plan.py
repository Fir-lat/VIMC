import numpy as np


class FixedBatchQueries:
    """Deduplicate identical queries while preserving full and tail batch shapes."""

    def __init__(self, queries, batch_size, enabled=False):
        self.queries = np.ascontiguousarray(queries)
        self.batch = batch_size
        self.cut = len(queries) // batch_size * batch_size
        self.enabled = False
        self.unique = self.inverse = None
        if enabled and self.cut:
            rows = self.queries[: self.cut]
            keys = rows.view(
                np.dtype((np.void, rows.dtype.itemsize * rows.shape[1]))
            ).reshape(-1)
            _, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
            if len(first) < 0.9 * self.cut:
                order = np.argsort(first)
                remap = np.empty(len(first), np.int64)
                remap[order] = np.arange(len(first))
                self.unique = rows[first[order]].copy()
                self.inverse = remap[inverse]
                self.enabled = True

    def predict(self, predictor):
        if not self.enabled:
            return np.concatenate(
                [
                    predictor.predict(self.queries[i : i + self.batch])
                    for i in range(0, len(self.queries), self.batch)
                ]
            )
        values = []
        for i in range(0, len(self.unique), self.batch):
            query = self.unique[i : i + self.batch]
            n = len(query)
            if n < self.batch:
                query = np.concatenate(
                    (query, np.repeat(query[-1:], self.batch - n, axis=0))
                )
            values.append(predictor.predict(query)[:n])
        full = np.concatenate(values)[self.inverse]
        if self.cut < len(self.queries):
            full = np.concatenate((full, predictor.predict(self.queries[self.cut :])))
        return full

    def metrics(self):
        return dict(
            fqi_queries=len(self.queries),
            fqi_query_batch=self.batch,
            fqi_query_dedup_active=self.enabled,
            fqi_model_query_rows=(
                (
                    (len(self.unique) + self.batch - 1) // self.batch * self.batch
                    + len(self.queries)
                    - self.cut
                )
                if self.enabled
                else len(self.queries)
            ),
            fqi_unique_queries=(
                len(self.unique) + len(self.queries) - self.cut
                if self.enabled
                else len(self.queries)
            ),
        )


def lane_predictions(predict, queries: np.ndarray, *, constant=False) -> np.ndarray:
    """Batch independent action tables and resolve near ties at the original query size.

    The estimator uses float32 kernels whose rounding depends on query shape.
    Recheck a lane if both leading values could move by the fit-probe tolerance.
    """
    lanes, actions, width = queries.shape
    values = predict(queries.reshape(-1, width)).reshape(lanes, actions)
    if lanes > 1 and not constant:
        leaders = np.partition(values, -2, axis=1)[:, -2:]
        margin = leaders[:, 1] - leaders[:, 0]
        tolerance = 2 * (1e-5 + 1e-5 * np.abs(leaders).max(axis=1))
        for lane in np.flatnonzero(margin <= tolerance):
            values[lane] = predict(queries[lane])
    return values
