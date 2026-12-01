"""Exact numeric lookup for the pinned unified TabPFN runtime.

Adapted from the frozen Minecraft numeric_preprocessing adapter. The unified
package is staged separately and must not import an experiment directory.
"""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from inspect import signature
import threading
from weakref import WeakKeyDictionary

import numpy as np


_active = ContextVar("group_per_numeric_preprocessing", default=None)
_install_lock = threading.Lock()
_original_clean = _original_ordinal = None


def _numeric(x):
    return (
        isinstance(x, np.ndarray)
        and x.ndim == 2
        and x.dtype.kind in "fiub"
        and x.dtype.itemsize <= 8
        and np.isfinite(x).all()
    )


class OrdinalPlan:
    def __init__(self, encoder):
        from sklearn.preprocessing import OrdinalEncoder

        if (
            type(encoder) is not OrdinalEncoder
            or not hasattr(encoder, "categories_")
            or encoder.handle_unknown != "use_encoded_value"
            or getattr(encoder, "_infrequent_enabled", False)
            or hasattr(encoder, "feature_names_in_")
            or getattr(encoder, "_sklearn_output_config", {}).get(
                "transform", "default"
            )
            != "default"
        ):
            raise ValueError("Unsupported ordinal encoder")
        categories = encoder.categories_
        if any(
            c.ndim != 1
            or not len(c)
            or c.dtype.kind not in "fiub"
            or not np.isfinite(c).all()
            or np.any(c[1:] <= c[:-1])
            for c in categories
        ):
            raise ValueError("Unsupported category values")
        self.categories = tuple(c.copy() for c in categories)
        self.dtype, self.unknown = encoder.dtype, encoder.unknown_value
        self.verified = False

    def transform(self, x):
        if not _numeric(x) or x.shape[1] != len(self.categories):
            return None
        out = np.empty(x.shape, dtype=self.dtype)
        for column, categories in enumerate(self.categories):
            indices = np.searchsorted(categories, x[:, column])
            known = (indices < len(categories)) & (
                categories[np.minimum(indices, len(categories) - 1)] == x[:, column]
            )
            out[:, column] = np.where(known, indices, self.unknown)
        return out


def _clean_dispatch(X, *, cat_indices, ord_encoder, passthrough_inf=False):
    adapter = _active.get()
    if adapter is not None:
        result = adapter.clean(X, cat_indices, ord_encoder)
        if result is not None:
            return result
    return _original_clean(
        X,
        cat_indices=cat_indices,
        ord_encoder=ord_encoder,
        passthrough_inf=passthrough_inf,
    )


def _ordinal_dispatch(self, X):
    adapter = _active.get()
    if adapter is not None:
        result = adapter.ordinal(self, X)
        if result is not None:
            return result
    return _original_ordinal(self, X)


def _install():
    global _original_clean, _original_ordinal
    with _install_lock:
        if _original_clean is None:
            import tabpfn.regressor as regressor
            from sklearn.preprocessing import OrdinalEncoder

            clean = getattr(regressor, "clean_data_transform", None)
            if (
                clean is None
                or not {"cat_indices", "ord_encoder", "passthrough_inf"}
                <= signature(clean).parameters.keys()
            ):
                return False
            _original_clean = clean
            _original_ordinal = OrdinalEncoder.transform
            regressor.clean_data_transform = _clean_dispatch
            OrdinalEncoder.transform = _ordinal_dispatch
        return True


@lru_cache(maxsize=1)
def _supported_runtime():
    try:
        return version("tabpfn") == "9.0.0" and version("scikit-learn") == "1.6.1"
    except PackageNotFoundError:
        return False


def for_estimator(estimator):
    from sklearn import get_config

    if (
        not _supported_runtime()
        or get_config().get("transform_output") != "default"
        or not _install()
    ):
        return None
    return NumericPreprocessing(estimator)


class NumericPreprocessing:
    def __init__(self, estimator):
        from sklearn.preprocessing import FunctionTransformer
        from tabpfn.preprocessing.steps.preprocessing_helpers import (
            OrderPreservingColumnTransformer,
        )

        self.encoder = getattr(estimator, "ordinal_encoder_", None)
        self.plans = WeakKeyDictionary()
        self.counts = dict(clean=0, ordinal=0, fallback=0, mismatches=0)
        self.clean_plan = None
        self.clean_verified = False
        self.width = getattr(estimator, "n_features_in_", None)
        encoder = self.encoder
        if (
            type(encoder) is not OrderPreservingColumnTransformer
            or encoder.transformer_weights
        ):
            return
        selected = encoder.selected_columns()
        if (
            not selected
            or any(type(c) not in (int, np.int64, np.int32) for c in selected)
            or selected != sorted(set(selected))
            or selected[0] < 0
            or selected[-1] >= self.width
            or encoder.n_features_in_ != self.width
            or hasattr(encoder, "feature_names_in_")
            or getattr(encoder, "_sklearn_output_config", {}).get(
                "transform", "default"
            )
            != "default"
        ):
            return
        named = [
            (name, transform, columns)
            for name, transform, columns in encoder.transformers_
            if name != "remainder"
        ]
        remainder = encoder.named_transformers_.get("remainder")
        if (
            len(named) != 1
            or list(named[0][2]) != selected
            or type(remainder) is not FunctionTransformer
            or remainder.func is not None
        ):
            return
        try:
            self.clean_plan = OrdinalPlan(named[0][1])
        except ValueError:
            return
        self.columns = selected

    @contextmanager
    def activate(self):
        from sklearn import get_config

        token = _active.set(
            self if get_config().get("transform_output") == "default" else None
        )
        try:
            yield
        finally:
            _active.reset(token)

    @staticmethod
    def reference(call, *args, **kwargs):
        token = _active.set(None)
        try:
            return call(*args, **kwargs)
        finally:
            _active.reset(token)

    def clean(self, x, cat_indices, encoder):
        if (
            self.clean_plan is None
            or encoder is not self.encoder
            or not _numeric(x)
            or x.dtype != np.float32
            or x.shape[1] != self.width
            or list(cat_indices or []) != self.columns
        ):
            self.counts["fallback"] += 1
            return None
        result = x.astype(np.float64)
        result[:, self.columns] = self.clean_plan.transform(result[:, self.columns])
        if not self.clean_verified:
            expected = self.reference(
                _original_clean, x, cat_indices=cat_indices, ord_encoder=encoder
            )
            if (
                not isinstance(expected, np.ndarray)
                or result.dtype != expected.dtype
                or not np.array_equal(result, expected, equal_nan=True)
            ):
                self.clean_plan = None
                self.counts["mismatches"] += 1
                return None
            self.clean_verified = True
        self.counts["clean"] += 1
        return result

    def ordinal(self, encoder, x):
        from sklearn.preprocessing import OrdinalEncoder

        if type(encoder) is not OrdinalEncoder:
            return None
        if encoder not in self.plans:
            try:
                self.plans[encoder] = OrdinalPlan(encoder)
            except ValueError:
                self.plans[encoder] = None
        plan = self.plans[encoder]
        result = plan.transform(x) if plan is not None else None
        if result is None:
            self.counts["fallback"] += 1
            return None
        if not plan.verified:
            expected = self.reference(_original_ordinal, encoder, x)
            if (
                not isinstance(expected, np.ndarray)
                or result.dtype != expected.dtype
                or not np.array_equal(result, expected, equal_nan=True)
            ):
                self.plans[encoder] = None
                self.counts["mismatches"] += 1
                return None
            plan.verified = True
        self.counts["ordinal"] += 1
        return result
