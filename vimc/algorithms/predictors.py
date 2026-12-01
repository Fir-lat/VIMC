from .group_per import STRATEGY
import gc
from contextlib import nullcontext
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from stat import S_ISREG
import time
import numpy as np


@lru_cache(maxsize=1)
def _stateless_regressor_types():
    try:
        if version("tabpfn") == "9.0.0":
            from tabpfn.base import RegressorModelSpecs
            from tabpfn.inference import InferenceEngineExplicitKVCache

            return RegressorModelSpecs, InferenceEngineExplicitKVCache
    except (ImportError, PackageNotFoundError):
        pass
    return None


class Predictor:
    def __init__(self, kind, cfg):
        self.kind, self.cfg = kind, cfg
        self.model = self.constant = None
        self.numeric = None
        self._weight_key = self._weights = None
        self.fits = 0
        self.fit_seconds = self.predict_seconds = 0.0

    def _local_weight_key(self):
        if (
            self.kind != "tabpfn"
            or not self.cfg.get(
                "reuse_frozen_weights",
                self.cfg.get("context_strategy") == STRATEGY,
            )
            or _stateless_regressor_types() is None
        ):
            return None
        path = self.cfg["model_path"]
        if not isinstance(path, (str, Path)):
            return None
        path = Path(path)
        try:
            st = path.stat()
        except FileNotFoundError:
            return None
        if not S_ISREG(st.st_mode):
            return None
        return (
            path,
            st.st_dev,
            st.st_ino,
            st.st_mtime_ns,
            st.st_size,
            self.cfg["device"],
            self.cfg["n_estimators"],
            self.cfg["seed"],
        )

    def fit(self, x, y):
        started = time.monotonic()
        x, y = np.asarray(x), np.asarray(y)
        if (
            not len(x)
            or len(x) != len(y)
            or not np.isfinite(x).all()
            or not np.isfinite(y).all()
        ):
            raise ValueError("Invalid regression/classification data")
        had_model = self.model is not None
        self.constant = y[0].item() if np.all(y == y[0]) else None
        key = self._local_weight_key() if self.constant is None else None
        if key != self._weight_key:
            self._weight_key = self._weights = None
        self.numeric = None
        self.model = None
        if (
            self.kind == "tabpfn"
            and self._weights is None
            and (had_model or self.cfg.get("context_strategy") != STRATEGY)
        ):
            import torch

            gc.collect()
            if str(self.cfg["device"]).startswith("cuda"):
                torch.cuda.empty_cache()
        if self.constant is None:
            if self.kind == "tabpfn":
                import torch
                from tabpfn import TabPFNRegressor

                self.model = TabPFNRegressor(
                    model_path=self._weights
                    if self._weights is not None
                    else self.cfg["model_path"],
                    device=self.cfg["device"],
                    n_estimators=self.cfg["n_estimators"],
                    random_state=self.cfg["seed"],
                    fit_mode="fit_with_cache",
                    keep_cache_on_device=True,
                    n_preprocessing_jobs=1,
                    show_progress_bar=False,
                )
                with torch.no_grad():
                    self.model.fit(x, y)
                for model in self.model.models_:
                    model.eval().requires_grad_(False)
                if key is not None and self._weights is None:
                    specs, engine = _stateless_regressor_types()
                    if (
                        isinstance(getattr(self.model, "executor_", None), engine)
                        and len(self.model.models_) == 1
                    ):
                        # This engine keeps all fitted KV caches on the executor. Reuse
                        # only this predictor's frozen module and checkpoint-space borders.
                        self._weights = specs(
                            self.model.models_[0],
                            self.model.configs_[0],
                            self.model.inference_config_,
                            self.model.znorm_space_bardist_,
                        )
                        self._weight_key = key
                if self.cfg["fast_numeric_preprocessing"]:
                    from .numeric_preprocessing import for_estimator

                    self.numeric = for_estimator(self.model)
            elif self.kind == "extratrees":
                from sklearn.ensemble import ExtraTreesRegressor

                self.model = ExtraTreesRegressor(
                    n_estimators=self.cfg["trees"],
                    random_state=self.cfg["seed"],
                    n_jobs=self.cfg.get("tree_jobs", 1),
                )
                self.model.fit(x, y)
                self.model.n_jobs = self.cfg.get(
                    "tree_predict_jobs", self.cfg.get("tree_jobs", 1)
                )
            else:
                raise ValueError(self.kind)
        self.fits += 1
        self.fit_seconds += time.monotonic() - started

    def predict(self, x):
        started = time.monotonic()
        if self.constant is not None or self.model is None:
            output = np.full(
                len(x), self.constant if self.constant is not None else 0.0
            )
        elif self.kind == "tabpfn":
            import torch

            with (
                torch.no_grad(),
                self.numeric.activate() if self.numeric is not None else nullcontext(),
            ):
                output = np.asarray(self.model.predict(x, output_type="mean")).reshape(
                    -1
                )
        else:
            output = np.asarray(self.model.predict(x)).reshape(-1)
        if not np.isfinite(output).all():
            raise FloatingPointError("Nonfinite prediction")
        self.predict_seconds += time.monotonic() - started
        return output
