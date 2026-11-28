import time
import numpy as np
import pandas as pd
from typing import Dict, Any

from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, mean_absolute_percentage_error, r2_score


class PersistenceModel:
    """
    Naive persistence reference: the forecast for time t is the measured target at t - lag.
    With the 15-min time step, lag = 4 gives a 1-hour persistence, the same horizon as the
    phasor-based models.

    It exposes the same interface as src.model.Model (run_cv, train, evaluate and the metric
    attributes), so it can be used by Experiment, PowerStressOrchestrator and the Streamlit app.
    The X arguments are ignored: the forecast uses only past values of the target, taken from
    `target_series` by timestamp. For this reason y_train / y_test must be pandas Series indexed
    by time, and the forecast is not affected by errors added to the voltage phasors.
    """
    def __init__(self, target_series: pd.Series, lag: int = 4, step: str = '15min',
                 model_name: str = 'Persistence_1h', n_splits: int = 5):
        self.lag = lag
        self.model_name = model_name
        self.features = []
        self.tscv = TimeSeriesSplit(n_splits=n_splits)
        # Lagged target, indexed by the forecast time (shift by time, robust to missing rows)
        self.lagged_target = target_series.shift(freq=lag * pd.Timedelta(step))

        self.performance_metrics: Dict[str, float] = {}
        self.cv_metrics: Dict[str, float] = {}
        self.training_metrics: Dict[str, Any] = {'feature_importances': None}

        self.y_test = None
        self.y_pred = None
        self.residuals = None
        self.training_time_s = 0.0
        self.inference_time_s = None

    def _predict(self, y: pd.Series) -> np.ndarray:
        if not isinstance(y, pd.Series):
            raise TypeError("PersistenceModel needs the target as a pandas Series indexed by time.")
        y_pred = self.lagged_target.reindex(y.index).values
        if np.isnan(y_pred).any():
            raise ValueError("Lagged target missing for some timestamps (check the series passed to PersistenceModel).")
        return y_pred

    @staticmethod
    def _metrics(y_true, y_pred) -> Dict[str, float]:
        return {
            'RMSE': root_mean_squared_error(y_true, y_pred),
            'MAE': mean_absolute_error(y_true, y_pred),
            'MAPE': mean_absolute_percentage_error(y_true, y_pred),
            'R2': r2_score(y_true, y_pred),
        }

    def run_cv(self, X_train: pd.DataFrame, y_train: pd.Series) -> Dict[str, float]:
        """Metrics on the same TimeSeriesSplit validation folds as the other models (no fitting)."""
        print(f"[{self.model_name}] Computing metrics on {self.tscv.get_n_splits()} validation folds...")
        fold_metrics = []
        for _, val_idx in self.tscv.split(y_train):
            y_val = y_train.iloc[val_idx]
            fold_metrics.append(self._metrics(y_val.values, self._predict(y_val)))
        fold_df = pd.DataFrame(fold_metrics)
        self.cv_metrics = {f'CV_{k}': fold_df[k].mean() for k in ['RMSE', 'MAE', 'MAPE', 'R2']}
        return self.cv_metrics

    def train(self, X_train: pd.DataFrame, y_train: pd.Series) -> None:
        """Nothing to fit."""
        self.training_time_s = 0.0

    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, float]:
        start = time.perf_counter()
        y_pred = self._predict(y_test)
        self.inference_time_s = time.perf_counter() - start

        self.y_pred = y_pred
        self.y_test = y_test.values
        self.residuals = self.y_test - self.y_pred

        m = self._metrics(self.y_test, self.y_pred)
        self.performance_metrics = {
            'Test_RMSE': m['RMSE'],
            'Test_MAE': m['MAE'],
            'Test_MAPE': m['MAPE'],
            'Test_R2': m['R2'],
            'Train_Time_s': self.training_time_s,
            'Inference_Time_s': self.inference_time_s
        }
        print(f"[{self.model_name}] Test Results: {self.performance_metrics}")
        return self.performance_metrics
