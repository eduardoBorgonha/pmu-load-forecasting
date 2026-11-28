import time
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any

from sklearn.model_selection import cross_validate, TimeSeriesSplit, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, mean_absolute_percentage_error, r2_score
from sklearn.inspection import permutation_importance

class Model:
    """
    Wrapper class to standardize the training, cross-validation, evaluation, 
    and feature importance extraction for various Machine Learning models.
    """
    def __init__(self, model: Any, features: List[str], model_name: str, n_splits: int = 5):
        self.model = model
        self.features = features
        self.model_name = model_name
        self.pipeline: Optional[Pipeline] = None
        self.tscv = TimeSeriesSplit(n_splits=n_splits)
        
        # Performance and CV metrics dictionaries
        self.search_results: Optional[pd.DataFrame] = None   # filled by tune_hyperparameters
        self.performance_metrics: Dict[str, float] = {}
        self.cv_metrics: Dict[str, float] = {}
        self.training_metrics: Dict[str, Any] = {'feature_importances': None}
        
        # Residuals and predictions tracking
        self.y_test: Optional[np.ndarray] = None
        self.y_pred: Optional[np.ndarray] = None
        self.residuals: Optional[np.ndarray] = None
        self.training_time_s: Optional[float] = None
        self.inference_time_s: Optional[float] = None

    def _build_pipeline(self) -> None:
        """Internal method to construct the scaling and regression pipeline."""
        self.pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('regressor', self.model)
        ])

    def run_cv(self, X_train: pd.DataFrame, y_train: pd.Series) -> Dict[str, float]:
        """
        Executes Time Series Cross-Validation using an expanding window approach.
        """
        print(f"[{self.model_name}] Running cross-validation with {self.tscv.get_n_splits()} splits...")

        X_train_filtered = X_train[self.features] 

        if self.pipeline is None:
            self._build_pipeline()

        cv_results = cross_validate(
            estimator=self.pipeline,
            X=X_train_filtered,
            y=y_train,
            cv=self.tscv,
            scoring=['neg_root_mean_squared_error', 'neg_mean_absolute_error', 'neg_mean_absolute_percentage_error', 'r2'],
            n_jobs=-1
        )

        self.cv_metrics = {
            'CV_RMSE': -np.mean(cv_results['test_neg_root_mean_squared_error']),
            'CV_MAE': -np.mean(cv_results['test_neg_mean_absolute_error']),
            'CV_MAPE': -np.mean(cv_results['test_neg_mean_absolute_percentage_error']),
            'CV_R2': np.mean(cv_results['test_r2'])
        }

        return self.cv_metrics
    
    def train(self, X_train: pd.DataFrame, y_train: pd.Series) -> None:
        """
        Trains the definitive model on the entire historical training dataset.
        """
        X_train_filtered = X_train[self.features]
        
        if self.pipeline is None:
            self._build_pipeline()
            
        start_train = time.perf_counter()
        self.pipeline.fit(X_train_filtered, y_train)
        end_train = time.perf_counter()
        
        self.training_time_s = end_train - start_train
        self._extract_feature_importance(X_train_filtered, y_train)

    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, float]:
        """
        Evaluates the trained model on the test dataset and calculates residuals.
        """
        X_test_filtered = X_test[self.features]
        
        start_predict = time.perf_counter()
        y_pred = self.pipeline.predict(X_test_filtered)
        end_predict = time.perf_counter()
        
        self.inference_time_s = end_predict - start_predict   

        self.y_pred = y_pred
        self.y_test = y_test.values if isinstance(y_test, pd.Series) else y_test
        self.residuals = self.y_test - self.y_pred

        self.performance_metrics = {
            'Test_RMSE' : root_mean_squared_error(self.y_test, self.y_pred),
            'Test_MAE' : mean_absolute_error(self.y_test, self.y_pred),
            'Test_MAPE': mean_absolute_percentage_error(self.y_test, self.y_pred),
            'Test_R2' : r2_score(self.y_test, self.y_pred),
            'Train_Time_s': self.training_time_s,
            'Inference_Time_s': self.inference_time_s
        }  
        print(f"[{self.model_name}] Test Results: {self.performance_metrics}")
        
        return self.performance_metrics
    
    def _extract_feature_importance(self, X_train: pd.DataFrame, y_train: pd.Series) -> None:
        """
        Extracts feature importance using .coef_, .feature_importances_, or 
        permutation importance as a fallback for black-box models.
        """
        internal_model = self.pipeline.named_steps['regressor']
        importances = None
        
        if hasattr(internal_model, 'coef_'):
            importances = np.abs(internal_model.coef_)
            if importances.ndim > 1:
                importances = importances.ravel()
        elif hasattr(internal_model, 'feature_importances_'):
            importances = internal_model.feature_importances_
        else:
            print(f"[{self.model_name}] Calculating Permutation Importance (Fallback)...")
            result = permutation_importance(
                self.pipeline, X_train, y_train, 
                scoring='neg_root_mean_squared_error', n_repeats=5, random_state=42, n_jobs=-1
            )
            importances = result.importances_mean
            
        if importances is not None:
            df_imp = pd.DataFrame({'Feature': self.features, 'Importancia': importances})
            self.training_metrics['feature_importances'] = df_imp.sort_values(by='Importancia', ascending=False)
      
    def tune_hyperparameters(self, X_train: pd.DataFrame, y_train: pd.Series, param_grid: Dict, n_iter: int = 50000) -> Dict:
        """
        Hyperparameter search with RandomizedSearchCV and TimeSeriesSplit, selecting the
        combination with the lowest mean CV RMSE.

        The search samples min(n_iter, grid size) combinations without replacement (fixed seed),
        so it is exhaustive when n_iter is at least the grid size.

        refit=False: the selected parameters are set on the pipeline, and the final fit is done
        by train(), so that the reported training time refers to a single fit.
        """
        n_grid = int(np.prod([len(v) for v in param_grid.values()]))
        print(f"[{self.model_name}] Hyperparameter search: {min(n_iter, n_grid)} of {n_grid} combinations "
              f"x {self.tscv.get_n_splits()} folds...")

        X_train_filtered = X_train[self.features]
        self._build_pipeline() 

        # The search runs the fits in parallel (n_jobs=-1). To avoid oversubscribing the CPU,
        # estimators with their own n_jobs use a single thread during the search; their original
        # value is restored for the final training.
        inner_n_jobs = self.pipeline.named_steps['regressor'].get_params().get('n_jobs', None)
        if inner_n_jobs is not None:
            self.pipeline.set_params(regressor__n_jobs=1)

        param_distributions = {f'regressor__{key}': val for key, val in param_grid.items()}

        random_search = RandomizedSearchCV(
            estimator=self.pipeline,
            param_distributions=param_distributions,
            n_iter=min(n_iter, n_grid),
            cv=self.tscv,
            scoring=['neg_root_mean_squared_error', 'neg_mean_absolute_error', 'neg_mean_absolute_percentage_error', 'r2'],
            n_jobs=-1,
            random_state=42,
            verbose=1,
            refit=False
        )

        random_search.fit(X_train_filtered, y_train)
        results = random_search.cv_results_

        # Keep a summary of every evaluated combination (exported by notebook 03)
        summary_cols = ['params', 'rank_test_neg_root_mean_squared_error',
                        'mean_test_neg_root_mean_squared_error', 'std_test_neg_root_mean_squared_error',
                        'mean_test_neg_mean_absolute_error', 'mean_test_r2', 'mean_fit_time']
        summary = {c: results[c] for c in summary_cols}
        summary['params'] = [{k.replace('regressor__', ''): v for k, v in p.items()} for p in results['params']]
        self.search_results = (pd.DataFrame(summary)
                               .sort_values('rank_test_neg_root_mean_squared_error')
                               .reset_index(drop=True))
        
        best_idx = np.argmin(results['rank_test_neg_root_mean_squared_error'])

        self.cv_metrics = {
            'CV_RMSE': -results['mean_test_neg_root_mean_squared_error'][best_idx],
            'CV_MAE': -results['mean_test_neg_mean_absolute_error'][best_idx],
            'CV_MAPE': -results['mean_test_neg_mean_absolute_percentage_error'][best_idx],
            'CV_R2': results['mean_test_r2'][best_idx]
        }
        
        print(f"[{self.model_name}] Optimized CV Metrics: {self.cv_metrics}")

        best_params_raw = results['params'][best_idx]
        best_params_clean = {k.replace('regressor__', ''): v for k, v in best_params_raw.items()}
        
        print(f"[{self.model_name}] Best parameters found: {best_params_clean}")

        self.pipeline.set_params(**best_params_raw)
        if inner_n_jobs is not None:
            self.pipeline.set_params(regressor__n_jobs=inner_n_jobs)
        
        return best_params_clean