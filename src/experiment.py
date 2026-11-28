import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm.notebook import tqdm
from typing import Dict, List, Optional, Any

class Experiment:
    """
    Class responsible for orchestrating the training, evaluation, and visualization 
    loop for multiple Machine Learning models.
    """
    def __init__(self, 
                 model_dict: Dict[str, Any], 
                 hyp_dict: Dict[str, Optional[Dict]], 
                 exp_name: str, 
                 X_train: pd.DataFrame, 
                 y_train: pd.Series, 
                 X_test: pd.DataFrame, 
                 y_test: pd.Series,
                 n_iter_dict: Optional[Dict[str, int]] = None):
        
        self.model_dict = model_dict
        self.hyp_dict = hyp_dict
        self.exp_name = exp_name
        self.X_train = X_train
        self.y_train = y_train
        self.X_test = X_test
        self.y_test = y_test
        # Number of combinations evaluated per model in the hyperparameter search
        # (models not listed: exhaustive search over their grid)
        self.n_iter_dict = n_iter_dict or {}

        self.final_results: List[Dict] = []

    def run_experiment(self) -> pd.DataFrame:
        """
        Executes the main pipeline for all models in the dictionary:
        1. Cross-Validation or Hyperparameter Tuning
        2. Final Training
        3. Testing Evaluation
        
        Returns:
        --------
        pd.DataFrame
            A dataframe containing all performance metrics sorted by Test RMSE.
        """
        for model_name in tqdm(self.model_dict, desc="Processing Models"):
            print(f"\n>> Processing current model: {model_name}...")
            cur_model = self.model_dict[model_name]

            # 1. CV or RandomizedSearchCV (without refit):
            if self.hyp_dict.get(model_name) is None:
                cur_model.run_cv(X_train=self.X_train, y_train=self.y_train)
            else:
                cur_model.tune_hyperparameters(
                    X_train=self.X_train,
                    y_train=self.y_train,
                    param_grid=self.hyp_dict[model_name],
                    n_iter=self.n_iter_dict.get(model_name, 50000)
                )
                
            # 2. Training:
            cur_model.train(self.X_train, self.y_train)   

            # 3. Evaluation:
            cur_model.evaluate(self.X_test, self.y_test)

            # 4. Saving results to build the final DataFrame:
            result_line = {
                'Model': model_name,
                **cur_model.cv_metrics,
                **cur_model.performance_metrics
            }
            self.final_results.append(result_line)

        # Build and sort the results dataframe
        results_df = pd.DataFrame(self.final_results)
        results_df = results_df.sort_values(by='Test_RMSE')

        return results_df

    def plot_feature_importance_comparison(self, model_names: Optional[List[str]] = None, top_n: int = 10) -> None:
        """
        Plots the feature importances of multiple models in a single comparative chart.
        
        Parameters:
        -----------
        model_names : list, optional
            List of model names to compare. If None, plots all models.
            Maximum of 4 models allowed (creates a 2x2 grid).
        top_n : int, default=10
            Number of top features to show in each subplot.
        """
        if model_names is None:
            model_names = list(self.model_dict.keys())
        
        if len(model_names) > 4:
            print("Warning: Maximum of 4 models allowed. Plotting only the first 4.")
            model_names = model_names[:4]
        
        # Define subplot layout
        nrows = (len(model_names) + 1) // 2
        ncols = min(len(model_names), 2)
        
        fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(16, 6 * nrows))
        
        # Ensure axes is iterable even if it's a single plot
        if len(model_names) == 1:
            axes = [axes]
        else:
            axes = axes.flatten()
        
        colors = ['teal', 'orange', 'purple', 'green']
        
        for idx, model_name in enumerate(model_names):
            if model_name not in self.model_dict:
                print(f"Warning: Model '{model_name}' not found.")
                continue
            
            model = self.model_dict[model_name]
            df_imp = model.training_metrics.get('feature_importances')
            
            if df_imp is None:
                print(f"Warning: Model '{model_name}' does not have calculated feature importances.")
                continue
            
            df_top = df_imp.head(top_n)
            ax = axes[idx]
            
            ax.barh(df_top['Feature'], df_top['Importancia'], color=colors[idx % len(colors)], alpha=0.8)
            ax.invert_yaxis()
            ax.set_title(f'{model_name}', fontsize=12, fontweight='bold')
            ax.set_xlabel('Importance', fontsize=10)
            ax.grid(axis='x', linestyle='--', alpha=0.7)
        
        # Remove empty subplots (if an odd number of models is provided)
        for idx in range(len(model_names), len(axes)):
            fig.delaxes(axes[idx])
        
        plt.suptitle(f'Feature Importance Comparison (Top {top_n}) - {self.exp_name}', 
                     fontsize=14, fontweight='bold', y=1.00)
        plt.tight_layout()
        plt.show()

    def plot_residuals_comparison(self, model_names: Optional[List[str]] = None) -> None:
        """
        Plots the residuals of multiple models in a single comparative chart.
        Displays a scatter plot (residuals vs prediction) and an error distribution histogram.
        
        Parameters:
        -----------
        model_names : list, optional
            List of model names to compare. If None, plots all models.
            Maximum of 4 models allowed (creates a 2x2 grid for scatters + 2x2 for histograms).
        """
        if model_names is None:
            model_names = list(self.model_dict.keys())
        
        if len(model_names) > 4:
            print("Warning: Maximum of 4 models allowed. Plotting only the first 4.")
            model_names = model_names[:4]
        
        nrows = (len(model_names) + 1) // 2
        ncols = min(len(model_names), 2)
        
        fig = plt.figure(figsize=(18, 6 * nrows))
        colors = ['purple', 'blue', 'red', 'brown']
        
        # ===== PANEL 1: Scatter plots (Residuals vs Prediction) =====
        gs1 = fig.add_gridspec(nrows, ncols, left=0.05, right=0.48, top=0.95, bottom=0.05)
        scatter_axes = []
        
        for idx, model_name in enumerate(model_names):
            if model_name not in self.model_dict:
                print(f"Warning: Model '{model_name}' not found.")
                continue
            
            model = self.model_dict[model_name]
            
            if model.residuals is None:
                print(f"Warning: Model '{model_name}' was not evaluated (residuals are None).")
                continue
            
            ax = fig.add_subplot(gs1[idx // ncols, idx % ncols])
            scatter_axes.append(ax)
            
            ax.scatter(model.y_pred, model.residuals, alpha=0.4, 
                      color=colors[idx % len(colors)], s=20)
            ax.axhline(0, color='red', linestyle='--', linewidth=2)
            ax.set_title(f'{model_name}', fontsize=11, fontweight='bold')
            ax.set_xlabel('Prediction (kW)', fontsize=9)
            ax.set_ylabel('Residual (kW)', fontsize=9)
            ax.grid(True, linestyle='--', alpha=0.6)
        
        # ===== PANEL 2: Histograms (Error Distribution) =====
        gs2 = fig.add_gridspec(nrows, ncols, left=0.52, right=0.95, top=0.95, bottom=0.05)
        hist_axes = []
        
        for idx, model_name in enumerate(model_names):
            if model_name not in self.model_dict:
                continue
            
            model = self.model_dict[model_name]
            
            if model.residuals is None:
                continue
            
            ax = fig.add_subplot(gs2[idx // ncols, idx % ncols])
            hist_axes.append(ax)
            
            ax.hist(model.residuals, bins=50, color=colors[idx % len(colors)], 
                   edgecolor='black', alpha=0.7)
            ax.axvline(0, color='red', linestyle='--', linewidth=2)
            ax.set_title(f'{model_name} - Distribution', fontsize=11, fontweight='bold')
            ax.set_xlabel('Error (kW)', fontsize=9)
            ax.set_ylabel('Frequency', fontsize=9)
            ax.grid(True, linestyle='--', alpha=0.6)
        
        fig.suptitle(f'Residuals Analysis - {self.exp_name}', 
                    fontsize=14, fontweight='bold')
        plt.show()