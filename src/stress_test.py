import numpy as np
import pandas as pd
from typing import Dict, List, Callable, Any

class PowerStressOrchestrator:
    """
    Orchestrates stress testing for Power Forecasting models under 
    simulated PMU phasor measurement uncertainty.
    """
    def __init__(self, 
                 raw_dfs_dict: Dict[str, pd.DataFrame], 
                 models_dict: Dict[str, Any], 
                 pipeline_fn: Callable, 
                 y_test: pd.Series, 
                 kappas: List[float] = None, 
                 mus: List[float] = None, 
                 random_seed: int = 42):
        
        self.raw_dfs = raw_dfs_dict
        self.models = models_dict        
        self.pipeline_fn = pipeline_fn   
        self.y_test = y_test             
        self.rng = np.random.default_rng(seed=random_seed)
        self.bus_list = list(raw_dfs_dict.keys())
        
        self.kappas = kappas if kappas is not None else [16.0, 8.0, 4.0, 2.0, 1.0, 0.0]
        self.mus = mus if mus is not None else [0.0, 0.01, 0.02, 0.03, 0.04, 0.05]

    def _inject_pmu_noise(self, 
                          df: pd.DataFrame, 
                          mag_cols: List[str], 
                          ang_cols: List[str], 
                          rng: np.random.Generator, 
                          mu_rad: float, 
                          kappa: float, 
                          tve_max: float = 0.01, 
                          is_degrees: bool = True) -> pd.DataFrame:
        """
        Injects Von Mises and Uniform noise into magnitude and angle measurements.
        """
        df_noisy = df.copy()
        
        for col_mag, col_ang in zip(mag_cols, ang_cols):
            mag = df_noisy[col_mag].values
            ang = df_noisy[col_ang].values
            
            if is_degrees:
                ang = np.deg2rad(ang)
            
            real_orig = mag * np.cos(ang)
            imag_orig = mag * np.sin(ang)
            
            x_vonmises = rng.vonmises(mu_rad, kappa, size=len(mag))
            error_mag = np.abs(x_vonmises) * (tve_max / np.pi) * mag 
            
            error_ang = rng.uniform(0, 2 * np.pi, size=len(mag))
            
            error_real = error_mag * np.cos(error_ang)
            error_imag = error_mag * np.sin(error_ang)
            
            real_noisy = real_orig + error_real
            imag_noisy = imag_orig + error_imag
            
            mag_noisy = np.sqrt(real_noisy**2 + imag_noisy**2)
            ang_noisy = np.arctan2(imag_noisy, real_noisy)
            
            if is_degrees:
                ang_noisy = np.rad2deg(ang_noisy)
                
            df_noisy[col_mag] = mag_noisy
            df_noisy[col_ang] = ang_noisy
            
        return df_noisy
    
    def _corrupt_all_buses(self, tve_max: float, mu_rad: float, kappa: float) -> Dict[str, pd.DataFrame]:
        """
        Iterates over all bus dataframes and applies the noise injection.
        """
        noisy_buses_dict = {}
        for bus in self.bus_list:
            df = self.raw_dfs[bus]
            noisy_df = self._inject_pmu_noise(
                df=df,
                mag_cols=df.columns[::2],
                ang_cols=df.columns[1::2],
                rng=self.rng,
                tve_max=tve_max,
                mu_rad=mu_rad,
                kappa=kappa
            )
            noisy_buses_dict[bus] = noisy_df
            
        return noisy_buses_dict
    
    def _evaluate_models(self, noisy_buses_dict: Dict[str, pd.DataFrame], scenario_name: str, stress_value: float) -> List[Dict]:
        """
        Applies the feature pipeline to the noisy data and evaluates all trained models.
        """
        scenario_results = []

        X_test_processed = self.pipeline_fn(noisy_buses_dict)

        for algo_name, model in self.models.items():
            
            performance_metrics = model.evaluate(X_test_processed, self.y_test)

            result_register = {
                'Scenario': scenario_name,
                'Stress_Value': stress_value,
                'Model': algo_name
            }
            
            result_register.update(performance_metrics)
            scenario_results.append(result_register)

        return scenario_results
    
    def run_precision_test(self, tve_max: float = 0.01) -> pd.DataFrame:
        """
        Executes the Precision Test battery (Noise Dispersion / Kappa variance).
        """
        print(f"Starting Precision Test (TVE_max = {tve_max*100}%)...")
        final_results = []
        
        for kappa in self.kappas:
            noisy_buses = self._corrupt_all_buses(tve_max=tve_max, mu_rad=0.0, kappa=kappa)
            res = self._evaluate_models(noisy_buses, 'Precision', kappa)
            final_results.extend(res)
            
        return pd.DataFrame(final_results)


    def run_accuracy_test(self, tve_max: float = 0.01, base_seed: int = 42) -> pd.DataFrame:
        """
        Executes the Accuracy Test battery (Systematic Bias / Mu variance).
        """
        print(f"Starting Accuracy Test (TVE_max base = {tve_max*100}%)...")
        final_results = []
        
        max_mu_tested = max(self.mus)
        
        for mu_pct in self.mus: 
            self.rng = np.random.default_rng(seed=base_seed)
            
            mu_rad = (mu_pct / max_mu_tested) * np.pi if max_mu_tested > 0 else 0.0
            
            noisy_buses = self._corrupt_all_buses(
                tve_max=tve_max, 
                mu_rad=mu_rad, 
                kappa=2.0
            )
            
            res = self._evaluate_models(
                noisy_buses_dict=noisy_buses, 
                scenario_name='Accuracy', 
                stress_value=mu_pct
            )
            
            final_results.extend(res)
            
        return pd.DataFrame(final_results)