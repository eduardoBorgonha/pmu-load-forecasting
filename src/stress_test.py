import numpy as np
import pandas as pd
from typing import Dict, List, Callable, Any

class PowerStressOrchestrator:
    """
    Evaluates trained forecasting models on test data whose raw voltage phasors are
    corrupted with random errors (see _inject_pmu_noise).

    Tests 1 and 2: for each stress level, zero-mean random noise is added to the raw per-phase
    phasors of all buses, pipeline_fn recomputes the features from the noisy data, and every
    model is evaluated against the noise-free target. One noise realization is drawn per level.
    Test 3: a constant angle offset is added to the reference PMU (systematic bias, no noise).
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
        # Sorted so that the noise drawn for each bus does not depend on the file listing order
        self.bus_list = sorted(raw_dfs_dict.keys())
        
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
        Adds an error phasor E to each measured phasor V:
            |E|   = |x| / pi * tve_max * |V|,  x ~ VonMises(mu_rad, kappa)  (uniform on [-pi, pi] if kappa = 0)
            arg E ~ Uniform[0, 2*pi)
        so that TVE = |E| / |V| <= tve_max. Because the direction of E is uniform, the error
        has zero mean: mu_rad and kappa change the distribution of the error size, not its
        direction (no systematic bias is introduced).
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
        Applies the noise injection to every bus dataframe (columns alternate magnitude, angle).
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
        Recomputes the features from the noisy data (pipeline_fn) and evaluates all trained models.
        """
        scenario_results = []

        X_test_processed = self.pipeline_fn(noisy_buses_dict)
        if not X_test_processed.index.equals(self.y_test.index):
            raise ValueError("Index of the recomputed X_test does not match y_test.")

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
        Test 1 (called 'precision test' in this code): sweeps the von Mises concentration
        kappa with mu = 0. Lower kappa spreads the error magnitude over [0, tve_max];
        kappa = 0 gives a uniform distribution (mean TVE = tve_max / 2).
        The random generator is not reset between levels: each level uses a different draw.
        """
        print(f"Starting Test 1 - kappa sweep (TVE_max = {tve_max*100}%)...")
        final_results = []
        
        for kappa in self.kappas:
            noisy_buses = self._corrupt_all_buses(tve_max=tve_max, mu_rad=0.0, kappa=kappa)
            res = self._evaluate_models(noisy_buses, 'Precision', kappa)
            final_results.extend(res)
            
        return pd.DataFrame(final_results)


    def run_accuracy_test(self, tve_max: float = 0.01, base_seed: int = 42) -> pd.DataFrame:
        """
        Test 2 (called 'accuracy test' in this code and in the exported CSV): sweeps the von Mises
        location with kappa = 2. Each value in self.mus is mapped linearly to mu in [0, pi]
        (max(self.mus) -> pi); the values are a stress level, not a percentage.
        Increasing mu concentrates the error magnitude near tve_max (larger zero-mean errors).
        It does not simulate a systematic bias, because the error direction stays uniform.
        The random generator is reset to base_seed at each level.
        """
        print(f"Starting Test 2 - mu sweep, kappa = 2 (TVE_max = {tve_max*100}%)...")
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

    def run_reference_angle_bias_test(self,
                                      ref_bus: str = 'p13udt13213',
                                      tve_equiv_levels: List[float] = None) -> pd.DataFrame:
        """
        Test 3 - systematic angle bias at the reference PMU (e.g., a timing/synchronization error
        at the feeder-head PMU). A constant offset theta is added to the angles of the three
        phases of `ref_bus`; all other phasors are unchanged and no random noise is added.
        Since every D_Angle feature is computed relative to this bus, the offset shifts all of
        them by the same amount. (An identical offset on every PMU would cancel out.)

        The levels are given as the TVE of a pure phase error, TVE = 2*sin(theta/2) ~ theta [rad]:
        1 % TVE <-> theta ~ 0.573 deg (about 26.5 us of time error at 60 Hz).
        Both signs are tested. The test is deterministic (one run per level).
        """
        if tve_equiv_levels is None:
            tve_equiv_levels = [-0.01, -0.0075, -0.005, -0.0025, 0.0, 0.0025, 0.005, 0.0075, 0.01]

        if ref_bus not in self.raw_dfs:
            raise KeyError(f"Reference bus '{ref_bus}' not found in the raw data dictionary.")

        print(f"Starting Test 3 - angle bias at the reference PMU '{ref_bus}'...")
        final_results = []

        for tve in tve_equiv_levels:
            theta_deg = float(np.sign(tve) * np.rad2deg(2 * np.arcsin(abs(tve) / 2)))

            biased_buses = dict(self.raw_dfs)          # other buses: unchanged (not modified downstream)
            df_ref = self.raw_dfs[ref_bus].copy()
            for col_ang in df_ref.columns[1::2]:        # columns alternate magnitude, angle (degrees)
                df_ref[col_ang] = df_ref[col_ang] + theta_deg
            biased_buses[ref_bus] = df_ref

            res = self._evaluate_models(
                noisy_buses_dict=biased_buses,
                scenario_name='Reference_Angle_Bias',
                stress_value=theta_deg
            )
            for r in res:
                r['TVE_equiv_pct'] = tve * 100
            final_results.extend(res)

        return pd.DataFrame(final_results)
