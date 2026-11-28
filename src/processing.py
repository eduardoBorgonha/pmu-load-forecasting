import pandas as pd
import numpy as np
from src.data_loader import load_clean_data

def identify_voltage_level(df_in: pd.DataFrame) -> float:
    """
    Identifies the closest voltage level (in V) to the mean of the bus.
    Considered typical levels: 7.2 kV (phase-to-neutral, 3-phase), 
    277 V (phase-to-neutral, 3-phase), 240 V (line-to-line, split-phase).
    """
    v_mean = df_in.iloc[:, 0].mean()   
    
    # Typical values in volts
    v_levels = [12470 / np.sqrt(3), 480 / np.sqrt(3), 240]  
    
    distances = {level: abs(level - v_mean) for level in v_levels}
    v_base = min(distances, key=distances.get)
    
    return v_base

def calc_pu(df: pd.DataFrame, v_level: float) -> pd.DataFrame:
    """
    Converts voltage magnitudes to Per-Unit (PU) based on the identified base voltage.
    Ignores angle columns.
    """
    df_pu = df.copy()
    v_columns = [col for col in df.columns if col.startswith('V_') and 'Angle' not in col]
    
    for col in v_columns:
        df_pu[f"{col}_pu"] = df_pu[col] / v_level
        
    return df_pu

def calc_symc(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculates symmetrical voltage components (positive, negative, and zero sequence).
    Applies only to 3-PHASE SYSTEMS.
    
    Args:
        df: DataFrame with columns V_A, Angle_A, V_B, Angle_B, V_C, Angle_C
        
    Returns:
        DataFrame with magnitudes and angles for positive, negative, and zero sequences.
    """
    # Conversion to complex phasors
    Va = df["V_A"].values * np.exp(1j * np.deg2rad(df["Angle_A"].values))
    Vb = df["V_B"].values * np.exp(1j * np.deg2rad(df["Angle_B"].values))
    Vc = df["V_C"].values * np.exp(1j * np.deg2rad(df["Angle_C"].values))

    # Sequence operator a = exp(j*120°)
    a = np.exp(1j * 2 * np.pi / 3)
    a2 = a**2

    # Symmetrical components
    V_pos = (Va + a * Vb + a2 * Vc) / 3
    V_neg = (Va + a2 * Vb + a * Vc) / 3
    V_zero = (Va + Vb + Vc) / 3

    # Returning only magnitudes and angles
    result = pd.DataFrame(index=df.index)
    result["V_pos"] = np.abs(V_pos)
    result["Angle_pos"] = np.rad2deg(np.angle(V_pos))
    result["V_neg"] = np.abs(V_neg)
    result["Angle_neg"] = np.rad2deg(np.angle(V_neg))
    result["V_zero"] = np.abs(V_zero)
    result["Angle_zero"] = np.rad2deg(np.angle(V_zero))

    return result

def calc_v_line(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculates the line-to-line voltage for split-phase systems.
    """
    Va = df["V_A"].values * np.exp(1j * np.deg2rad(df["Angle_A"].values))
    Vb = df["V_B"].values * np.exp(1j * np.deg2rad(df["Angle_B"].values))
    
    vl_array = Va - Vb

    result = pd.DataFrame(index=df.index)
    result["V_AB"] = np.abs(vl_array)
    result["Angle_AB"] = np.rad2deg(np.angle(vl_array))

    return result

def create_voltage_dict_pu(voltage_dict: dict) -> dict:
    """
    Takes the raw voltage dictionary and returns a new dictionary with 
    SYMMETRICAL COMPONENTS and LINE VOLTAGES calculated in PU.
    
    Args:
        voltage_dict: Dictionary containing all voltage dataframes.
        
    Returns:
        Dictionary with processed and PU-scaled voltage dataframes.
    """
    bus_list = list(voltage_dict.keys())

    # 1. Calculation of symmetrical components (3-phase)
    symc_dict = {}
    for bus in bus_list:
        n_phases = voltage_dict[bus].shape[1] / 2
        if n_phases == 3: 
            symc_dict[bus] = calc_symc(voltage_dict[bus])

    # 2. Calculation of line voltages (Split-phase)
    v_l_dict = {}
    for bus in bus_list:
        n_phases = voltage_dict[bus].shape[1] / 2
        if n_phases == 2: 
            v_l_dict[bus] = calc_v_line(voltage_dict[bus])

    # 3. Merging into a single dictionary and converting to PU
    voltage_dict_pu = {}
    
    for bus in v_l_dict:
        v_level = identify_voltage_level(v_l_dict[bus])
        voltage_dict_pu[bus] = calc_pu(v_l_dict[bus], v_level=v_level)
        
    for bus in symc_dict:
        v_level = identify_voltage_level(symc_dict[bus])
        voltage_dict_pu[bus] = calc_pu(symc_dict[bus], v_level=v_level)
    
    return voltage_dict_pu

def create_master_df(voltage_dict_pu: dict, p_df: pd.DataFrame) -> pd.DataFrame:
    """
    Builds the master dataframe used for modeling:
    - P_TOTAL: sum of the three phase active powers at the feeder head (kW);
    - V_ref, Angle_ref: positive-sequence voltage (pu) and angle (deg) of the reference bus
      p13udt13213 (medium-voltage bus at the feeder head);
    - V_<bus>: positive-sequence (3-phase) or line-to-line (split-phase) voltage magnitude in pu;
    - D_Angle_<bus>: Angle_ref - angle of the bus voltage (deg, not wrapped to [-180, 180)).
      For split-phase buses this angle includes an offset of about 0 or +/-120 deg, depending on
      the primary phase that feeds the service transformer.
    Columns are selected by position; see notebook 01 for the column order.
    """
    ref_bus = "p13udt13213"
    df = pd.DataFrame(index=voltage_dict_pu[ref_bus].index)
    
    df["P_TOTAL"] = p_df["P_1"] + p_df["P_2"] + p_df["P_3"]
    df["V_ref"] = voltage_dict_pu[ref_bus].iloc[:, -3]
    df["Angle_ref"] = voltage_dict_pu[ref_bus].iloc[:, 1]
    
    for bus in voltage_dict_pu:     
        if bus != ref_bus:
            # Split-phase bus logic
            if voltage_dict_pu[bus].shape[1] == 3:
                df[f"V_{bus}"] = voltage_dict_pu[bus].iloc[:, -1]
            # 3-phase bus logic
            else:
                df[f"V_{bus}"] = voltage_dict_pu[bus].iloc[:, -3]
                
            # Compute angle difference relative to the reference bus
            df[f"D_Angle_{bus}"] = df["Angle_ref"] - voltage_dict_pu[bus].iloc[:, 1]
            
    return df

def master_df_pipeline() -> pd.DataFrame:
    """
    Main pipeline to execute the entire ETL process: 
    loads raw data, calculates PU/Symmetrical components, and generates the master dataframe.
    """
    # 1. Load data
    data_dict = load_clean_data()
    power_df = data_dict['power_source']
    
    voltage_dict = data_dict.copy()
    voltage_dict.pop('power_source')

    # 2. Create the PU dictionary (Symmetrical components & Line voltages)
    voltage_dict_pu = create_voltage_dict_pu(voltage_dict=voltage_dict)

    # 3. Create and return the final dataframe for analysis
    return create_master_df(voltage_dict_pu=voltage_dict_pu, p_df=power_df)