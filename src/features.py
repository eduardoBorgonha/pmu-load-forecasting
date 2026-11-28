import pandas as pd
import numpy as np
from typing import List

# Phasor feature columns of the 19 LV buses. The MV bus p13umv66 and the
# reference bus (V_ref, Angle_ref) are not included.
VOLTAGE_FEATURES = [
    'V_p13udt18527lv', 'V_p13udt17970lv', 'V_p13udt17971lv', 
    'V_p13udt18196lv', 'V_p13udt18972lv', 'V_p13udt18185lv', 
    'V_p13udt923lv', 'V_p13udt13170lv', 'V_p13udt18499lv', 
    'V_p13udt13199lv', 'V_p13udt13208lv', 'V_p13udt13151lv', 
    'V_p13udt13139lv', 'V_p13udt18493lv', 'V_p13udt18508lv', 
    'V_p13udt17504lv', 'V_p13udt13169lv', 'V_p13udt13243lv', 
    'V_p13udt13053lv'
]

ANGLE_FEATURES = [
    'D_Angle_p13udt18527lv', 'D_Angle_p13udt17970lv', 'D_Angle_p13udt17971lv', 
    'D_Angle_p13udt18196lv', 'D_Angle_p13udt18972lv', 'D_Angle_p13udt18185lv', 
    'D_Angle_p13udt923lv', 'D_Angle_p13udt13170lv', 'D_Angle_p13udt18499lv', 
    'D_Angle_p13udt13199lv', 'D_Angle_p13udt13208lv', 'D_Angle_p13udt13151lv', 
    'D_Angle_p13udt13139lv', 'D_Angle_p13udt18493lv', 'D_Angle_p13udt18508lv', 
    'D_Angle_p13udt17504lv', 'D_Angle_p13udt13169lv', 'D_Angle_p13udt13243lv', 
    'D_Angle_p13udt13053lv'
]

ALL_PHASOR_FEATURES = VOLTAGE_FEATURES + ANGLE_FEATURES

def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extracts calendar information from the datetime index and converts it into cyclic representations.
    
    Creates sine/cosine features to capture the periodicity of:
    - Hour of the day (0-23h with minute fractions)
    - Day of the week (Monday=0, Sunday=6)
    - Month of the year (January=1, December=12)

    Parameters:
    -----------
    df : pd.DataFrame
        Input DataFrame with a DatetimeIndex.
    
    Returns:
    --------
    pd.DataFrame
        Original DataFrame augmented with 6 new cyclic features.
    
    Raises:
    -------
    TypeError
        If the DataFrame index is not a DatetimeIndex.
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("The DataFrame index must be a DatetimeIndex to extract calendar features.")
    
    df_feat = df.copy()

    # 1. Hour of the day (including minute fractions for 15-min resolution):
    fractional_hours = df_feat.index.hour + df_feat.index.minute / 60.0
    df_feat['hour_sin'] = np.sin(2 * np.pi * fractional_hours / 24.0)
    df_feat['hour_cos'] = np.cos(2 * np.pi * fractional_hours / 24.0)

    # 2. Day of the week (Monday=0, Sunday=6):
    day_of_week = df_feat.index.dayofweek 
    df_feat['day_week_sin'] = np.sin(2 * np.pi * day_of_week / 7.0)
    df_feat['day_week_cos'] = np.cos(2 * np.pi * day_of_week / 7.0)
    
    # 3. Month of the year (January=1, December=12):
    months = df_feat.index.month
    df_feat['month_sin'] = np.sin(2 * np.pi * months / 12.0)
    df_feat['month_cos'] = np.cos(2 * np.pi * months / 12.0)
    
    return df_feat

def add_lag_features(df: pd.DataFrame, columns_to_lag: List[str], lags: List[int] = [4, 5]) -> pd.DataFrame:
    """
    Creates historical lag features for the specified columns.
    Default lags [4, 5] represent t-1h and t-1h15m for 15-min resolution data.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input DataFrame containing the target columns.
    columns_to_lag : List[str]
        List of column names to shift.
    lags : List[int]
        List of integer steps to shift the data.
        
    Returns:
    --------
    pd.DataFrame
        DataFrame augmented with lagged features.
    """
    df_feat = df.copy()
    
    for column in columns_to_lag:
        if column not in df_feat.columns:
            continue
            
        for lag in lags:
            df_feat[f'lag_{lag}_{column}'] = df_feat[column].shift(lag)
            
    return df_feat