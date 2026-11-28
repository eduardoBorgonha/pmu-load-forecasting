import os
import pandas as pd

def get_base_dir():
    """
    Returns the directory of this module (src/). Data paths are built relative to it,
    so the functions work regardless of the current working directory.
    The fallback to the current working directory is only used if __file__ is undefined.
    """
    try:
        return os.path.dirname(__file__)
    except NameError:
        return os.getcwd()

def load_all_raw():
    """
    Loads the raw simulation outputs (one parquet file per bus, plus 'power_source'
    with the feeder-head active power) for 2016, 2017 and 2018.

    Expected location:
    data/raw/<year>/solar_medium_batteries_none_timeseries/p13uhs0_1247--p13udt13213/run_<year>-01-1_<days>_days/

    Returns a dictionary {year: {file_name: DataFrame}}.
    """
    data_dict = {}
    year = 2016
    days = 365
    base_dir = get_base_dir()
    
    for i in range(3):
        if i == 0:
            days += 1
            is_2016 = True
            
        data_path = os.path.join(base_dir, "..", "data", "raw", f"{year}", "solar_medium_batteries_none_timeseries",
                          "p13uhs0_1247--p13udt13213", f"run_{year}-01-1_{days}_days")
        data_dict[year] = {}
        
        for file in os.listdir(data_path):
            if file.endswith('.parquet'):
                df_name = file.replace('.parquet', '')
                data_dict[year][df_name] = pd.read_parquet(os.path.join(data_path, file))
                
        if is_2016: 
            days -= 1
            is_2016 = False
            
        year += 1
        
    return data_dict

def create_dfs_concat(raw_data):
    """
    Takes the dictionary returned by load_all_raw and, for each dataframe,
    concatenates the data from the 3 years into a single dataframe.
    
    Returns another dictionary where the keys are the buses/meters.
    """
    data = {}
    buses = [*raw_data[2016]] # Unpacks the dictionary keys (bus names)
    
    for bus in buses:
        df_list = [raw_data[2016][bus], raw_data[2017][bus], raw_data[2018][bus]]
        data[bus] = pd.concat(df_list)
        
    return data

def load_clean_data():
    """
    Returns a dictionary containing all processed and concatenated dataframes.
    """
    raw_data = load_all_raw()
    processed_data = create_dfs_concat(raw_data)
    
    return processed_data

def load_master_df():
    """
    Loads the master dataframe containing all aggregated features.
    """
    base_dir = get_base_dir()
    file_path = os.path.join(base_dir, "..", "data", "processed", "master_df.parquet")
    
    return pd.read_parquet(file_path)