"""
Library for loading processed and analysis data from disk so it is appropriately stored in memory
@peterdoohan
"""

# %% Imports
import json
import numpy as np
import pandas as pd

# %% Global Variables


# %% Functions


def load(filepath):
    """Loads processed/analysis data from disk into memory. Making adjustments to the saved data as necessary."""
    # check filepath exists
    if not filepath.exists():
        return None
    data_set = filepath.parts[-4]  # processed or analysis data
    if data_set == "processed_data":
        return _processed_data(filepath)
    else:
        raise ValueError(f"Data set {data_set} not recognised, must be inprocessed_data folder")


def _processed_data(filepath):
    """Loads processed data from disk into memory. Making adjustments to the saved data as necessary."""
    processed_data_structure = filepath.name
    if processed_data_structure == "session_info.json":
        with open(filepath, "r") as infile:
            return json.load(infile)
    elif processed_data_structure == "trials.htsv":
        df = pd.read_csv(filepath, sep="\t")
        df = _unflatten_df_columns(df)
        return df
    elif processed_data_structure == "events.htsv":
        df = pd.read_csv(filepath, sep="\t")
        return df
    elif processed_data_structure == "frames.tracking.htsv":
        df = pd.read_csv(filepath, sep="\t")
        df = _unflatten_df_columns(df)
        return df
    elif processed_data_structure == "frames.trajectories.htsv":
        df = pd.read_csv(filepath, sep="\t")
        df = _unflatten_df_columns(df)
        return df
    elif processed_data_structure == "frames.trialInfo.htsv":
        df = pd.read_csv(filepath, sep="\t")
        return df
    else:
        raise ValueError(f"Processed data structure {processed_data_structure} not recognised")


def _unflatten_df_columns(df):
    """
    Unflattens columns when loading a multi-index columns from disk, see
    populate_processed_data.get_flattered_multiindex_columns to see how the columns were flattened
    and saved.
    """
    df.columns = pd.MultiIndex.from_tuples([tuple(col.split(".")) if "." in col else (col, "") for col in df.columns])
    return df
