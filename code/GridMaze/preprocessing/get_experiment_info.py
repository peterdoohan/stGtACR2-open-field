"""
Creates multiple .json/ .htsv files with experimental details used for preprocessing and analysis,
saved in the data/experiment_info folder.
@peterdoohan
"""

# %% Imports
import json
from pathlib import Path
import pandas as pd
import numpy as np
from datetime import date

# %%

EXPERIMENT_INFO_PATH = Path("../data/experiment_info/")

# %% subject_IDs

SUBJECT_IDS = [
    "mFC-opto_23",
    "mFC-opto_24",
    "mFC-opto_25",
    "mFC-opto_26",
    "mFC-opto_27",
    "mFC-opto_28",
    "mFC-opto_29",
    "mFC-opto_30",
    "mFC-opto_31",
    "mFC-opto_32",
    "mFC-opto_34",
    "mFC-opto_35",
    "mFC-opto_36",
    "mFC-opto_37",
    "mFC-opto_38",
]

SUBJECT_INFO_DF = pd.DataFrame(
    [
        {
            "subject_ID": "mFC-opto_23",
            "sex": "male",
            "cage_name": "M1",
            "cage_color": "orange",
            "cap_marking": "orange",
            "condition": "opto",
            "big_maze_rig": "L",
            "surgery_date": date(2025, 10, 14),
        },
        {
            "subject_ID": "mFC-opto_24",
            "sex": "male",
            "cage_name": "M1",
            "cage_color": "orange",
            "cap_marking": "orange-orange",
            "condition": "control",
            "big_maze_rig": "L",
            "surgery_date": date(2025, 10, 14),
        },
        {
            "subject_ID": "mFC-opto_25",
            "sex": "male",
            "cage_name": "M1",
            "cage_color": "orange",
            "cap_marking": "orange-blue",
            "condition": "control",
            "big_maze_rig": "L",
            "surgery_date": date(2025, 10, 14),
        },
        {
            "subject_ID": "mFC-opto_26",
            "sex": "male",
            "cage_name": "M1",
            "cage_color": "orange",
            "cap_marking": "orange-black",
            "condition": "opto",
            "big_maze_rig": "L",
            "surgery_date": date(2025, 10, 14),
        },
        {
            "subject_ID": "mFC-opto_27",
            "sex": "male",
            "cage_name": "M2",
            "cage_color": "pink",
            "cap_marking": "pink",
            "condition": "opto",
            "big_maze_rig": "R",
            "surgery_date": date(2025, 10, 16),
        },
        {
            "subject_ID": "mFC-opto_28",
            "sex": "male",
            "cage_name": "M2",
            "cage_color": "pink",
            "cap_marking": "pink-pink",
            "condition": "control",
            "big_maze_rig": "R",
            "surgery_date": date(2025, 10, 16),
        },
        {
            "subject_ID": "mFC-opto_29",
            "sex": "male",
            "cage_name": "M2",
            "cage_color": "pink",
            "cap_marking": "pink-blue",
            "condition": "control",
            "big_maze_rig": "R",
            "surgery_date": date(2025, 10, 16),
        },
        {
            "subject_ID": "mFC-opto_30",
            "sex": "male",
            "cage_name": "M2",
            "cage_color": "pink",
            "cap_marking": "pink-black",
            "condition": "opto",
            "big_maze_rig": "R",
            "surgery_date": date(2025, 10, 16),
        },
        {
            "subject_ID": "mFC-opto_31",
            "sex": "female",
            "cage_name": "F1",
            "cage_color": "green",
            "cap_marking": "green",
            "condition": "opto",
            "big_maze_rig": "L",
            "surgery_date": date(2025, 10, 15),
        },
        {
            "subject_ID": "mFC-opto_32",
            "sex": "female",
            "cage_name": "F1",
            "cage_color": "green",
            "cap_marking": "green-green",
            "condition": "control",
            "big_maze_rig": "L",
            "surgery_date": date(2025, 10, 15),
        },
        {
            "subject_ID": "mFC-opto_34",
            "sex": "female",
            "cage_name": "F1",
            "cage_color": "green",
            "cap_marking": "green-black",
            "condition": "control",
            "big_maze_rig": "L",
            "surgery_date": date(2025, 10, 15),
        },
        {
            "subject_ID": "mFC-opto_35",
            "sex": "female",
            "cage_name": "F2",
            "cage_color": "yellow",
            "cap_marking": "yellow",
            "condition": "control",
            "big_maze_rig": "R",
            "surgery_date": date(2025, 10, 13),
        },
        {
            "subject_ID": "mFC-opto_36",
            "sex": "female",
            "cage_name": "F2",
            "cage_color": "yellow",
            "cap_marking": "yellow-yellow",
            "condition": "opto",
            "big_maze_rig": "R",
            "surgery_date": date(2025, 10, 13),
        },
        {
            "subject_ID": "mFC-opto_37",
            "sex": "female",
            "cage_name": "F2",
            "cage_color": "yellow",
            "cap_marking": "yellow-blue",
            "condition": "control",
            "big_maze_rig": "R",
            "surgery_date": date(2025, 10, 13),
        },
        {
            "subject_ID": "mFC-opto_38",
            "sex": "female",
            "cage_name": "F2",
            "cage_color": "yellow",
            "cap_marking": "yellow-black",
            "condition": "opto",
            "big_maze_rig": "R",
            "surgery_date": date(2025, 10, 13),
        },
    ]
)

# %%
DATE2SUBJECT_SESSIONS = {
    "2025-12-14": ["mFC-opto_23", "mFC-opto_24", "mFC-opto_25", "mFC-opto_26", 
                   "mFC-opto_35", "mFC-opto_36", "mFC-opto_37", "mFC-opto_38"],
    "2025-12-15": ["mFC-opto_31", "mFC-opto_32", "mFC-opto_34", 
                   "mFC-opto_27", "mFC-opto_28", "mFC-opto_29", "mFC-opto_30",],
    "2025-12-16": ["mFC-opto_23", "mFC-opto_24", "mFC-opto_25", "mFC-opto_26", 
                   "mFC-opto_35", "mFC-opto_36", "mFC-opto_37", "mFC-opto_38"],
    "2025-12-17": ["mFC-opto_31", "mFC-opto_32", "mFC-opto_34", 
                   "mFC-opto_27", "mFC-opto_28", "mFC-opto_29", "mFC-opto_30",],
}

DATE2SESSION_NUMBER = {
    "2025-12-14": 1,
    "2025-12-15": 1,
    "2025-12-16": 2,
    "2025-12-17": 2,
}

# %%  Maze measurements
OPEN_FIELD_MEASUREMENTS = {
    "width": 1.0,  # meters
    "height": 1.0,  # meters
}


# %% Functions

FILENAME2DATA_STRUCTURE = {
    "subject_IDs": SUBJECT_IDS,
    "date2subject_sessions": DATE2SUBJECT_SESSIONS,
    "date2session_number": DATE2SESSION_NUMBER,
    "open_field_measurements": OPEN_FIELD_MEASUREMENTS,
}


def save_experiment_info():
    """
    Saves experimental details as .json files, or a .htsv file in the case of subject_info_df
    in specificed experiment_info folder
    """
    for filename, data_structure in FILENAME2DATA_STRUCTURE.items():
        with open(EXPERIMENT_INFO_PATH / (filename + ".json"), "w") as outfile:
            outfile.write(json.dumps(data_structure, indent=4))
    SUBJECT_INFO_DF.to_csv(EXPERIMENT_INFO_PATH / "subject_info_df.htsv", sep="\t", index=False)
    return print(f"Experiment info saved to {EXPERIMENT_INFO_PATH}")
