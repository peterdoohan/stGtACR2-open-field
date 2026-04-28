"""
This script gets session information from pycontrol files using details manually specified in experiment_info folder.
Note: needs to be updated to deal with object vector sessions.

Author: @peterdoohan
"""

# %% Imports

# %% Global variables


# %% New Main functions


def get_session_info(session_dir):
    """ """
    session_info = {
        "subject_ID": session_dir.subject_ID,
        "condition": session_dir.condition,
        "sex": session_dir.sex,
        "session_type": session_dir.session_type,
        "date": session_dir.date.isoformat(),
        "session_number": session_dir.session_number,
        "big_maze_rig": session_dir.big_maze_rig,
    }
    return session_info
