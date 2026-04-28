"""
Quickly plot some open-field trajectories for visual inspection.
@peterdoohan
"""

# %% Imports
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from scipy.ndimage import gaussian_filter1d

# %% Global Variables

FRAME_RATE = 60  # Hz

# %% Functions


def plot_trial_trajectory(session, trial=1, window=(-10, 20), stim_color="royalblue", smooth_SD=0.2, ax=None):
    """ """
    # set up figure
    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(3, 3))
    for spine in ax.spines.values():
        spine.set_edgecolor("silver")
        spine.set_linewidth(4)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xticklabels([])
    ax.set_yticklabels([])

    # get data within window
    trajectories_df = session.trajectories_df.copy()
    trial_info_df = session.trial_info_df.copy()
    trial_info_df.columns = pd.MultiIndex.from_tuples([(t, "") for t in trial_info_df.columns])
    navigation_df = pd.concat([trajectories_df, trial_info_df], axis=1)
    times = navigation_df.time
    trials_df = session.trials_df.copy()
    trials_df.set_index("trial", inplace=True)
    trial_start_time = trials_df.loc[trial, ("time", "stim_start")]
    nearest_frame = np.argmin(np.abs(times - trial_start_time))
    frames_before = int(window[0] * FRAME_RATE)
    frames_after = int(window[1] * FRAME_RATE)
    window_df = navigation_df.loc[nearest_frame + frames_before : nearest_frame + frames_after + 1]
    # get trajectory info
    x = window_df.centroid_position.x.values
    y = window_df.centroid_position.y.values
    if smooth_SD:
        smooth_SD_frames = smooth_SD * FRAME_RATE
        x = gaussian_filter1d(x, smooth_SD_frames)
        y = gaussian_filter1d(y, smooth_SD_frames)
    stim_mask = window_df.stim_on.values

    # plotting
    ax.plot(x[stim_mask], y[stim_mask], color=stim_color, lw=6, alpha=0.75)
    ax.plot(x, y, color="black", lw=2)
