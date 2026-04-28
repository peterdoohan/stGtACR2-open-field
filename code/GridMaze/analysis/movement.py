"""
Lib for quantification of movement dynamics between groups (opto & control)
@peterdoohan
"""

# %% Imports
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from scipy.ndimage import gaussian_filter1d
from scipy.stats import ttest_ind
from pingouin import mixed_anova
from tabulate import tabulate


from GridMaze.analysis.core import get_sessions as gs

# %% Global Variables
from GridMaze.paths import RESULTS_PATH

FRAME_RATE = 60

MAX_STIM_DURATION = 30  # seconds


# %% look at average speed across stim on and stim off periods


def plot_average_speeds_summary(stim_speeds_df, stim_color="royalblue", print_stats=True, legend=True, ax=None):
    """ """
    # average over trials within subject
    df = stim_speeds_df.groupby(["subject_ID", "condition", "trial_phase"]).average_speed.mean().reset_index()
    y = "average_speed"
    # set up fig
    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(2, 3))
    conditions = ["control", "opto"]
    x_pos = {cond: i for i, cond in enumerate(conditions)}
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xticks([x_pos[c] for c in conditions])
    ax.set_xticklabels(conditions)
    ax.set_xlim(-0.4, len(conditions) - 0.6)
    ax.set_ylim(df[y].min() * 0.8, df[y].max() * 1.1)
    condition2color = {"control": "black", "opto": stim_color}

    # plot subject-level paired points
    for cond in conditions:
        cond_df = df[df["condition"] == cond]
        cond_df = cond_df.set_index(["subject_ID", "trial_phase"])[y].unstack()
        x_off = x_pos[cond] - 0.30
        x_on = x_pos[cond] + 0.30
        for subj, row in cond_df.iterrows():
            y_off = row["ISI"]
            y_on = row["stim"]
            ax.plot([x_off, x_on], [y_off, y_on], "-", color="lightgrey", lw=1.5, alpha=0.8)

    # plot cross subject mean ± SEM
    sns.pointplot(
        data=df,
        x="condition",
        order=conditions,
        y=y,
        hue="trial_phase",
        dodge=0.3,
        linestyle="none",
        errorbar="se",
        palette=[condition2color[c] for c in conditions],
        ax=ax,
    )
    if legend:
        sns.move_legend(
            ax,
            "lower center",
            ncol=2,
            title="trial phase",
            frameon=True,
            fontsize="x-small",
        )
    else:
        ax.get_legend().remove()
    ax.set_xlabel("group")
    ax.set_ylabel(y)
    ax.set_ylim(bottom=0)
    if print_stats:
        stats_df = mixed_anova(
            dv=y,
            within="trial_phase",
            between="condition",
            subject="subject_ID",
            data=df,
        )
        # extract and display relevant stats
        cond = stats_df.loc[stats_df["Source"] == "condition"].iloc[0]
        stim = stats_df.loc[stats_df["Source"] == "trial_phase"].iloc[0]
        inter = stats_df.loc[stats_df["Source"] == "Interaction"].iloc[0]
        textstr = (
            f"Group: p={cond['p-unc']:.3f}\n" f"Stim  : p={stim['p-unc']:.3f}\n" f"Int     : p={inter['p-unc']:.3f}\n"
        )
        ax.text(
            0.05,
            0.80,
            textstr,
            transform=ax.transAxes,
            fontsize=8,
        )
        print(f"Mixed ANOVA: {y}")
        print(tabulate(stats_df, headers="keys", tablefmt="psql", showindex=False))
    return


def get_stim_speeds_df(
    sessions=None,
    verbose=False,
):
    """ """
    if sessions is None:
        # load all stim sessions
        if verbose:
            print("Loading all stim sessions...")
        sessions = gs.get_open_field_sessions(
            subject_IDs="all",
            conditions="all",
            with_data="all",
            must_have_data=True,
            verbose=True,
        )
    dfs = []
    for session in sessions:
        if verbose:
            print(session.name)
        _df = get_session_stim_speeds_df(session)
        dfs.append(_df)
    stim_speeds_df = pd.concat(dfs, ignore_index=True)
    return stim_speeds_df


def get_session_stim_speeds_df(session):
    """ """
    navigation_df = get_navigation_df(session)
    trials = navigation_df.trial.dropna().unique()
    results = []
    for t in trials:
        trial_df = navigation_df[navigation_df.trial == t]
        for trial_phase in ["stim", "ISI"]:
            tp_df = trial_df[trial_df.trial_phase == trial_phase]
            speeds = tp_df.speed.values
            results.append(
                {
                    "trial": t,
                    "trial_phase": trial_phase,
                    "average_speed": np.mean(speeds),
                }
            )
    df = pd.DataFrame(results)
    df["subject_ID"] = session.subject_ID
    df["condition"] = session.condition
    df["session_number"] = session.session_number
    df["session_name"] = session.name
    return df


# %% distance travelled summary


def plot_distance_travelled_summary(distance_traveled_df, stim_color="royalblue", print_stats=True, axes=None):
    """ """
    # set up figure
    if axes is None:
        f, axes = plt.subplots(1, 2, figsize=(3, 2))
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)

    # plot subject averages across conditions
    df = distance_traveled_df.copy()
    ys = ["total_distance", "average_speed"]
    subj_avg = df.groupby(["subject_ID", "condition"])[ys].mean().reset_index()

    for ax, y in zip(axes, ys):
        sns.stripplot(
            data=subj_avg,
            y=y,
            hue="condition",
            palette=[stim_color, "black"],
            alpha=0.25,
            dodge=0.01,
            ax=ax,
            legend=False,
        )
        # plot subject mean & sem
        sns.pointplot(
            data=subj_avg,
            y=y,
            hue="condition",
            palette=[stim_color, "black"],
            errorbar="se",
            dodge=0.4,
            ax=ax,
            legend=False,
        )
        ax.set_ylim(bottom=0)
    if print_stats:
        for y in ys:
            opto_data = subj_avg[subj_avg.condition == "opto"][y]
            control_data = subj_avg[subj_avg.condition == "control"][y]
            t_stat, p_val = ttest_ind(opto_data, control_data)
            print(f"{y}: t={t_stat:.2f}, p={p_val:.4f}")


def get_distance_traveled_df(
    smooth_SD=0.1,
    sessions=None,
    verbose=False,
):
    """ """
    if sessions is None:
        # load all stim sessions
        if verbose:
            print("Loading all stim sessions...")
        sessions = gs.get_open_field_sessions(
            subject_IDs="all",
            conditions="all",
            with_data="all",
            must_have_data=True,
            verbose=True,
        )
    dfs = []
    for session in sessions:
        if verbose:
            print(session.name)
        _df = get_session_distance_traveled_df(
            session,
            smooth_SD=smooth_SD,
        )
        dfs.append(_df)
    distance_traveled_df = pd.concat(dfs, ignore_index=True)
    return distance_traveled_df


def get_session_distance_traveled_df(session, smooth_SD=0.1):
    """ """
    # load data
    navigation_df = get_navigation_df(session, smooth_SD=smooth_SD)
    times = navigation_df.time
    trials_df = session.trials_df.copy()
    trials_df.set_index("trial", inplace=True)

    results = []
    for trial in trials_df.index:
        stim_on_time = trials_df.loc[trial, ("time", "stim_start")]
        stim_off_time = trials_df.loc[trial, ("time", "stim_end")]
        stim_duration = stim_off_time - stim_on_time
        stim_on_frame = (times - stim_on_time).abs().argmin()
        stim_off_frame = (times - stim_off_time).abs().argmin()
        if not stim_on_frame in navigation_df.index or not stim_off_frame in navigation_df.index:
            continue  # skip if frames not in navigation df
        trial_df = navigation_df.loc[stim_on_frame:stim_off_frame, :]
        X = trial_df.centroid_position.x.values
        Y = trial_df.centroid_position.y.values
        if smooth_SD:
            X = gaussian_filter1d(X, sigma=smooth_SD * FRAME_RATE)
            Y = gaussian_filter1d(Y, sigma=smooth_SD * FRAME_RATE)
        distances = np.sqrt(np.diff(X) ** 2 + np.diff(Y) ** 2)
        total_distance = np.sum(distances)
        av_speed = total_distance / stim_duration
        results.append(
            {
                "trial": trial,
                "stim_duration": stim_duration,
                "total_distance": total_distance,
                "average_speed": av_speed,
            }
        )
    df = pd.DataFrame(results)
    df["subject_ID"] = session.subject_ID
    df["condition"] = session.condition
    df["session_number"] = session.session_number
    df["session_name"] = session.name
    return df


# %% Stim-aligned speeds functions


def test(sessions):
    stim_on_df = get_aligned_speeds_df(aligned_to="stim_on", window=(-5, 5), smooth_SD=0.25, sessions=sessions)
    stim_off_df = get_aligned_speeds_df(aligned_to="stim_off", window=(-5, 5), smooth_SD=0.25, sessions=sessions)
    plot_stim_aligned_speeds_summary(stim_on_df, stim_off_df)
    return stim_on_df, stim_off_df


def plot_stim_aligned_speeds_summary(stim_on_df, stim_off_df, axes=None):
    """ """
    # set up figure
    if axes is None:
        f, axes = plt.subplots(1, 2, figsize=(4, 2), sharey=True)
    axes[0].spines[["top", "right"]].set_visible(False)
    axes[1].spines[["top", "right", "left"]].set_visible(False)
    axes[0].set_ylabel("Speed (m/s)")
    for ax in axes:
        ax.axvline(0, color="k", linestyle="--", alpha=0.5)

    # plot speed profiles
    for df, ax, label in zip([stim_on_df, stim_off_df], axes, ["stim on", "stim off"]):
        # get mean and sem across subjects in each condition
        subject_grouped = df.groupby(["subject_ID", "condition"]).speed.mean().speed.groupby(level=1)
        mean = subject_grouped.mean()
        sem = subject_grouped.sem()
        times = mean.columns.values.astype(float)
        for condition, color in zip(["control", "opto"], ["grey", "royalblue"]):
            _mean = mean.loc[condition].values.astype(float)
            _sem = sem.loc[condition].values.astype(float)
            ax.plot(times, _mean, label=condition, color=color)
            ax.fill_between(
                times,
                _mean - _sem,
                _mean + _sem,
                color=color,
                alpha=0.25,
            )
        ax.set_xlabel(label)
    axes[0].legend(fontsize="small")


def get_aligned_speeds_df(
    aligned_to="stim_on",
    window=(-5, 5),
    smooth_SD=0.2,
    sessions=None,
    verbose=False,
):
    """ """
    if sessions is None:
        # load all stim sessions
        if verbose:
            print("Loading all stim sessions...")
        sessions = gs.get_open_field_sessions(
            subject_IDs="all",
            conditions="all",
            with_data="all",
            must_have_data=True,
            verbose=True,
        )
    # calc excess steps & other metrics for each session
    dfs = []
    for session in sessions:
        if verbose:
            print(session.name)
        _df = get_session_aligned_speeds_df(
            session,
            aligned_to=aligned_to,
            window=window,
            smooth_SD=smooth_SD,
        )
        dfs.append(_df)
    speeds_df = pd.concat(dfs, ignore_index=True)
    return speeds_df


def get_session_aligned_speeds_df(
    session,
    aligned_to="stim_on",
    window=(-1, 8),
    smooth_SD=0.15,
):
    assert aligned_to in ["stim_on", "stim_off"], "aligned_to must be 'stim_on' or 'stim_off'"
    # load data
    navigation_df = get_navigation_df(session)
    times = navigation_df.time
    trials_df = session.trials_df.copy()
    trials_df.set_index("trial", inplace=True)

    # define window in frames
    frames_before = int(abs(window[0]) * FRAME_RATE)
    frames_after = int(abs(window[1]) * FRAME_RATE)

    total_frames = frames_before + frames_after + 1
    S = np.zeros((len(trials_df), total_frames))
    for i, trial in enumerate(trials_df.index):
        # get nearest frame to align speed
        if aligned_to == "stim_on":
            align_time = trials_df.loc[trial, ("time", "stim_start")]
        else:
            align_time = trials_df.loc[trial, ("time", "stim_end")]
        align_frame = (times - align_time).abs().argmin()
        speeds = navigation_df.loc[align_frame - frames_before : align_frame + frames_after, "speed"].values
        if len(speeds) < total_frames:
            # pad with nans if at start or end of session
            speeds = np.pad(
                speeds,
                (0, total_frames - len(speeds)),
                mode="constant",
                constant_values=np.nan,
            )
        S[i, :] = speeds

    # smooth speed
    if smooth_SD:
        S = gaussian_filter1d(S, sigma=smooth_SD * FRAME_RATE, axis=1)

    # output as df
    aligned_times = np.linspace(window[0], window[1], frames_before + frames_after + 1)
    df = pd.DataFrame(columns=pd.MultiIndex.from_product([["speed"], aligned_times]), data=S)
    df[("subject_ID", "")] = session.subject_ID
    df[("condition", "")] = session.condition
    df[("session_number", "")] = session.session_number
    df[("session_name", "")] = session.name

    return df


# %%


def get_navigation_df(session, smooth_SD=0.1):
    trajectories_df = session.trajectories_df.copy()
    trial_info_df = session.trial_info_df.copy()
    trial_info_df.columns = pd.MultiIndex.from_tuples([(t, "") for t in trial_info_df.columns])
    navigation_df = pd.concat([trajectories_df, trial_info_df], axis=1)
    # calculate speed
    X = navigation_df.centroid_position.x.values
    Y = navigation_df.centroid_position.y.values
    if smooth_SD:
        X = gaussian_filter1d(X, sigma=smooth_SD * FRAME_RATE)
        Y = gaussian_filter1d(Y, sigma=smooth_SD * FRAME_RATE)
    distances = np.sqrt(np.diff(X) ** 2 + np.diff(Y) ** 2)
    speeds = np.concatenate(([distances[0] * FRAME_RATE], distances * FRAME_RATE))  # prepend 0 for first frame
    navigation_df[("speed", "")] = speeds
    return navigation_df
