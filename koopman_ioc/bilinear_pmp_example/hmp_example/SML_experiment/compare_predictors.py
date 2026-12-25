"""Run this file to compare open-loop dynamics under recorded TurtleBot3 inputs."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data50hz_trimmed"
OUTPUT = HERE / "prediction_results"
SHOW_FIGURES = True
HZ = 50  # Nominal logging rate in SML_experiment.py. CSVs have no timestamps.
STEPS = 4 * HZ
TEST = (26, 28, 39, 46)
MODELS = ("Bilinear EDMDc", "Linear EDMDc", "Unicycle")
STYLES = ("g-o", "b--s", "r:^")
COLUMNS = ["x_pos", "y_pos", "orientation", "u_linear", "u_angular"]


def load_trials():
    trials = {}
    for i in range(48):
        path = DATA / f"test{i}.csv"
        with path.open(encoding="utf-8-sig", newline="") as stream:
            if next(csv.reader(stream)) != COLUMNS:
                raise ValueError(f"Unexpected columns in {path}")
            d = np.loadtxt(stream, delimiter=",", max_rows=500, ndmin=2)
        minimum = STEPS + 1 if i in TEST else 2
        if len(d) < minimum or d.shape[1] != 5 or not np.isfinite(d).all():
            raise ValueError(f"Invalid or insufficient samples in {path}")
        trials[i] = d
    return trials


def lift(d):
    return np.column_stack((np.ones(len(d)), d[:, :3], np.cos(d[:, 2]), np.sin(d[:, 2])))


def features(z, u, bilinear):
    if bilinear:
        return np.hstack((z, z * u[:, :1], z * u[:, 1:]))
    return np.hstack((z, u))


def fit(trials):
    train = [d for i, d in trials.items() if i not in TEST]
    # Slice before stacking to avoid transitions between recordings.
    current = np.vstack([d[:-1] for d in train])
    target = lift(np.vstack([d[1:] for d in train]))
    print(len(current), "training transitions")
    z = lift(current)
    return [np.linalg.lstsq(features(z, current[:, 3:], b), target, rcond=None)[0]
            for b in (True, False)]


def rollout(d, weights):
    """Advance all valid starts together. Row k at step h predicts pose k+h."""
    bilinear = linear = lift(d)
    pose = d[:, :3]
    for h in range(1, STEPS + 1):
        u = d[h - 1:-1, 3:]
        bilinear = features(bilinear[:-1], u, True) @ weights[0]
        linear = features(linear[:-1], u, False) @ weights[1]
        v, w = u.T
        theta = pose[:-1, 2]
        pose = pose[:-1] + np.column_stack((v * np.cos(theta), v * np.sin(theta), w)) / HZ
        yield h, np.stack((bilinear[:, 1:4], linear[:, 1:4], pose))


def errors(prediction, measured):
    delta = prediction - measured[..., :3]
    angle = delta[..., 2]
    return np.stack((100 * np.linalg.norm(delta[..., :2], axis=-1),
                     np.degrees(np.arctan2(np.sin(angle), np.cos(angle)))), axis=-1)


def evaluate(trials, weights):
    paths = {}
    # Axes are horizon, trial (last is pooled), model, error component.
    squared = np.zeros((STEPS + 1, len(TEST) + 1, len(MODELS), 2))
    counts = np.zeros((STEPS + 1, len(TEST) + 1), dtype=int)
    disjoint = []
    for k, i in enumerate(TEST):
        d = trials[i]
        path = np.empty((len(MODELS), STEPS + 1, 3))
        path[:, 0] = d[0, :3]
        for h, predictions in rollout(d, weights):
            path[:, h] = predictions[:, 0]
            e = errors(predictions, d[h:])
            squared[h, k] = np.sum(e ** 2, axis=1)
            counts[h, k] = len(d) - h
            if h == 2 * HZ:
                disjoint.append(e[:, ::h])
        paths[i] = path

    squared[:, -1] = squared[:, :-1].sum(axis=1)
    counts[:, -1] = counts[:, :-1].sum(axis=1)
    rmse = np.zeros_like(squared)
    rmse[1:] = np.sqrt(squared[1:] / counts[1:, :, None, None])
    check = np.concatenate(disjoint, axis=1)
    return paths, counts, rmse, check


def write_metrics(counts, rmse, check):
    header = ["trial", "seconds", "predictor", "windows", "position_RMSE_cm",
              "wrapped_heading_RMSE_deg"]
    with (OUTPUT / "metrics.csv").open("w", newline="") as f, \
            (OUTPUT / "summary.csv").open("w", newline="") as summary:
        full = csv.writer(f)
        compact = csv.writer(summary)
        full.writerow(header)
        compact.writerow(header + ["windows_used"])
        print("Seconds  Model             Windows   Position (cm)   Heading (deg)")
        for h in range(1, STEPS + 1):
            for j, model in enumerate(MODELS):
                for k, trial in enumerate((*TEST, "pool")):
                    row = [trial, h / HZ, model, counts[h, k], *rmse[h, k, j]]
                    full.writerow(row)
                    if trial == "pool" and h in (HZ // 2, HZ, 2 * HZ, STEPS):
                        compact.writerow(row + ["all"])
                        print(f"{h/HZ:7g}  {model:17} {row[3]:6} {row[4]:15.3f} {row[5]:15.3f}")
        for model, e in zip(MODELS, check):
            compact.writerow(["pool", 2, model, len(e), *np.sqrt(np.mean(e**2, axis=0)),
                              "non-overlapping"])


def plot_models(ax, x, values):
    for name, style, y in zip(MODELS, STYLES, values):
        ax.plot(x, y, style, label=name, markevery=10, markersize=5)


def save(fig, name, legend_ax):
    for ax in fig.axes:
        ax.grid(True)
        ax.tick_params(labelsize=12)
        ax.xaxis.label.set_size(14)
        ax.yaxis.label.set_size(14)
    handles, labels = legend_ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    for ext in ("pdf", "png"):
        fig.savefig(OUTPUT / f"{name}.{ext}", dpi=300, bbox_inches="tight")


def figures(trials, paths, rmse):
    time = np.arange(STEPS + 1) / HZ
    fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    for k, ax in enumerate(axes):
        plot_models(ax, time, rmse[:, -1, :, k].T)
        ax.set(xlim=(0, time[-1]), ylabel=("Position RMSE (cm)", "Heading RMSE (°)")[k])
        ax.set_ylim(bottom=0)
    axes[-1].set_xlabel("Prediction horizon (s)")
    save(fig, "horizons", axes[0])

    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    for ax, i in zip(axes.flat, TEST):
        d = trials[i][:STEPS + 1, :2]
        ax.plot(*(100 * (d - d[0])).T, "k-x", label="Measured", markevery=7, zorder=4)
        for name, style, path in zip(MODELS, STYLES, paths[i]):
            ax.plot(*(100 * (path[:, :2] - d[0])).T, style, label=name,
                    markevery=10, markersize=5)
        ax.set_title(f"Trial {i}", fontsize=16)
        ax.set(xlabel="x displacement (cm)", ylabel="y displacement (cm)")
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_box_aspect(0.8)
    save(fig, "paths", axes.flat[0])

    i = max(TEST, key=lambda n: np.ptp(np.unwrap(trials[n][:STEPS + 1, 2])))
    print("Turning example from trial", i)
    d = trials[i][:STEPS + 1]
    fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    axes[0].step(time, d[:, 4], "k-", where="post")
    axes[0].set_ylabel("Yaw input (rad/s)")
    axes[1].plot(time, np.degrees(d[:, 2]), "k-x", label="Measured", markevery=7)
    plot_models(axes[1], time, np.degrees(paths[i][:, :, 2]))
    axes[1].set_ylabel("Heading (°)")
    plot_models(axes[2], time, errors(paths[i], d)[..., 0])
    axes[2].set(xlim=(0, time[-1]), xlabel="Time from start (s)", ylabel="Position error (cm)")
    axes[2].set_ylim(bottom=0)
    save(fig, "turn", axes[1])


def main():
    trials = load_trials()
    paths, counts, rmse, check = evaluate(trials, fit(trials))
    OUTPUT.mkdir(exist_ok=True)
    write_metrics(counts, rmse, check)
    figures(trials, paths, rmse)
    print("Saved figures and metrics to", OUTPUT)
    if SHOW_FIGURES and plt.get_backend().lower() != "agg":
        plt.show()


if __name__ == "__main__":
    main()
