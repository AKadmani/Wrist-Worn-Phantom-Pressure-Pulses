#!/usr/bin/env python3
from __future__ import annotations

import glob
from pathlib import Path
from typing import List, Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import colors as mcolors


def _wrapdeg(x):
    """Wrap degrees to (-180, 180]."""
    return ((np.asarray(x, float) + 180.0) % 360.0) - 180.0


def _arc_width_deg(lo: float, hi: float) -> float:
    """Shortest arc length from lo to hi on [0,360). Handles NaNs."""
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return np.nan
    return float((hi - lo) % 360.0)


def rayleigh_test_deg(angles_deg: np.ndarray):
    """
    Rayleigh test of non-uniformity for circular data in degrees.
    Returns dict with n, R, z, p (approx), mean_deg.
    """
    a = np.deg2rad(np.asarray(angles_deg, float) % 360.0)
    a = a[np.isfinite(a)]
    n = a.size
    if n < 3:
        return dict(n=n, R=np.nan, z=np.nan, p=np.nan, mean_deg=np.nan)

    C = np.sum(np.cos(a));
    S = np.sum(np.sin(a))
    R = np.hypot(C, S) / n
    z = n * (R ** 2)

    # Best & Fisher small-sample correction (approx)
    # p ≈ exp(-z) * [1 + (2z - z**2) / (4n) - (24*z - 132*z**2 + 76*z**3 - 9*z**4) / (288*n**2)]
    p = np.exp(-z) * (1.0 + (2.0 * z - z ** 2) / (4.0 * n) \
                      - (24.0 * z - 132.0 * z ** 2 + 76.0 * z ** 3 - 9.0 * z ** 4) / (288.0 * n ** 2))

    mean_deg = (np.degrees(np.arctan2(S, C)) + 360.0) % 360.0
    return dict(n=int(n), R=float(R), z=float(z), p=float(p), mean_deg=float(mean_deg))


def circular_mean_ci_deg(angles_deg: np.ndarray, alpha=0.05, n_boot=4000, rng=None):
    """
    Nonparametric bootstrap CI for the circular mean direction (deg), no target.
    Returns (mu_deg, lo_deg, hi_deg) where [lo,hi] is the shortest (1-alpha) arc.
    """
    a = np.asarray(angles_deg, float)
    a = a[np.isfinite(a)]
    if a.size < 3:
        if a.size == 0:
            return np.nan, np.nan, np.nan
        # point estimate only
        a_rad = np.deg2rad(a % 360.0)
        C = np.nanmean(np.cos(a_rad));
        S = np.nanmean(np.sin(a_rad))
        mu = (np.degrees(np.arctan2(S, C)) + 360.0) % 360.0
        return float(mu), np.nan, np.nan

    if rng is None:
        rng = np.random.default_rng()

    # Bootstrap circular mean directions
    a_rad = np.deg2rad(a % 360.0)
    N = len(a)
    idx = rng.integers(0, N, size=(n_boot, N))
    boot_mu = np.degrees(np.arctan2(np.sin(a_rad)[idx].mean(1),
                                    np.cos(a_rad)[idx].mean(1))) % 360.0
    boot_mu.sort()

    # Find the shortest arc covering (1 - alpha) of the bootstrap means
    Nboot = len(boot_mu)
    m = int(np.floor((1.0 - alpha) * Nboot))
    # ensure 1 <= m <= Nboot-1
    m = max(1, min(m, Nboot - 1))

    x = np.r_[boot_mu, boot_mu + 360.0]  # length 2N
    # compute spans for windows starting at 0..Nboot-1
    starts = np.arange(Nboot, dtype=int)
    spans = x[starts + m] - x[starts]  # shape (Nboot,)
    j = int(np.argmin(spans))
    lo = float(x[j] % 360.0)
    hi = float(x[j + m] % 360.0)

    # Point estimate from original data
    C = np.nanmean(np.cos(a_rad));
    S = np.nanmean(np.sin(a_rad))
    mu = (np.degrees(np.arctan2(S, C)) + 360.0) % 360.0

    return float(mu), lo, hi


# ------------------------------ constants ------------------------------

# Orientation: 0° at East, increase clockwise (R=0, B=90, L=180, T=270)
CARDINAL_ANGLE = {"R": 0.0, "B": 90.0, "L": 180.0, "T": 270.0}
LEVEL_W = {"W": 0.5, "S": 1.0}
CARDINAL_START_ANGLE = {"T": 270.0, "R": 0.0, "B": 90.0, "L": 180.0}


# ------------------------------ helpers: labels, angles, palettes ------------------------------
def _parse_label_to_dict(lab: str) -> dict:
    d = {}
    if lab is None or str(lab).strip() == "":
        return d
    txt = str(lab).replace(",", " ").split()
    i = 0
    while i < len(txt):
        tok = txt[i]
        if tok.upper() in ("T", "R", "B", "L"):
            # case-encoded single letter
            if len(tok) == 1 and (i + 1 >= len(txt) or txt[i + 1].upper() in ("T", "R", "B", "L")):
                d[tok.upper()] = "S" if tok.isupper() else "W"
                i += 1
            else:
                lev = txt[i + 1] if (i + 1) < len(txt) else "S"
                d[tok.upper()] = "S" if str(lev).upper().startswith("S") else "W"
                i += 2
        else:
            i += 1
    return d


def _avg_strength(lab: str) -> float:
    """Mean of strengths in label: S=1.0, W=0.5. Returns 1.0 if unparsable/empty."""
    d = _parse_label_to_dict(lab)
    if not d:
        return 1.0
    vals = [(1.0 if v == "S" else 0.5) for v in d.values()]
    return float(np.mean(vals))


def pretty_cue_label(lab: str) -> str:
    """Map 'T S'->'T', 'T W'->'t', keep commas for combos."""
    m = {("T", "S"): "T", ("T", "W"): "t",
         ("B", "S"): "B", ("B", "W"): "b",
         ("L", "S"): "L", ("L", "W"): "l",
         ("R", "S"): "R", ("R", "W"): "r"}
    parts = [p.strip() for p in str(lab).split(",") if p.strip()]
    out = []
    for p in parts:
        tok = p.split()
        out.append(m.get(tuple(tok[:2]), p))
    return ", ".join(out)


def cue_angle_from_label(cue_label: str) -> float:
    """Resultant direction of a cue label (e.g., 'T S, L W')."""
    parts = [p.strip() for p in str(cue_label).split(",") if p.strip()]
    vec = 0 + 0j
    for p in parts:
        loc, lev = p.split()
        vec += LEVEL_W[lev] * np.exp(1j * np.deg2rad(CARDINAL_ANGLE[loc]))
    if vec == 0:
        return np.nan
    return (np.degrees(np.angle(vec)) + 360.0) % 360.0


def cuewheel_cmap():
    # 0°=green, 90°=yellow, 180°=red, 270°=blue, wrap to green
    anchors_deg = np.array([0, 90, 180, 270, 360], float)
    anchors_col = ["#00A650", "#FFD400", "#E31B23", "#0066FF", "#00A650"]
    return mcolors.LinearSegmentedColormap.from_list(
        "cuewheel", list(zip(anchors_deg / 360.0, anchors_col))
    )


def build_cue_palette(labels):
    cmap = cuewheel_cmap()
    pal = {}
    for lab in labels:
        ang = cue_angle_from_label(lab)
        pal[lab] = cmap((ang % 360.0) / 360.0) if np.isfinite(ang) else (0.5, 0.5, 0.5, 1.0)
    return pal


def _strength_weight(part: str) -> float:
    try:
        _, lev = part.split()
        return 1.0 if lev == "S" else 0.5
    except Exception:
        return 0.75


def order_cues_for_grid(cues: List[str], start: str = "T") -> List[str]:
    """Order by hue starting at cardinal 'start'. Within hue, stronger totals first."""
    base = CARDINAL_START_ANGLE.get(start, 270.0)
    keyed = []
    for lab in cues:
        ang = cue_angle_from_label(lab)
        if not np.isfinite(ang):
            ang = 0.0
        hue_key = (ang - base) % 360.0
        parts = [p.strip() for p in str(lab).split(",") if p.strip()]
        total_w = sum(_strength_weight(p) for p in parts)
        keyed.append((hue_key, -total_w, lab))
    keyed.sort()
    return [lab for _, __, lab in keyed]


def _snake_index(idx: int, ncols: int, row: int) -> int:
    """Snake layout column index within a grid."""
    col = idx % ncols
    return (ncols - 1 - col) if (row % 2 == 1) else col


# ------------------------------ IO + preparation ------------------------------

def load_task1_files(data_root: Path):
    pattern = str(data_root / "User Study Data" / "P*" / "task1" / "*.csv")
    return glob.glob(pattern)


def prepare_df(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()

    if "skipped" in d.columns:
        d = d[d["skipped"] == 0]
    if "mode" in d.columns and d["mode"].nunique() > 1:
        d = d[d["mode"] != "training"]

    # Derive cue_label if missing from one-hots
    if "cue_label" not in d.columns or d["cue_label"].isna().all():
        cue_cols = [c for c in ["cue_T", "cue_L", "cue_R", "cue_B"] if c in d.columns]
        if cue_cols:
            idx_to_lab = ["T", "L", "R", "B"]
            d["cue_label"] = d.apply(
                lambda r: idx_to_lab[int(np.argmax(r[cue_cols].to_numpy(dtype=float)))],
                axis=1
            )

    if "selected_angle_deg" in d.columns:
        d["angle_deg"] = d["selected_angle_deg"].astype(float) % 360.0
    if "selected_strength" in d.columns:
        d["strength"] = d["selected_strength"].astype(float)
    if "response_time_ms" in d.columns:
        d["rt_ms"] = d["response_time_ms"].astype(float)
    elif "rt_sec" in d.columns:
        d["rt_ms"] = d["rt_sec"].astype(float) * 1000.0

    keep = [c for c in [
        "participant_id", "cue_id", "cue_label", "block_idx", "trial_idx",
        "angle_deg", "strength", "rt_ms", "timestamp_iso", "session_id"
    ] if c in d.columns]
    return d[keep]


# ------------------------------ circular stats ------------------------------

def circ_stats_deg(angles_deg: np.ndarray):
    a = np.deg2rad(angles_deg % 360.0)
    C = np.nanmean(np.cos(a))
    S = np.nanmean(np.sin(a))
    R = np.hypot(C, S)
    mean = np.degrees(np.arctan2(S, C)) % 360.0
    circ_var = 1.0 - R
    circ_std = np.degrees(np.sqrt(np.maximum(0.0, -2.0 * np.log(np.clip(R, 1e-12, 1.0)))))
    return mean, R, circ_var, circ_std


# ------------------------------ summaries ------------------------------

def summarize_participant_cue(df: pd.DataFrame) -> pd.DataFrame:
    grp = df.groupby(["participant_id", "cue_id", "cue_label"], dropna=False)
    rows = []
    for (pid, cid, clab), d in grp:
        ang = d["angle_deg"].to_numpy(dtype=float) if "angle_deg" in d else np.array([])
        mean_a, R, circ_var, circ_std = circ_stats_deg(ang) if ang.size else (np.nan, np.nan, np.nan, np.nan)
        rows.append({
            "participant_id": pid, "cue_id": cid, "cue_label": clab,
            "n_trials": len(d),
            "angle_mean_deg": mean_a, "angle_resultant_R": R,
            "angle_circ_var": circ_var, "angle_circ_std_deg": circ_std,
            "strength_mean": d["strength"].mean() if "strength" in d else np.nan,
            "strength_std": d["strength"].std(ddof=1) if "strength" in d else np.nan,
            "rt_ms_median": d["rt_ms"].median() if "rt_ms" in d else np.nan,
            "rt_ms_mean": d["rt_ms"].mean() if "rt_ms" in d else np.nan,
            "rt_ms_std": d["rt_ms"].std(ddof=1) if "rt_ms" in d else np.nan,
        })
    return pd.DataFrame(rows)


def aggregate_cue(full_df: pd.DataFrame) -> pd.DataFrame:
    grp = full_df.groupby(["cue_id", "cue_label"], dropna=False)
    rows = []
    for (cid, clab), d in grp:
        ang = d["angle_deg"].to_numpy(dtype=float) if "angle_deg" in d else np.array([])
        mean_a, R, circ_var, circ_std = circ_stats_deg(ang) if ang.size else (np.nan, np.nan, np.nan, np.nan)
        rows.append({
            "cue_id": cid, "cue_label": clab,
            "total_trials": len(d),
            "angle_mean_deg": mean_a, "angle_resultant_R": R,
            "angle_circ_var": circ_var, "angle_circ_std_deg": circ_std,
            "strength_mean": d["strength"].mean() if "strength" in d else np.nan,
            "strength_std": d["strength"].std(ddof=1) if "strength" in d else np.nan,
            "rt_ms_median": d["rt_ms"].median() if "rt_ms" in d else np.nan,
            "rt_ms_mean": d["rt_ms"].mean() if "rt_ms" in d else np.nan,
            "rt_ms_std": d["rt_ms"].std(ddof=1) if "rt_ms" in d else np.nan,
        })
    return pd.DataFrame(rows)


def add_rayleigh_and_ci_task1(full_df: pd.DataFrame) -> pd.DataFrame:
    d = full_df.dropna(subset=["cue_label", "angle_deg"]).copy()
    rows = []
    for (cid, clab), g in d.groupby(["cue_id", "cue_label"], dropna=False):
        ang = g["angle_deg"].to_numpy(float)
        ray = rayleigh_test_deg(ang)  # no target
        mu, lo, hi = circular_mean_ci_deg(ang, 0.05, 4000)
        rows.append({
            "cue_id": cid,
            "cue_label": clab,
            "n_trials": int(np.isfinite(ang).sum()),
            "rayleigh_R": ray["R"],
            "rayleigh_z": ray["z"],
            "rayleigh_p": ray["p"],
            "mean_angle_deg": mu,
            "mean_ci_lo_deg": lo,
            "mean_ci_hi_deg": hi,
            "ci_width_deg": _arc_width_deg(lo, hi),  # <— NEW
        })

    return pd.DataFrame(rows)


# ------------------------------ plots: polar grids and means -----------------------------
def plot_participant_grid(full_df: pd.DataFrame, outpath: str, nrows=5, ncols=4, rmax=1.0):
    pids = sorted(full_df["participant_id"].dropna().unique())
    palette = build_cue_palette(sorted(full_df["cue_label"].dropna().unique().tolist()))

    fig, axes = plt.subplots(
        nrows, ncols, subplot_kw={"projection": "polar"},
        figsize=(3 * ncols, 3 * nrows), constrained_layout=True
    )
    axes = np.asarray(axes).ravel()

    for ax_i, pid in enumerate(pids[:nrows * ncols]):
        ax = axes[ax_i]
        sub = full_df[full_df["participant_id"] == pid]
        if sub.empty:
            ax.set_visible(False)
            continue

        theta = np.deg2rad(sub["angle_deg"].to_numpy() % 360.0)
        r = sub["strength"].to_numpy(float)
        cols = [palette.get(lab, (0.5, 0.5, 0.5, 0.6)) for lab in sub["cue_label"]]

        ax.set_theta_zero_location("E")
        ax.set_theta_direction(-1)
        ax.set_rmin(0.0)
        ax.set_rmax(rmax)
        ax.set_ylim(0.0, rmax)
        ax.set_autoscale_on(False)

        for th, rr, c in zip(theta, r, cols):
            if not np.isfinite(rr):
                continue
            ax.plot([th, th], [0.0, rr], linewidth=0.8, alpha=0.7, color=c)
            ax.plot([th], [rr], marker="o", markersize=2.5, alpha=0.9, color=c)

        ax.set_title(f"{pid} (n={len(sub)})", fontsize=10)

    for ax in axes[len(pids):]:
        ax.set_visible(False)

    # r-ticks on all; labels only on the first visible axis
    first_ax = next((ax for ax in axes if ax.get_visible()), None)
    for ax in axes:
        if ax.get_visible():
            ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    if first_ax is not None:
        first_ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"])
        first_ax.set_rlabel_position(30)
        for ax in axes:
            if ax is not first_ax and ax.get_visible():
                ax.set_yticklabels([])
                ax.tick_params(axis="y", length=0)

    fig.suptitle("Task 1: angle–strength per participant (color = cue)", fontsize=12)
    fig.savefig(outpath, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_participant_percue_means_grid(full_df: pd.DataFrame, outpath: str,
                                       nrows=5, ncols=4, min_n=1):
    pids = sorted(full_df["participant_id"].dropna().unique().tolist())
    cues = sorted(full_df["cue_label"].dropna().unique().tolist())
    palette = build_cue_palette(cues)

    fig, axes = plt.subplots(nrows, ncols, subplot_kw={"projection": "polar"},
                             figsize=(3 * ncols, 3 * nrows))
    axes = np.asarray(axes).ravel()
    visible_axes = []  # (ax_idx, pid)

    for ax_i, pid in enumerate(pids[:nrows * ncols]):
        ax = axes[ax_i]
        subP = full_df[full_df["participant_id"] == pid]
        if subP.empty:
            ax.set_visible(False)
            continue

        visible_axes.append((ax_i, pid))

        ax.set_theta_zero_location("E")
        ax.set_theta_direction(-1)
        ax.set_rmin(0.0);
        ax.set_rmax(1.0);
        ax.set_ylim(0.0, 1.0)
        ax.set_autoscale_on(False)

        for lab in cues:
            sub = subP[subP["cue_label"] == lab]
            if len(sub) < min_n:
                continue
            theta = np.deg2rad(np.nanmean(sub["angle_deg"].to_numpy() % 360.0))
            r = float(np.nanmean(sub["strength"].to_numpy(float)))
            if not np.isfinite(theta) or not np.isfinite(r):
                continue
            col = palette.get(lab, (0.5, 0.5, 0.5, 1))
            ax.plot([theta, theta], [0.0, r], linewidth=2, color=col)
            ax.plot([theta], [r], marker="o", markersize=3, color=col)

        ax.set_title(f"{pid}", fontsize=9)

        # hide unused axes
        for ax in axes[len(pids):]:
            ax.set_visible(False)

        # collect visible axes + keep their (ax_idx, pid) mapping
        vis_axes = [axes[i] for (i, _) in visible_axes]
        if not vis_axes:
            fig.savefig(outpath, dpi=200, bbox_inches="tight")
            plt.close(fig)
            return

        # radial ticks on ALL visible axes
        for ax in vis_axes:
            ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
            ax.tick_params(axis="y", length=3)

        # radial tick LABELS only on the FIRST visible axis
        vis_axes[0].set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"])
        vis_axes[0].set_rlabel_position(30)

        # clear radial tick labels on the rest
        for ax in vis_axes[1:]:
            ax.set_yticklabels([])

        # ray TEXT labels only on the SECOND visible subplot (black)
        if len(visible_axes) >= 2:
            second_idx, second_pid = visible_axes[1]
            second_ax = axes[second_idx]
            subP2 = full_df[full_df["participant_id"] == second_pid]
            for lab in cues:
                sub = subP2[subP2["cue_label"] == lab]
                if len(sub) < min_n:
                    continue
                theta = np.deg2rad(np.nanmean(sub["angle_deg"].to_numpy() % 360.0))
                r = float(np.nanmean(sub["strength"].to_numpy(float)))
                if not np.isfinite(theta) or not np.isfinite(r):
                    continue
                second_ax.text(theta, min(1.0, r + 0.05),
                               pretty_cue_label(lab),
                               ha="center", va="bottom", fontsize=7, color="black")

    fig.suptitle("Task 1: per-cue mean (angle+strength) per participant", fontsize=12)
    fig.tight_layout()
    fig.savefig(outpath, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_rose_grid_by_cue(full_df: pd.DataFrame,
                          cues: List[str],
                          outpath: Path,
                          nrows: int = 5,
                          ncols: int = 4,
                          bins: int = 24,
                          normalize: bool = False) -> None:
    cues_ord = order_cues_for_grid(cues, start="T")
    palette = build_cue_palette(cues_ord)

    # precompute histograms
    histos: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    stats: Dict[str, Tuple[float, int]] = {}
    scale_max = 1.0

    for lab in cues_ord:
        sub = full_df[full_df["cue_label"] == lab]
        theta = np.deg2rad(sub["angle_deg"].to_numpy(dtype=float) % 360.0) if not sub.empty else np.array([])
        counts, edges = np.histogram(theta, bins=bins, range=(0.0, 2.0 * np.pi))
        if normalize:
            denom = float(counts.sum())
            counts = counts / (denom if denom > 0.0 else 1.0)
        histos[lab] = (counts, edges)
        scale_max = max(scale_max, float(counts.max()) if counts.size else 0.0)

        if theta.size > 0:
            C = np.nanmean(np.cos(theta));
            S = np.nanmean(np.sin(theta))
            R = float(np.hypot(C, S));
            n = int(theta.size)
        else:
            R, n = 0.0, 0
        stats[lab] = (R, n)

    fig, axes = plt.subplots(nrows, ncols, subplot_kw={"projection": "polar"},
                             figsize=(3 * ncols, 3 * nrows))
    total_cells = nrows * ncols
    used = min(len(cues_ord), total_cells)

    for i in range(used):
        row, col = divmod(i, ncols)
        ax = axes[row, col]
        lab = cues_ord[i]
        counts, edges = histos[lab]
        widths = np.diff(edges)
        centers = edges[:-1] + widths / 2.0

        ax.set_theta_zero_location("E")
        ax.set_theta_direction(-1)
        ax.set_rmin(0.0)
        ax.set_autoscale_on = True
        ax.set_yticklabels([])

        ax.bar(centers, counts, width=widths, align="center",
               color=palette.get(lab, (0.5, 0.5, 0.5, 1)), alpha=0.9)

        R, n = stats[lab]
        ax.set_title(f"{pretty_cue_label(lab)} (n={n}, R={R:.2f})", fontsize=9)

    for j in range(used, total_cells):
        row, col = divmod(j, ncols)
        axes[row, col].set_visible(False)

    fig.suptitle("Rose histograms by cue", fontsize=12)
    fig.tight_layout()
    fig.savefig(outpath, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_ray_scatter_grid_by_cue(full_df: pd.DataFrame, cues: List[str], outpath: Path, nrows=5, ncols=4):
    cues_ord = order_cues_for_grid(cues, start="T")
    palette = build_cue_palette(cues_ord)

    fig, axes = plt.subplots(
        nrows, ncols, subplot_kw={"projection": "polar"},
        figsize=(3 * ncols, 3 * nrows), constrained_layout=True
    )

    max_cells = nrows * ncols
    for i in range(min(len(cues_ord), max_cells)):
        row, col = divmod(i, ncols)
        ax = axes[row, col]
        lab = cues_ord[i]
        sub = full_df[full_df["cue_label"] == lab]
        if sub.empty:
            ax.set_visible(False)
            continue

        theta = np.deg2rad(sub["angle_deg"].to_numpy() % 360.0)
        r = sub["strength"].to_numpy(float)
        if np.nanmax(r) > 1.0:
            r = r / 100.0
        c = palette.get(lab, (0.5, 0.5, 0.5, 1))

        ax.set_theta_zero_location("E")
        ax.set_theta_direction(-1)
        ax.set_rmin(0.0)
        ax.set_rmax(1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_autoscale_on(False)

        for th, rr in zip(theta, r):
            if not np.isfinite(rr):
                continue
            ax.plot([th, th], [0.0, rr], linewidth=0.8, alpha=0.7, color=c)
            ax.plot([th], [rr], marker="o", markersize=2.5, alpha=0.9, color=c)

        ax.set_title(pretty_cue_label(lab), fontsize=9)

    # hide unused cells
    total = min(len(cues_ord), max_cells)
    for j in range(total, max_cells):
        row, col = divmod(j, ncols)
        axes[row, col].set_visible(False)

    # r-ticks on all visible axes; labels only on the first visible one
    ax_list = np.asarray(axes).ravel().tolist()
    visible_axes = [ax for ax in ax_list if ax.get_visible()]
    for ax in visible_axes:
        ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    if visible_axes:
        first = visible_axes[0]
        first.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"])
        first.set_rlabel_position(45)
        for ax in visible_axes[1:]:
            ax.set_yticklabels([])
            ax.tick_params(axis="y", length=0)

    fig.suptitle("Angle–Strength rays by cue", fontsize=12)
    fig.savefig(outpath, dpi=200, bbox_inches="tight")
    plt.close(fig)


def polar_means_plot(agg_cue_df: pd.DataFrame, outpath: Path, title="Mean angle per cue"):
    df = agg_cue_df.dropna(subset=["angle_mean_deg", "angle_resultant_R"])
    if df.empty:
        return
    labels = df.get("cue_label", df["cue_id"]).astype(str).tolist()
    palette = build_cue_palette(labels)

    theta = np.deg2rad(df["angle_mean_deg"].to_numpy())
    r = df["angle_resultant_R"].to_numpy()

    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(111, polar=True)

    ax.set_theta_zero_location("E")
    ax.set_theta_direction(-1)
    ax.set_rlabel_position(80)  # radial tick labels at
    ax.set_ylim(0.0, 1.0)
    ax.set_autoscale_on(False)

    for t, rad, lab in zip(theta, r, labels):
        c = palette.get(lab, (0.5, 0.5, 0.5, 1))
        ax.plot([t, t], [0, rad], linewidth=3, color=c)
        ax.plot([t], [rad], marker="o", markersize=4, color=c)
        ax.text(t, rad, pretty_cue_label(lab), ha="center", va="bottom", fontsize=8)

    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(outpath, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ------------------------------ boxplots with mean markers ------------------------------

def _boxplot_with_means(full_df: pd.DataFrame, value_col: str, ylabel: str, title: str, outpath: str,
                        mean_marker: str = 'o', mean_size: float = 36):
    if value_col not in full_df.columns or "cue_label" not in full_df.columns:
        return
    order = (full_df.groupby("cue_label")[value_col]
             .median().sort_values().index.tolist())
    data = [full_df.loc[full_df["cue_label"] == lab, value_col].dropna().to_numpy()
            for lab in order]
    labels_pretty = [pretty_cue_label(lab) for lab in order]
    means = [float(np.nanmean(arr)) if arr.size else np.nan for arr in data]
    x_pos = np.arange(1, len(order) + 1, dtype=float)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.boxplot(data, labels=labels_pretty, showfliers=False)
    ax.set_xticklabels(labels_pretty, rotation=45, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.scatter(x_pos, means, marker=mean_marker, s=mean_size, zorder=3, color='k', label='Mean')
    ax.yaxis.grid(True, linestyle=':', linewidth=0.8, alpha=0.6)
    ax.legend(frameon=False, loc="upper left", ncol=1)
    fig.tight_layout()
    fig.savefig(outpath, dpi=200, bbox_inches="tight")
    plt.close(fig)


def strength_boxplot(full_df: pd.DataFrame, outpath: str):
    _boxplot_with_means(full_df, "strength", "Strength", "Strength by cue", outpath,
                        mean_marker='o', mean_size=36)


def rt_boxplot(full_df: pd.DataFrame, outpath: str):
    _boxplot_with_means(full_df, "rt_ms", "RT (ms)", "Response time by cue", outpath,
                        mean_marker='*', mean_size=70)


# ------------------------------ hypothesis-aligned summaries ------------------------------

def _parts_from_label(lab: str) -> Dict[str, str]:
    return _parse_label_to_dict(lab)  # already defined above


def _cardinal_angles_for_parts(parts: Dict[str, str]) -> List[float]:
    return [CARDINAL_ANGLE[k] for k in parts.keys() if k in CARDINAL_ANGLE]


def _minor_arc_contains(a: float, a1: float, a2: float) -> bool:
    """Is angle a on the minor arc between a1 and a2 (inclusive)? Angles in degrees, CW system."""
    # map to [0,360)
    a = a % 360.0;
    a1 = a1 % 360.0;
    a2 = a2 % 360.0
    # choose the shorter CW sweep from a1 to a2
    cw = (a2 - a1) % 360.0
    ccw = (a1 - a2) % 360.0
    start, span = (a1, cw) if cw <= ccw else (a2, ccw)
    pos = (a - start) % 360.0
    return pos <= span + 1e-9


def _arc_fraction_toward_b(a: float, a_from: float, a_to: float) -> float:
    """Position of a along the minor arc from a_from to a_to: 0=at a_from, 1=at a_to."""
    a = a % 360.0;
    a_from = a_from % 360.0;
    a_to = a_to % 360.0
    cw = (a_to - a_from) % 360.0
    ccw = (a_from - a_to) % 360.0
    start, span = (a_from, cw) if cw <= ccw else (a_to, ccw)
    # if we flipped, measure fraction toward the chosen 'to'
    toward_to = (a_to == ((start + span) % 360.0))
    pos = (a - start) % 360.0
    frac = np.clip(pos / (span if span > 0 else 1.0), 0.0, 1.0)
    return frac if toward_to else 1.0 - frac


def _label_strength_class(parts: Dict[str, str]) -> str:
    """Weak-only vs any-strong."""
    if not parts: return "mixed"
    vals = [1.0 if v == "S" else 0.5 for v in parts.values()]
    return "weak_only" if all(v == 0.5 for v in vals) else "has_strong"


def _bisector_deg(a1: float, a2: float) -> float:
    # vector bisector on unit circle
    v = np.exp(1j * np.deg2rad(a1)) + np.exp(1j * np.deg2rad(a2))
    return (np.degrees(np.angle(v)) + 360.0) % 360.0


def write_hypothesis_summaries(full_df: pd.DataFrame, out_root: Path) -> None:
    d = full_df.dropna(subset=["cue_label", "angle_deg"]).copy()
    if "strength" in d and d["strength"].max() > 1.0:
        d["strength"] = d["strength"] / 100.0

    # parse labels
    d["parts"] = d["cue_label"].apply(_parts_from_label)
    d["n_parts"] = d["parts"].apply(lambda p: len(p))
    d["card_angles"] = d["parts"].apply(_cardinal_angles_for_parts)

    # circular metrics by group
    def _circ(df):
        a = df["angle_deg"].to_numpy(float) % 360.0
        mean, R, cv, cstd = circ_stats_deg(a) if a.size else (np.nan, np.nan, np.nan, np.nan)
        return pd.Series({"angle_mean_deg": mean, "R": R, "circ_std_deg": cstd, "n": len(df)})

    lines = []

    # H1: single actuators at cardinals
    singles = d[d["n_parts"] == 1].copy()
    if not singles.empty:
        h1 = singles.assign(card=singles["card_angles"].apply(lambda L: L[0] if L else np.nan))

        # fraction within ±22.5° of the actuator’s own cardinal (purely descriptive window)
        def within(df):
            a = df["angle_deg"].to_numpy(float) % 360.0
            tgt = float(df["card"].iloc[0])
            delta = np.abs(((a - tgt + 180.0) % 360.0) - 180.0)
            return np.mean(delta <= 22.5)

        by_card = h1.groupby("cue_label").apply(lambda g: pd.concat([_circ(g), pd.Series({
            "frac_within_22_5": within(g),
            "strength_mean": float(g["strength"].mean()) if "strength" in g else np.nan,
            "rt_ms_median": float(g["rt_ms"].median()) if "rt_ms" in g else np.nan
        })], axis=0)).reset_index()

        (out_root / "task1_H1_single_cardinals.csv").write_text(by_card.to_csv(index=False), encoding="utf-8")

        lines += [
            "H1: Single-actuator cues concentrate at their cardinals.",
            f"Singles trials: {int(len(singles))}, cues: {singles['cue_label'].nunique()}",
            f"Median R across single cues: {by_card['R'].median():.2f}",
            f"Median fraction within ±22.5°: {by_card['frac_within_22_5'].median():.2f}",
        ]
    else:
        lines += ["H1: No single-actuator trials found."]

    # H2: combined actuation felt in-between cardinals
    combos = d[d["n_parts"] == 2].copy()
    if not combos.empty:
        # per trial, test "in-between" and distance to bisector
        def trial_measures(row):
            a1, a2 = sorted(row["card_angles"]) if len(row["card_angles"]) == 2 else (np.nan, np.nan)
            ang = row["angle_deg"] % 360.0
            if not np.isfinite(a1) or not np.isfinite(a2):
                return pd.Series({"in_between": np.nan, "bisector_dev_deg": np.nan})
            inb = _minor_arc_contains(ang, a1, a2)
            bis = _bisector_deg(a1, a2)
            dev = abs(((ang - bis + 180.0) % 360.0) - 180.0)
            return pd.Series({"in_between": float(inb), "bisector_dev_deg": dev})

        tm = combos.apply(trial_measures, axis=1)
        combos = pd.concat([combos, tm], axis=1)

        by_cue2 = combos.groupby("cue_label").apply(
            lambda g: pd.concat([_circ(g), pd.Series({
                "frac_in_between": float(np.nanmean(g["in_between"])),
                "bisector_dev_med_deg": float(np.nanmedian(g["bisector_dev_deg"]))
            })], axis=0)
        ).reset_index()

        (out_root / "task1_H2_combos_in_between.csv").write_text(by_cue2.to_csv(index=False), encoding="utf-8")

        lines += [
            "H2: Two-actuator combos reported between the two cardinals.",
            f"Combos trials: {int(len(combos))}, cues: {combos['cue_label'].nunique()}",
            f"Median R across combos: {by_cue2['R'].median():.2f}",
            f"Median fraction in-between: {by_cue2['frac_in_between'].median():.2f}",
            f"Median |deviation from bisector|: {by_cue2['bisector_dev_med_deg'].median():.1f}°",
        ]
    else:
        lines += ["H2: No two-actuator trials found."]

    # H3: intensity modulation shifts reports toward the stronger side
    if not combos.empty:
        # per trial, compute which side is stronger and how far along the minor arc the report is
        def strong_side_and_frac(row):
            parts = row["parts"]
            if len(parts) != 2: return pd.Series({"frac_toward_stronger": np.nan, "imbalance": np.nan})
            items = list(parts.items())  # [(loc, 'S'/'W'), ...]
            (loc1, lev1), (loc2, lev2) = items[0], items[1]
            w1 = 1.0 if lev1 == "S" else 0.5
            w2 = 1.0 if lev2 == "S" else 0.5
            a1 = CARDINAL_ANGLE[loc1];
            a2 = CARDINAL_ANGLE[loc2]
            # define 'to' as the stronger side; tie → arbitrary but imbalance=0 handles it
            to_stronger = a1 if w1 >= w2 else a2
            from_weaker = a2 if w1 >= w2 else a1
            frac = _arc_fraction_toward_b(row["angle_deg"], from_weaker, to_stronger)
            imb = abs(w1 - w2)  # 0.5 for S vs W, 0 for S/S or W/W
            return pd.Series({"frac_toward_stronger": frac, "imbalance": imb})

        m = combos.join(combos.apply(strong_side_and_frac, axis=1))
        # only unequal-intensity combos contribute signal (imbalance>0)
        m_sig = m[m["imbalance"] > 0]

        corr = np.corrcoef(m_sig["imbalance"], m_sig["frac_toward_stronger"])[0, 1] if len(m_sig) > 1 else np.nan
        med_frac = float(np.nanmedian(m_sig["frac_toward_stronger"])) if not m_sig.empty else np.nan

        lines += [
            "H3: With unequal intensities in combos, reports shift toward the stronger side.",
            f"Unequal-intensity combo trials: {int(len(m_sig))}",
            f"Median position toward stronger side (0→weaker, 1→stronger): {med_frac:.2f}",
            f"Corr(imbalance, toward-stronger fraction): {corr:+.2f}",
        ]
    else:
        lines += ["H3: No two-actuator data to assess intensity-driven shifts."]

    # H4: reported intensity higher when any actuator is 'strong' (vs all 'weak')
    if "strength" in d:
        d["strength_class"] = d["parts"].apply(_label_strength_class)
        weak = d[d["strength_class"] == "weak_only"]["strength"].to_numpy(float)
        strongish = d[d["strength_class"] == "has_strong"]["strength"].to_numpy(float)
        mu_w = float(np.nanmean(weak)) if weak.size else np.nan
        mu_s = float(np.nanmean(strongish)) if strongish.size else np.nan

        # Cohen's d (pooled SD) for context
        def _cohen_d(a, b):
            a = a[np.isfinite(a)];
            b = b[np.isfinite(b)]
            if a.size < 2 or b.size < 2: return np.nan
            s2 = ((a.size - 1) * np.nanvar(a, ddof=1) + (b.size - 1) * np.nanvar(b, ddof=1)) / (a.size + b.size - 2)
            return (np.nanmean(b) - np.nanmean(a)) / np.sqrt(s2) if s2 > 0 else np.nan

        d_eff = _cohen_d(weak, strongish)

        lines += [
            "H4: Reported intensity is higher when any actuator is driven 'strong' vs all 'weak'.",
            f"Mean reported strength: weak-only={mu_w:.2f}, has-strong={mu_s:.2f}",
            f"Cohen's d (has-strong minus weak-only): {d_eff:.2f}",
        ]
    else:
        lines += ["H4: No reported strength column available."]

    (out_root / "task1_hypothesis_summaries.txt").write_text("\n".join(lines), encoding="utf-8")


# ------------------------------ H2/H3 split summaries (balanced vs imbalanced) ------------------------------

def _combo_kind(parts: Dict[str, str]) -> str:
    """Return 'SS','WW','SW','WS' for two-actuator cues; else ''."""
    if len(parts) != 2: return ""
    items = list(parts.items())  # [(loc, 'S'/'W'), (loc, 'S'/'W')]
    (l1, v1), (l2, v2) = items[0], items[1]
    if v1 == 'S' and v2 == 'S': return 'SS'
    if v1 == 'W' and v2 == 'W': return 'WW'
    if v1 == 'S' and v2 == 'W': return 'SW'
    if v1 == 'W' and v2 == 'S': return 'WS'
    return ""


def _two_card_angles(parts: Dict[str, str]) -> Tuple[float, float]:
    locs = list(parts.keys())
    if len(locs) != 2: return (np.nan, np.nan)
    return CARDINAL_ANGLE[locs[0]], CARDINAL_ANGLE[locs[1]]


def _abs_circ_diff(a: float, b: float) -> float:
    return abs(((a - b + 180.0) % 360.0) - 180.0)


def write_h2h3_split_and_h4(full_df: pd.DataFrame, out_root: Path) -> None:
    d = full_df.dropna(subset=["cue_label", "angle_deg"]).copy()
    if "strength" in d and d["strength"].max() > 1.0:
        d["strength"] = d["strength"] / 100.0

    d["parts"] = d["cue_label"].apply(_parts_from_label)
    d["n_parts"] = d["parts"].apply(lambda p: len(p))
    d["combo_kind"] = d["parts"].apply(_combo_kind)

    # keep only two-actuator combos for H2/H3
    combos = d[d["n_parts"] == 2].copy()
    if combos.empty:
        (out_root / "task1_H2_balanced_by_cue.csv").write_text("", encoding="utf-8")
        (out_root / "task1_H3_imbalanced_by_cue.csv").write_text("", encoding="utf-8")
        (out_root / "task1_H2H3_split_summary.txt").write_text("No two-actuator data.", encoding="utf-8")
        return

    # Add geometry
    def _geom(row):
        a1, a2 = _two_card_angles(row["parts"])
        ang = row["angle_deg"] % 360.0
        if not np.isfinite(a1) or not np.isfinite(a2):
            return pd.Series({"in_between": np.nan,
                              "bisector_deg": np.nan,
                              "bisector_dev_deg": np.nan,
                              "frac_toward_stronger": np.nan})
        inb = _minor_arc_contains(ang, a1, a2)
        bis = _bisector_deg(a1, a2)
        dev = _abs_circ_diff(ang, bis)
        # toward stronger only meaningful for SW/WS
        parts = row["parts"]
        items = list(parts.items())
        (loc1, v1), (loc2, v2) = items[0], items[1]
        w1 = 1.0 if v1 == 'S' else 0.5
        w2 = 1.0 if v2 == 'S' else 0.5
        to_stronger = CARDINAL_ANGLE[loc1] if w1 >= w2 else CARDINAL_ANGLE[loc2]
        from_weaker = CARDINAL_ANGLE[loc2] if w1 >= w2 else CARDINAL_ANGLE[loc1]
        frac = _arc_fraction_toward_b(ang, from_weaker, to_stronger) if (w1 != w2) else np.nan
        return pd.Series({"in_between": float(inb),
                          "bisector_deg": bis,
                          "bisector_dev_deg": dev,
                          "frac_toward_stronger": frac})

    combos = combos.join(combos.apply(_geom, axis=1))

    # ---------- H2: balanced only (SS + WW) ----------
    balanced = combos[combos["combo_kind"].isin(["SS", "WW"])].copy()

    def _circ(df):
        a = df["angle_deg"].to_numpy(float) % 360.0
        m, R, _, cstd = circ_stats_deg(a) if a.size else (np.nan, np.nan, np.nan, np.nan)
        return pd.Series({"angle_mean_deg": m, "R": R, "circ_std_deg": cstd, "n": len(df)})

    def _within_22_5_bis(df):
        a = df["angle_deg"].to_numpy(float) % 360.0
        b = float(np.nanmedian(df["bisector_deg"])) if len(df) else np.nan
        if not np.isfinite(b) or a.size == 0: return np.nan
        delta = np.abs(((a - b + 180.0) % 360.0) - 180.0)
        return float(np.mean(delta <= 22.5))

    h2_by_cue = balanced.groupby(["cue_label", "combo_kind"]).apply(
        lambda g: pd.concat([_circ(g), pd.Series({
            "frac_in_between": float(np.nanmean(g["in_between"])),
            "bisector_dev_med_deg": float(np.nanmedian(g["bisector_dev_deg"])),
            "frac_within_22_5_of_bisector": _within_22_5_bis(g)
        })], axis=0)
    ).reset_index()

    (out_root / "task1_H2_balanced_by_cue.csv").write_text(h2_by_cue.to_csv(index=False), encoding="utf-8")

    # ---------- H3: imbalanced only (SW + WS) ----------
    imbalanced = combos[combos["combo_kind"].isin(["SW", "WS"])].copy()

    def _toward_stats(g):
        arr = g["frac_toward_stronger"].to_numpy(float)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            return pd.Series({"toward_med": np.nan, "toward_iqr": np.nan, "n": 0})
        med = float(np.median(arr))
        iqr = float(np.percentile(arr, 75) - np.percentile(arr, 25))
        return pd.Series({"toward_med": med, "toward_iqr": iqr, "n": int(arr.size)})

    h3_by_cue = imbalanced.groupby("cue_label").apply(
        lambda g: pd.concat([_circ(g), _toward_stats(g), pd.Series({
            "frac_in_between": float(np.nanmean(g["in_between"])),
            "bisector_dev_med_deg": float(np.nanmedian(g["bisector_dev_deg"]))
        })], axis=0)
    ).reset_index()

    (out_root / "task1_H3_imbalanced_by_cue.csv").write_text(h3_by_cue.to_csv(index=False), encoding="utf-8")

    # ---------- H4: reported strength SS vs WW only ----------
    if "strength" in d:
        ss = balanced[balanced["combo_kind"] == "SS"]["strength"].to_numpy(float)
        ww = balanced[balanced["combo_kind"] == "WW"]["strength"].to_numpy(float)

        def _cohen_d(a, b):
            a = a[np.isfinite(a)];
            b = b[np.isfinite(b)]
            if a.size < 2 or b.size < 2: return np.nan
            s2 = ((a.size - 1) * np.nanvar(a, ddof=1) + (b.size - 1) * np.nanvar(b, ddof=1)) / (a.size + b.size - 2)
            return (np.nanmean(a) - np.nanmean(b)) / np.sqrt(s2) if s2 > 0 else np.nan

        mu_ss = float(np.nanmean(ss)) if ss.size else np.nan
        mu_ww = float(np.nanmean(ww)) if ww.size else np.nan
        d_eff = _cohen_d(ss, ww)

        h4_lines = [
            "H4 (SS vs WW only):",
            f"n_SS={ss.size}  n_WW={ww.size}",
            f"mean_strength_SS={mu_ss:.2f}   mean_strength_WW={mu_ww:.2f}",
            f"Cohen_d(SS−WW)={d_eff:.2f}"
        ]
        (out_root / "task1_H4_SS_vs_WW.txt").write_text("\n".join(h4_lines), encoding="utf-8")
    else:
        (out_root / "task1_H4_SS_vs_WW.txt").write_text("No strength column.", encoding="utf-8")

    # ---------- Compact master text ----------
    lines = []
    lines.append("H2: Balanced (SS, WW) — in-between and bisector proximity")
    lines.append(f"Trials: {int(len(balanced))}   Cues: {balanced['cue_label'].nunique()}")
    lines.append(f"Median R: {float(h2_by_cue['R'].median()):.2f}")
    lines.append(f"Median frac in-between: {float(h2_by_cue['frac_in_between'].median()):.2f}")
    lines.append(f"Median |dev from bisector|: {float(h2_by_cue['bisector_dev_med_deg'].median()):.1f}°")
    lines.append(
        f"Median frac within ±22.5° of bisector: {float(h2_by_cue['frac_within_22_5_of_bisector'].median()):.2f}")
    lines.append("")
    lines.append("H3: Imbalanced (SW, WS) — shift toward stronger")
    lines.append(f"Trials: {int(len(imbalanced))}   Cues: {imbalanced['cue_label'].nunique()}")
    lines.append(
        f"Median toward-stronger fraction: {float(h3_by_cue['toward_med'].median()):.2f}  (0→weaker, 1→stronger)")
    lines.append(f"Median |dev from bisector|: {float(h3_by_cue['bisector_dev_med_deg'].median()):.1f}°")
    (out_root / "task1_H2H3_split_summary.txt").write_text("\n".join(lines), encoding="utf-8")


def plot_all_trials_polar_exact(full_df: pd.DataFrame, outpath: str, rmax: float = 1.0):
    d = full_df.dropna(subset=["cue_label", "angle_deg"]).copy()

    # palette identical to participant grid
    labels = sorted(d["cue_label"].dropna().astype(str).unique().tolist())
    palette = build_cue_palette(labels)

    # strength radius (normalize if data are 0..100)
    if "strength" in d.columns:
        r = pd.to_numeric(d["strength"], errors="coerce").to_numpy(float)
        if np.nanmax(r) > 1.0:
            r = r / 100.0
    else:
        r = np.ones(len(d), dtype=float)

    theta = np.deg2rad(d["angle_deg"].to_numpy(float) % 360.0)
    cols = [palette.get(lab, (0.5, 0.5, 0.5, 0.6)) for lab in d["cue_label"].astype(str)]

    fig = plt.figure(figsize=(7.5, 7.5))
    ax = fig.add_subplot(111, polar=True)
    ax.set_theta_zero_location("E")
    ax.set_theta_direction(-1)
    ax.set_rmin(0.0)
    ax.set_rmax(rmax)
    ax.set_ylim(0.0, rmax)
    ax.set_autoscale_on(False)
    ax.set_title("Task 1: all participants • all trials (color = cue)")

    # === exact loop from plot_participant_grid ===
    for th, rr, c in zip(theta, r, cols):
        if not np.isfinite(rr):
            continue
        ax.plot([th, th], [0.0, rr], linewidth=2.8, alpha=0.7, color=c)
        ax.plot([th], [rr], marker="o", markersize=10.5, alpha=0.9, color=c)
    # ============================================

    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_rlabel_position(30)

    fig.tight_layout()
    fig.savefig(outpath, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_all_trials_polarr(full_df: pd.DataFrame, outpath: str,
                           angle_col: str = "angle_deg",
                           strength_col: str = "strength",
                           rmax: float = 1.0,
                           normalize_strength: bool = True,
                           ray_lw: float = 2.8,
                           dot_ms: float = 8.0):
    d = full_df.dropna(subset=[angle_col]).copy()

    # strength = radius
    if strength_col in d.columns:
        d[strength_col] = pd.to_numeric(d[strength_col], errors="coerce")
        if normalize_strength and np.nanmax(d[strength_col].to_numpy()) > 1.2:
            d[strength_col] = d[strength_col] / 100.0
    else:
        d[strength_col] = 1.0

    # color = angle (0° green, 90° yellow, 180° red, 270° blue)
    cmap = cuewheel_cmap()  # already defined in your file

    ang_deg = (pd.to_numeric(d[angle_col], errors="coerce") % 360.0).to_numpy(dtype=float)
    th = np.deg2rad(ang_deg)
    rr = np.clip(d[strength_col].to_numpy(dtype=float), 0.0, rmax)
    cols = cmap(ang_deg / 360.0)

    fig = plt.figure(figsize=(7.5, 7.5))
    ax = fig.add_subplot(111, polar=True)
    ax.set_theta_zero_location("E")
    ax.set_theta_direction(-1)
    ax.set_rmin(0.0)
    ax.set_rmax(rmax)
    ax.set_ylim(0.0, rmax)
    ax.set_autoscale_on(False)
    ax.set_title("Task 1: all trials (angle→color, radius=strength)")

    for t, rad, c in zip(th, rr, cols):
        if not np.isfinite(rad):
            continue
        ax.plot([t, t], [0.0, float(rad)], lw=ray_lw, alpha=1.0, color=c, zorder=1)
        ax.plot([t], [float(rad)], marker="o", ms=dot_ms, alpha=1.0, color=c, zorder=2)

    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_rlabel_position(30)

    fig.tight_layout()
    fig.savefig(outpath, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ------------------------------ pipeline entry ------------------------------

def run(data_root: str, out_root: str):
    data_root = Path(data_root)
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    files = load_task1_files(data_root)
    if not files:
        raise RuntimeError(f"No Task 1 CSVs under {data_root}")

    all_rows = []
    for f in files:
        df = pd.read_csv(f)
        df["source_file"] = f
        all_rows.append(prepare_df(df))

    full = pd.concat(all_rows, ignore_index=True)
    (out_root / "task1_all_trials_clean.csv").write_text(full.to_csv(index=False))

    per_part = summarize_participant_cue(full)
    (out_root / "task1_per_participant_per_cue_circ.csv").write_text(per_part.to_csv(index=False))

    agg_cue = aggregate_cue(full)
    ray_ci = add_rayleigh_and_ci_task1(full)
    ray_ci.to_csv(out_root / "task1_rayleigh_and_ci_by_cue.csv", index=False)
    (out_root / "task1_aggregate_by_cue_circ.csv").write_text(agg_cue.to_csv(index=False))

    # Plots
    cues = agg_cue["cue_label"].astype(str).tolist() if "cue_label" in agg_cue.columns else agg_cue["cue_id"].astype(
        str).tolist()

    # plot_participant_grid(full, str(out_root / "participants_5x4.png"), nrows=5, ncols=4)
    # plot_participant_percue_means_grid(full, str(out_root / "participants_percue_means_5x4.png"), nrows=5, ncols=4)
    #
    # # plot_rose_grid_by_cue(full, cues, out_root / "rose_grid_5x4.png", nrows=5, ncols=4, bins=24)
    # plot_ray_scatter_grid_by_cue(full, cues, out_root / "ray_scatter_grid_5x4.png", nrows=5, ncols=4)
    # polar_means_plot(agg_cue, out_root / "polar_means_by_cue.png")
    #
    # strength_boxplot(full, str(out_root / "strength_by_cue_box.png"))
    # rt_boxplot(full, str(out_root / "rt_by_cue_box.png"))
    # write_hypothesis_summaries(full, out_root)
    # write_h2h3_split_and_h4(full, out_root)
    # plot_all_trials_polar_exact(full, str(out_root / "task1_all_trials_polar.png"))
    # plot_all_trials_polarr(full, str(out_root / "task1_all_trials_polarr.png"))

    return {
        "combined": str(out_root / "task1_all_trials_clean.csv"),
        "per_part": str(out_root / "task1_per_participant_per_cue_circ.csv"),
        "agg_cue": str(out_root / "task1_aggregate_by_cue_circ.csv"),
        "plots": {
            "participants": str(out_root / "participants_5x4.png"),
            "participants_percue": str(out_root / "participants_percue_means_5x4.png"),
            "cue_means_all": str(out_root / "cue_means_all.png"),
            "rose_grid": str(out_root / "rose_grid_5x4.png"),
            "ray_grid": str(out_root / "ray_scatter_grid_5x4.png"),
            "polar_means": str(out_root / "polar_means_by_cue.png"),
            "strength_box": str(out_root / "strength_by_cue_box.png"),
            "rt_box": str(out_root / "rt_by_cue_box.png"),
        }
    }


if __name__ == "__main__":
    import sys

    data_root = sys.argv[1] if len(sys.argv) > 1 else "."
    out_root = sys.argv[2] if len(sys.argv) > 2 else "task1_exploratory_outputs"
    print(run(data_root, out_root))
