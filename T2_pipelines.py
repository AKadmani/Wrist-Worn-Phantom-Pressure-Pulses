import glob
import sys
from pathlib import Path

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


# ---------- cue helpers ----------
CARDINAL_ANGLE = {"R": 0.0, "B": 90.0, "L": 180.0, "T": 270.0}
LEVEL_W = {"W": 0.5, "S": 1.0}
CUE_ORDER = "TBRL"  # T first, B second, then R, L


def _strength_weight_from_label(lab: str) -> float:
    d = _parse_label_to_dict(lab)
    return sum(1.0 if v == "S" else 0.5 for v in d.values())


def order_cues_for_grid(labels: list[str], start: str = "T") -> list[str]:
    """Order by hue starting at 'start'; within hue, stronger totals first."""
    base = CARDINAL_ANGLE.get(start, 270.0)
    keyed = []
    for lab in labels:
        ang = cue_angle_from_label(lab)
        ang = 0.0 if not np.isfinite(ang) else ang
        hue_key = (ang - base) % 360.0
        tot_w = _strength_weight_from_label(lab)
        keyed.append((hue_key, -tot_w, lab))
    keyed.sort()
    return [lab for _, __, lab in keyed]


def _snake_index(i: int, ncols: int) -> tuple[int, int]:
    """Row-major with snaking columns."""
    row, col = divmod(i, ncols)
    col = (ncols - 1 - col) if (row % 2 == 1) else col
    return row, col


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


def simplify_cue_label(lab: str, order: str = CUE_ORDER) -> str:
    d = _parse_label_to_dict(lab)
    parts = []
    for k in order:
        if k in d:
            parts.append(k if d[k] == "S" else k.lower())
    return " ".join(parts)


def cue_angle_from_label(lab: str) -> float:
    d = _parse_label_to_dict(lab)
    if not d:
        return np.nan
    vec = 0 + 0j
    for loc, lev in d.items():
        theta = np.deg2rad(CARDINAL_ANGLE[loc])
        w = 1.0 if lev == "S" else 0.5
        vec += w * np.exp(1j * theta)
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


def strength_tag(x):
    if pd.isna(x): return None
    x = float(x)
    if x == 1.0: return "S"
    if x == 0.5: return "W"
    if x == 0.0: return None
    return None


def derive_cue_label_from_onehots(row):
    parts = []
    for loc in ("T", "L", "R", "B"):
        lev = strength_tag(row.get(loc))
        if lev: parts.append(f"{loc} {lev}")
    return ", ".join(parts)


# ---------- loader ----------
def load_task2_files(data_root: Path):
    return glob.glob(str(data_root / "*" / "task2" / "*_per_cue_cleaned.csv"))


# ---------- core processing (fixed) ----------
def _origin_xy_for_segment(g: pd.DataFrame):
    g0 = g[g["cue_time_s"] >= 0]
    if not g0.empty:
        r = g0.iloc[0]
    else:
        r = g.iloc[np.abs(g["cue_time_s"].to_numpy()).argmin()]
    return float(r["x"]), float(r["y"])


def recenter_signal_trials(df: pd.DataFrame) -> pd.DataFrame:
    req = {"participant_id", "session_id", "cue_id", "trial_id", "phase", "cue_time_s", "x", "y", "global_time_s"}
    if not req.issubset(df.columns):
        raise ValueError(f"Missing columns: {req - set(df.columns)}")

    sig = df[df["phase"] == "signal"].copy()
    sig.sort_values(["participant_id", "session_id", "cue_id", "trial_id", "global_time_s", "cue_time_s"], inplace=True)

    if "cue_label" not in sig.columns and {"T", "L", "R", "B"}.issubset(sig.columns):
        lab_map = (sig.groupby(["participant_id", "session_id", "cue_id", "trial_id"], as_index=False)
        .nth(0)[["participant_id", "session_id", "cue_id", "trial_id", "T", "L", "R", "B"]])
        lab_map["cue_label"] = [derive_cue_label_from_onehots(r) for _, r in lab_map.iterrows()]
        sig = sig.merge(lab_map[["participant_id", "session_id", "cue_id", "trial_id", "cue_label"]],
                        on=["participant_id", "session_id", "cue_id", "trial_id"], how="left")

    out = []
    grp = ["participant_id", "session_id", "cue_id", "trial_id"]
    for keys, g in sig.groupby(grp, sort=False):
        g = g.sort_values(["global_time_s", "cue_time_s"]).copy()
        eps = 1e-6
        reset = (g["cue_time_s"].diff() < -eps) | (
                (np.isclose(g["cue_time_s"], 0.0, atol=eps)) & (np.arange(len(g)) > 0))
        g["trial_seg"] = reset.cumsum() + 1
        for seg, gs in g.groupby("trial_seg", sort=False):
            gs = gs.sort_values("cue_time_s").drop_duplicates(subset="cue_time_s", keep="last")
            if gs.empty:
                continue
            x0, y0 = _origin_xy_for_segment(gs)
            dx = gs["x"].to_numpy(float) - x0
            dy = gs["y"].to_numpy(float) - y0
            ang_ccw = (np.degrees(np.arctan2(dy, dx)) + 360.0) % 360.0
            ang_cw = (360.0 - ang_ccw) % 360.0
            mag = np.hypot(dx, dy)
            seg_start_s = float(gs["global_time_s"].min())
            out.append(pd.DataFrame({
                "participant_id": keys[0], "session_id": keys[1],
                "cue_id": keys[2], "trial_id": keys[3], "trial_seg": seg,
                "seg_start_s": seg_start_s,
                "cue_time_s": gs["cue_time_s"].to_numpy(float),
                "x0": dx, "y0": dy, "angle_deg": ang_cw, "magnitude_m": mag,
                "cue_label": gs["cue_label"].iloc[0] if "cue_label" in gs.columns else np.nan,
            }))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=[
        "participant_id", "session_id", "cue_id", "trial_id", "trial_seg", "seg_start_s",
        "cue_time_s", "x0", "y0", "angle_deg", "magnitude_m", "cue_label"])


def summarize_end_vectors(rec: pd.DataFrame) -> pd.DataFrame:
    """Per segment: last sample in the window as end-vector; latency via threshold crossing."""
    if rec.empty: return rec
    thr = 0.01  # 10 mm
    rows = []
    for (pid, sid, cid, tid, seg), d in rec.groupby(
            ["participant_id", "session_id", "cue_id", "trial_id", "trial_seg"], sort=False
    ):
        d = d.sort_values("cue_time_s")
        end = d.iloc[-1]
        above = d[d["magnitude_m"] > thr]
        lat = float(above["cue_time_s"].iloc[0]) if not above.empty else np.nan
        rows.append({
            "participant_id": pid, "session_id": sid,
            "cue_id": cid, "trial_id": tid, "trial_seg": seg,
            "cue_label": d["cue_label"].iloc[0] if "cue_label" in d.columns else np.nan,
            "end_angle_deg": float(end["angle_deg"]),
            "end_magnitude_m": float(end["magnitude_m"]),
            "latency_s": lat
        })
    return pd.DataFrame(rows)


def circ_mean_R(angles_deg: np.ndarray):
    a = np.deg2rad(np.asarray(angles_deg) % 360.0)
    C = np.nanmean(np.cos(a));
    S = np.nanmean(np.sin(a))
    R = float(np.hypot(C, S))
    mu = (np.degrees(np.arctan2(S, C)) + 360.0) % 360.0
    return mu, R


def aggregate_per_cue(trial_sum: pd.DataFrame) -> pd.DataFrame:
    out = []
    for cid, d in trial_sum.groupby("cue_id"):
        mu, R = circ_mean_R(d["end_angle_deg"].to_numpy(float)) if len(d) else (np.nan, np.nan)
        out.append({
            "cue_id": cid,
            "cue_label": d["cue_label"].iloc[0] if "cue_label" in d.columns else np.nan,
            "participants": d["participant_id"].nunique(),
            "trials": len(d),
            "mean_angle_deg": mu, "resultant_R": R,
            "end_magnitude_median": d["end_magnitude_m"].median(),
            "latency_median_s": d["latency_s"].median()
        })
    return pd.DataFrame(out)


def add_rayleigh_and_ci_task2(trial_sum: pd.DataFrame) -> pd.DataFrame:
    d = trial_sum.dropna(subset=["cue_id", "end_angle_deg"]).copy()
    rows = []
    for (cid, clab), g in d.groupby(["cue_id", "cue_label"], dropna=False):
        ang = g["end_angle_deg"].to_numpy(float)
        ray = rayleigh_test_deg(ang)  # no target
        mu, lo, hi = circular_mean_ci_deg(ang, 0.05, 4000)
        rows.append({
            "cue_id": cid,
            "cue_label": clab,
            "n_segments": int(np.isfinite(ang).sum()),
            "rayleigh_R": ray["R"],
            "rayleigh_z": ray["z"],
            "rayleigh_p": ray["p"],
            "mean_angle_deg": mu,
            "mean_ci_lo_deg": lo,
            "mean_ci_hi_deg": hi,
            "ci_width_deg": _arc_width_deg(lo, hi),  # <— NEW
            "latency_median_s": float(np.nanmedian(g["latency_s"])) if "latency_s" in g else np.nan,
        })
    return pd.DataFrame(rows)


def keep_last_k_segments(rec: pd.DataFrame, k=3) -> pd.DataFrame:
    seg_keys = ["participant_id", "session_id", "cue_id", "trial_id", "trial_seg"]
    if "seg_start_s" not in rec.columns:
        raise ValueError("seg_start_s missing; ensure recenter_signal_trials() above is used.")
    # one row per segment with its start time
    seg_index = (rec.groupby(seg_keys, as_index=False)["seg_start_s"].first())
    keep_rows = []
    for (pid, cid), g in seg_index.groupby(["participant_id", "cue_id"]):
        keep_rows.append(g.sort_values("seg_start_s").tail(k))
    keep_index = pd.concat(keep_rows, ignore_index=True) if keep_rows else seg_index.iloc[0:0]
    keep_index["keep"] = True
    rec2 = rec.merge(keep_index[seg_keys + ["keep"]], on=seg_keys, how="left")
    return rec2[rec2["keep"].fillna(False)].drop(columns=["keep"])


# --- helpers for robust averaging ---
def _interp_on_grid(t, v, tgrid):
    t = np.asarray(t, float);
    v = np.asarray(v, float)
    m = np.isfinite(t) & np.isfinite(v)
    if m.sum() < 2:
        return np.full_like(tgrid, np.nan, dtype=float)
    t = t[m];
    v = v[m]
    # keep last occurrence per timestamp
    df = pd.DataFrame({'t': t, 'v': v}).sort_values('t')
    df = df[~df.duplicated('t', keep='last')]
    t = df['t'].to_numpy();
    v = df['v'].to_numpy()
    if t.size < 2:
        return np.full_like(tgrid, np.nan, dtype=float)
    out = np.full_like(tgrid, np.nan, dtype=float)
    mask = (tgrid >= t.min()) & (tgrid <= t.max())
    out[mask] = np.interp(tgrid[mask], t, v)
    return out


# --- trajectories grid: mean curve from per-segment resamples ---
def plot_trajectories_grid(rec: pd.DataFrame, outpath: Path, nrows=5, ncols=4,
                           dt=0.02, pad_frac=0.02, zoom=1.00):
    assert {"cue_id", "participant_id", "session_id", "trial_id", "trial_seg", "cue_time_s", "x0", "y0"}.issubset(
        rec.columns)

    # map cue_id -> simplified label
    cid2lab = {}
    for cid, d in rec.groupby("cue_id", sort=False):
        if "cue_label" in d.columns and not d["cue_label"].dropna().empty:
            cid2lab[cid] = simplify_cue_label(str(d["cue_label"].dropna().iloc[0]))
        else:
            cid2lab[cid] = str(cid)

    labels_simple = sorted(set(cid2lab.values()))
    pal = build_cue_palette(labels_simple)

    # order cids by ordered labels
    ordered_labels = order_cues_for_grid(labels_simple, start="T")
    # keep only cids present
    ordered_cids = [cid for lab in ordered_labels for cid, l in cid2lab.items() if l == lab]

    # limits from centered points, then zoom
    x = rec["x0"].to_numpy(float);
    y = rec["y0"].to_numpy(float)
    m = np.isfinite(x) & np.isfinite(y)
    max_abs = float(np.nanmax(np.abs(np.r_[x[m], y[m]]))) if np.any(m) else 1.0
    lim = max(1e-6, max_abs * (1.0 + pad_frac)) * zoom
    xlim = (-lim, lim);
    ylim = (-lim, lim)

    # global time grid
    tmin = float(np.nanmin(rec["cue_time_s"]));
    tmax = float(np.nanmax(rec["cue_time_s"]))
    tgrid = np.arange(tmin, tmax + 1e-12, dt)

    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.2 * nrows))
    # clear all axes
    for ax in np.ravel(axes): ax.set_visible(False)

    for i, cid in enumerate(ordered_cids[:nrows * ncols]):
        row, col = _snake_index(i, ncols)
        ax = axes[row, col];
        ax.set_visible(True)
        d = rec[rec["cue_id"] == cid]
        lab = cid2lab[cid];
        colr = pal.get(lab, (0.3, 0.3, 0.3, 1.0))

        Xs, Ys = [], []
        for _, g in d.groupby(["participant_id", "session_id", "trial_id", "trial_seg"], sort=False):
            g = g.sort_values("cue_time_s")
            xg = _interp_on_grid(g["cue_time_s"], g["x0"], tgrid)
            yg = _interp_on_grid(g["cue_time_s"], g["y0"], tgrid)
            Xs.append(xg);
            Ys.append(yg)
            ax.plot(xg, yg, lw=0.8, color=(colr[0], colr[1], colr[2], 0.15))

        if Xs:
            X = np.vstack(Xs);
            Y = np.vstack(Ys)
            ax.plot(np.nanmean(X, 0), np.nanmean(Y, 0), color=colr, lw=2.5)

        ax.axhline(0, color="#cccccc", lw=0.5);
        ax.axvline(0, color="#cccccc", lw=0.5)
        ax.set_aspect("equal", adjustable="box");
        ax.set_xlim(*xlim);
        ax.set_ylim(*ylim)
        ax.set_title(lab, fontsize=11);
        ax.set_xticks([]);
        ax.set_yticks([])

    fig.suptitle("Task 2: trajectories per cue (mean from per-segment resamples)", fontsize=12)
    fig.tight_layout();
    fig.savefig(outpath, dpi=200, bbox_inches="tight");
    plt.close(fig)


def plot_cue_means_all(trial_sum: pd.DataFrame, outpath: Path):
    labels_simple = sorted({simplify_cue_label(s)
                            for s in trial_sum.get("cue_label", pd.Series([], dtype=str)).dropna().astype(str)})
    pal = build_cue_palette(labels_simple)
    cues = sorted(trial_sum["cue_id"].dropna().unique().tolist())

    fig = plt.figure(figsize=(6, 6));
    ax = fig.add_subplot(111, polar=True)
    ax.set_theta_zero_location("E");
    ax.set_theta_direction(-1)
    ax.set_rticks([0.25, 0.5, 0.75, 1.0])

    for cid in cues:
        d = trial_sum[trial_sum["cue_id"] == cid]
        if d.empty: continue
        lab_raw = str(d["cue_label"].dropna().iloc[0]) if "cue_label" in d.columns and not d[
            "cue_label"].dropna().empty else str(cid)
        lab = simplify_cue_label(lab_raw)
        mu, R = circ_mean_R(d["end_angle_deg"].to_numpy(float))
        mu = float(np.deg2rad(mu));
        colr = pal.get(lab, (0.4, 0.4, 0.4, 1))
        ax.plot([mu, mu], [0, R], lw=3, color=colr)
        ax.plot([mu], [R], marker="o", ms=4, color=colr)  # dot at end
        ax.text(mu, R + 0.03, lab, ha="center", va="center", fontsize=7, color=colr)

    ax.set_title("Task 2: mean end-direction per cue (all participants)")
    fig.tight_layout();
    fig.savefig(outpath, dpi=200, bbox_inches="tight");
    plt.close(fig)


def plot_displacement_time_per_segment(rec: pd.DataFrame, out_root: Path):
    """Exactly one 5s cue-on interval per plot."""
    need = {"participant_id", "session_id", "cue_id", "trial_id", "trial_seg", "cue_time_s", "magnitude_m"}
    assert need.issubset(rec.columns)
    out_dir = out_root / "per_segment_displacement"
    out_dir.mkdir(parents=True, exist_ok=True)

    keys = ["participant_id", "session_id", "cue_id", "trial_id", "trial_seg"]
    for (pid, sid, cid, tid, seg), g in rec.groupby(keys, sort=False):
        g = g.sort_values("cue_time_s").drop_duplicates(subset="cue_time_s", keep="last")
        plt.figure(figsize=(6, 4))
        plt.plot(g["cue_time_s"], g["magnitude_m"], lw=1.2)
        plt.xlabel("cue_time_s");
        plt.ylabel("displacement (m)")
        plt.title(f"{cid} – P:{pid} – trial {tid} – seg {seg}")
        plt.tight_layout()
        fn = f"{cid}__{pid}__{sid}__trial{tid}__seg{seg}.png"
        plt.savefig(out_dir / fn, dpi=150);
        plt.close()


# --- displacement vs time: mean ± SEM from per-segment resamples ---
def plot_displacement_time_grid_mean_sem(rec: pd.DataFrame, outpath: Path,
                                         nrows=5, ncols=4, dt=0.02, xlim=None, ylim=None):
    assert {"cue_id", "participant_id", "session_id", "trial_id", "trial_seg", "cue_time_s", "magnitude_m"}.issubset(
        rec.columns)

    # cid -> label, palette
    cid2lab = {}
    for cid, d in rec.groupby("cue_id", sort=False):
        if "cue_label" in d.columns and not d["cue_label"].dropna().empty:
            cid2lab[cid] = simplify_cue_label(str(d["cue_label"].dropna().iloc[0]))
        else:
            cid2lab[cid] = str(cid)
    labels_simple = sorted(set(cid2lab.values()))
    pal = build_cue_palette(labels_simple)

    # order
    ordered_labels = order_cues_for_grid(labels_simple, start="T")
    ordered_cids = [cid for lab in ordered_labels for cid, l in cid2lab.items() if l == lab]

    # x range
    if xlim is None:
        xlim = (0.0, 5.0)  # show 5 s explicitly
    tgrid = np.arange(xlim[0], xlim[1] + 1e-12, dt)

    # y range
    if ylim is None:
        tmp = rec.loc[np.isfinite(rec["magnitude_m"]), "magnitude_m"].to_numpy(float)
        ymax = float(np.nanquantile(tmp, 0.98)) if tmp.size else 1.0
        ylim = (0.0, ymax)

    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.0 * nrows))
    for ax in np.ravel(axes): ax.set_visible(False)

    for i, cid in enumerate(ordered_cids[:nrows * ncols]):
        row, col = _snake_index(i, ncols)
        ax = axes[row, col];
        ax.set_visible(True)
        d = rec[rec["cue_id"] == cid]
        lab = cid2lab[cid];
        colr = pal.get(lab, (0.3, 0.3, 0.3, 1.0))

        curves = []
        for _, g in d.groupby(["participant_id", "session_id", "trial_id", "trial_seg"], sort=False):
            g = g.sort_values("cue_time_s")
            curves.append(_interp_on_grid(g["cue_time_s"], g["magnitude_m"], tgrid))
            ax.plot(tgrid, curves[-1], lw=0.8, color=(colr[0], colr[1], colr[2], 0.15))

        if curves:
            M = np.vstack(curves)
            mean = np.nanmean(M, 0)
            valid = np.sum(np.isfinite(M), 0)
            std = np.nanstd(M, 0, ddof=1)
            sem = np.where(valid > 1, std / np.sqrt(valid), np.nan)
            ax.plot(tgrid, mean, color=colr, lw=2.2)
            ax.fill_between(tgrid, mean - sem, mean + sem, color=(colr[0], colr[1], colr[2], 0.20), lw=0)

        ax.set_xlim(*xlim);
        ax.set_ylim(*ylim)
        ax.set_title(lab, fontsize=11)

        ax.set_xlabel("Time (s)")
        ax.set_xticks(np.arange(0, 5.1, 1.0))

        ax.set_yticks([])

    fig.suptitle("Task 2: displacement vs time per cue (mean ± SEM)", fontsize=12)
    fig.tight_layout();
    fig.savefig(outpath, dpi=200, bbox_inches="tight");
    plt.close(fig)


def plot_displacement_time_per_participant(rec: pd.DataFrame, out_root: Path,
                                           dt=0.02, ncols=4):
    assert {"cue_id", "participant_id", "trial_id", "cue_time_s", "magnitude_m"}.issubset(rec.columns)

    # build one consistent palette from all simplified labels present
    labels_simple = sorted({simplify_cue_label(s)
                            for s in rec.get("cue_label", pd.Series([], dtype=str)).dropna().astype(str)})
    pal = build_cue_palette(labels_simple)
    out_dir = out_root / "per_participant_displacement"
    out_dir.mkdir(parents=True, exist_ok=True)

    for pid, dpid in rec.groupby("participant_id"):
        cues = sorted(dpid["cue_id"].dropna().unique().tolist())
        nrows = int(np.ceil(len(cues) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(3.0 * ncols, 2.5 * nrows))
        axes = axes.ravel()

        # global time grid per participant
        tmin, tmax = dpid["cue_time_s"].min(), dpid["cue_time_s"].max()
        tgrid = np.arange(tmin, tmax + 1e-12, dt)

        for ax_i, cid in enumerate(cues):
            ax = axes[ax_i]
            dcue = dpid[dpid["cue_id"] == cid]
            lab_raw = str(dcue["cue_label"].dropna().iloc[0]) if "cue_label" in dcue.columns and not dcue[
                "cue_label"].dropna().empty else str(cid)
            lab = simplify_cue_label(lab_raw)
            col = pal.get(lab, (0.3, 0.3, 0.3, 1.0))
            ax.set_title(lab, fontsize=9)

            curves = []
            for (tid, seg), g in dcue.groupby(["trial_id", "trial_seg"], sort=False):
                t = g["cue_time_s"].to_numpy(float)
                m = g["magnitude_m"].to_numpy(float)
                good = np.isfinite(t) & np.isfinite(m)
                if good.sum() < 2: continue
                tt, mm = t[good], m[good]
                order = np.argsort(tt);
                tt, mm = tt[order], mm[order]
                curve = np.full_like(tgrid, np.nan, dtype=float)
                mask = (tgrid >= tt.min()) & (tgrid <= tt.max())
                curve[mask] = np.interp(tgrid[mask], tt, mm)
                curves.append(curve)
                ax.plot(tgrid, curve, lw=0.8, color=(col[0], col[1], col[2], 0.2))

            if curves:
                M = np.vstack(curves)
                mean = np.nanmean(M, axis=0)
                ax.plot(tgrid, mean, color=col, lw=2.0)

            ax.set_title(lab, fontsize=8)
            ax.set_xticks([]);
            ax.set_yticks([])

        for ax in axes[len(cues):]:
            ax.set_visible(False)

        fig.suptitle(f"Participant {pid} – displacement vs time per cue", fontsize=12)
        fig.tight_layout()
        outfile = out_dir / f"{pid}_displacement_vs_time.png"
        fig.savefig(outfile, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print("Saved:", outfile)


def plot_latency_box(trial_sum: pd.DataFrame, outpath: Path):
    if "latency_s" not in trial_sum.columns:
        return
    cues = sorted(trial_sum["cue_id"].dropna().unique().tolist())
    data = [trial_sum.loc[trial_sum["cue_id"] == cid, "latency_s"].dropna().to_numpy(float) for cid in cues]

    # use cue_label when available, else cue_id; then apply pretty_cue_label
    raw_labels = [
        trial_sum.loc[trial_sum["cue_id"] == cid, "cue_label"].dropna().iloc[0]
        if "cue_label" in trial_sum.columns and not trial_sum.loc[
            trial_sum["cue_id"] == cid, "cue_label"].dropna().empty
        else cid
        for cid in cues
    ]
    labels = [simplify_cue_label(str(lab)) for lab in raw_labels]

    fig, ax = plt.subplots(figsize=(max(8, len(cues) * 0.5), 5))
    ax.boxplot(data, labels=labels, showfliers=False)
    ax.set_ylabel("Latency (s)")
    ax.set_title("Task 2: latency by cue (threshold crossing)")
    for tick in ax.get_xticklabels():
        tick.set_rotation(45)
        tick.set_ha("right")
    fig.tight_layout()
    fig.savefig(outpath, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------- per-participant ALL cues on one x–y plot (fixed axes, recentered) ----------
def plot_xy_grid_all_cues_per_participant(rec: pd.DataFrame, out_root: Path,
                                          nrows=5, ncols=4,
                                          xlim=(-0.8, 0.8), ylim=(-0.8, 0.8),
                                          markersize=2.0, alpha=0.55):
    # expect recentered, segmented data
    need = {"participant_id", "session_id", "cue_id", "trial_id", "trial_seg", "cue_time_s", "x0", "y0"}
    assert need.issubset(rec.columns)
    out_dir = out_root / "xy_grids_all_cues_per_participant_fixed"
    out_dir.mkdir(parents=True, exist_ok=True)

    # palette from all simplified labels in the dataset
    labels_simple = sorted(
        {simplify_cue_label(s) for s in rec.get("cue_label", pd.Series([], dtype=str)).dropna().astype(str)})
    pal = build_cue_palette(labels_simple)

    participants = sorted(rec["participant_id"].dropna().astype(str).unique().tolist())
    per_page = nrows * ncols
    pages = (len(participants) + per_page - 1) // per_page

    for p in range(pages):
        subset = participants[p * per_page:(p + 1) * per_page]
        fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.2 * nrows))
        axes = axes.ravel()
        for ax_i, pid in enumerate(subset):
            ax = axes[ax_i]
            dpid = rec[rec["participant_id"].astype(str) == pid]
            for cid, g in dpid.groupby(dpid["cue_id"].astype(str), sort=False):
                # color by the cue's simplified label
                lab_raw = str(g["cue_label"].dropna().iloc[0]) if "cue_label" in g.columns and not g[
                    "cue_label"].dropna().empty else str(cid)
                lab = simplify_cue_label(lab_raw)
                col = pal.get(lab, "#888888")
                ax.plot(g["x0"], g["y0"], ".", ms=markersize, alpha=alpha, color=col)
            ax.set_title(str(pid), fontsize=10)
            ax.set_xlim(*xlim);
            ax.set_ylim(*ylim)
            ax.set_aspect("equal", adjustable="box")
            ax.axhline(0, color="#cccccc", lw=0.5);
            ax.axvline(0, color="#cccccc", lw=0.5)
            ax.grid(True, alpha=0.25);
            ax.set_xticks([]);
            ax.set_yticks([])
        for ax in axes[len(subset):]: ax.set_visible(False)
        fig.suptitle("x vs y — all cues per participant (centered at cue onset; fixed ±1.0)", fontsize=12)
        fig.tight_layout()
        out_path = out_dir / f"participants_xy_grid_fixed_{nrows}x{ncols}_page{p + 1}.png"
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
        plt.close(fig)


# ====== T2 text/CSV summaries ======

def _parts_from_label(lab: str) -> dict:
    return _parse_label_to_dict(lab)


def _two_card_angles(parts: dict) -> tuple[float, float]:
    ks = list(parts.keys())
    if len(ks) != 2: return (np.nan, np.nan)
    return CARDINAL_ANGLE[ks[0]], CARDINAL_ANGLE[ks[1]]


def _abs_circ_diff(a: float, b: float) -> float:
    return abs(((a - b + 180.0) % 360.0) - 180.0)


def _bisector_deg(a1: float, a2: float) -> float:
    v = np.exp(1j * np.deg2rad(a1)) + np.exp(1j * np.deg2rad(a2))
    return (np.degrees(np.angle(v)) + 360.0) % 360.0


def _minor_arc_contains(a: float, a1: float, a2: float) -> bool:
    a = a % 360.0;
    a1 = a1 % 360.0;
    a2 = a2 % 360.0
    cw = (a2 - a1) % 360.0;
    ccw = (a1 - a2) % 360.0
    start, span = (a1, cw) if cw <= ccw else (a2, ccw)
    pos = (a - start) % 360.0
    return pos <= span + 1e-9


def _combo_kind(parts: dict) -> str:
    if len(parts) != 2: return ""
    v = [parts[k] for k in parts]
    if v[0] == 'S' and v[1] == 'S':
        return 'SS'
    elif v[0] == 'W' and v[1] == 'W':
        return 'WW'
    elif v[0] == 'S' and v[1] == 'W':
        return 'SW'
    elif v[0] == 'W' and v[1] == 'S':
        return 'WS'
    return ""


def _toward_fraction(a: float, a_from: float, a_to: float) -> float:
    # 0 at a_from, 1 at a_to along the minor arc
    cw = (a_to - a_from) % 360.0;
    ccw = (a_from - a_to) % 360.0
    start, span = (a_from, cw) if cw <= ccw else (a_to, ccw)
    toward_to = (a_to == ((start + span) % 360.0))
    pos = (a - start) % 360.0
    frac = np.clip(pos / (span if span > 0 else 1.0), 0.0, 1.0)
    return frac if toward_to else 1.0 - frac


def t2_write_overall(trial_sum: pd.DataFrame, out_root: Path) -> None:
    d = trial_sum.copy()
    if d.empty:
        (out_root / "t2_overall.txt").write_text("No Task 2 segments.", encoding="utf-8");
        return
    # circular across all end angles
    muR = circ_mean_R(d["end_angle_deg"].to_numpy(float))
    lines = [
        "Task 2 — Overall snapshot",
        f"Participants: {d['participant_id'].nunique()}   Segments: {len(d)}   Cues: {d['cue_id'].nunique()}",
        f"Overall mean angle: {muR[0]:.1f}°   Overall R: {muR[1]:.2f}",
        f"Median end-magnitude: {float(d['end_magnitude_m'].median()):.3f} m",
        f"Median latency: {float(d['latency_s'].median()):.2f} s"
    ]
    (out_root / "t2_overall.txt").write_text("\n".join(lines), encoding="utf-8")


def t2_write_H2_H3_split(rec_sel: pd.DataFrame, out_root: Path) -> None:
    """Balanced (SS,WW) → bisector proximity; Imbalanced (SW,WS) → shift toward stronger."""
    r = rec_sel.copy()
    if r.empty:
        (out_root / "t2_H2H3_split.txt").write_text("No Task 2 data.", encoding="utf-8");
        return
    # parse cue labels
    if "cue_label" not in r.columns or r["cue_label"].isna().all():
        # try to recover from simplified labels if needed
        pass
    r["parts"] = r["cue_label"].apply(_parts_from_label)
    r["n_parts"] = r["parts"].apply(lambda p: len(p))
    r = r[r["n_parts"].isin([1, 2])]  # keep singles and two-actuator cues

    # geometry per row
    def _geom(row):
        ang = float(row["end_angle_deg"]) if "end_angle_deg" in row else np.nan
        a1, a2 = _two_card_angles(row["parts"])
        if not np.isfinite(a1) or not np.isfinite(a2):
            return pd.Series({"in_between": np.nan, "bisector_deg": np.nan,
                              "bisector_dev_deg": np.nan, "frac_toward_stronger": np.nan,
                              "combo_kind": ""})
        inb = _minor_arc_contains(ang, a1, a2)
        bis = _bisector_deg(a1, a2)
        dev = _abs_circ_diff(ang, bis)
        # toward stronger only for SW/WS
        items = list(row["parts"].items())
        (loc1, v1), (loc2, v2) = items[0], items[1]
        w1 = 1.0 if v1 == 'S' else 0.5;
        w2 = 1.0 if v2 == 'S' else 0.5
        to_str = CARDINAL_ANGLE[loc1] if w1 >= w2 else CARDINAL_ANGLE[loc2]
        from_w = CARDINAL_ANGLE[loc2] if w1 >= w2 else CARDINAL_ANGLE[loc1]
        frac = _toward_fraction(ang, from_w, to_str) if w1 != w2 else np.nan
        return pd.Series({"in_between": float(inb), "bisector_deg": bis,
                          "bisector_dev_deg": dev, "frac_toward_stronger": frac,
                          "combo_kind": _combo_kind(row["parts"])})

    # need end angles per segment → merge from trial summary if not present
    if "end_angle_deg" not in r.columns:
        raise ValueError("Expected end_angle_deg from summarize_end_vectors().")
    geom = r.apply(_geom, axis=1)
    r = pd.concat([r, geom], axis=1)

    # H2: balanced only
    h2 = r[r["combo_kind"].isin(["SS", "WW"])].copy()

    def _circ_stats(df):
        mu, R = circ_mean_R(df["end_angle_deg"].to_numpy(float)) if len(df) else (np.nan, np.nan)
        cstd = np.degrees(np.sqrt(np.maximum(0.0, -2.0 * np.log(np.clip(R, 1e-12, 1.0))))) if np.isfinite(R) else np.nan
        return pd.Series({"mean_angle_deg": mu, "R": R, "circ_std_deg": cstd, "n": len(df)})

    def _within_22_5_bis(df):
        if df.empty: return np.nan
        b = float(np.nanmedian(df["bisector_deg"]))
        delta = np.abs(((df["end_angle_deg"] - b + 180.0) % 360.0) - 180.0)
        return float(np.mean(delta <= 22.5))

    h2_by_cue = h2.groupby(["cue_id", "cue_label", "combo_kind"]).apply(
        lambda g: pd.concat([_circ_stats(g), pd.Series({
            "frac_in_between": float(np.nanmean(g["in_between"])),
            "bisector_dev_med_deg": float(np.nanmedian(g["bisector_dev_deg"])),
            "frac_within_22_5_of_bisector": _within_22_5_bis(g),
            "latency_median_s": float(np.nanmedian(g["latency_s"])) if "latency_s" in g else np.nan
        })], axis=0)
    ).reset_index()
    (out_root / "t2_H2_balanced_by_cue.csv").write_text(h2_by_cue.to_csv(index=False), encoding="utf-8")

    # H3: imbalanced only
    h3 = r[r["combo_kind"].isin(["SW", "WS"])].copy()

    def _toward_stats(df):
        arr = df["frac_toward_stronger"].to_numpy(float)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0: return pd.Series({"toward_med": np.nan, "toward_iqr": np.nan, "n": 0})
        return pd.Series({"toward_med": float(np.median(arr)),
                          "toward_iqr": float(np.percentile(arr, 75) - np.percentile(arr, 25)),
                          "n": int(arr.size)})

    h3_by_cue = h3.groupby(["cue_id", "cue_label"]).apply(
        lambda g: pd.concat([_circ_stats(g), _toward_stats(g), pd.Series({
            "frac_in_between": float(np.nanmean(g["in_between"])),
            "bisector_dev_med_deg": float(np.nanmedian(g["bisector_dev_deg"])),
            "latency_median_s": float(np.nanmedian(g["latency_s"])) if "latency_s" in g else np.nan
        })], axis=0)
    ).reset_index()
    (out_root / "t2_H3_imbalanced_by_cue.csv").write_text(h3_by_cue.to_csv(index=False), encoding="utf-8")

    # compact medians
    lines = [
        "Task 2 — H2 (balanced SS,WW)",
        f"Trials: {len(h2)}  Cues: {h2['cue_id'].nunique()}",
        f"Median R: {float(h2_by_cue['R'].median()):.2f}",
        f"Median frac in-between: {float(h2_by_cue['frac_in_between'].median()):.2f}",
        f"Median |dev from bisector|: {float(h2_by_cue['bisector_dev_med_deg'].median()):.1f}°",
        f"Median frac within ±22.5° of bisector: {float(h2_by_cue['frac_within_22_5_of_bisector'].median()):.2f}",
        "",
        "Task 2 — H3 (imbalanced SW,WS)",
        f"Trials: {len(h3)}  Cues: {h3['cue_id'].nunique()}",
        f"Median toward-stronger fraction: {float(h3_by_cue['toward_med'].median()):.2f}",
        f"Median |dev from bisector|: {float(h3_by_cue['bisector_dev_med_deg'].median()):.1f}°"
    ]
    (out_root / "t2_H2H3_split_summary.txt").write_text("\n".join(lines), encoding="utf-8")


def t2_write_latency_overview(trial_sum: pd.DataFrame, out_root: Path) -> None:
    d = trial_sum.copy()
    if d.empty:
        (out_root / "t2_latency_overview.txt").write_text("No data.", encoding="utf-8");
        return
    q = d["latency_s"].dropna().to_numpy(float)
    if q.size == 0:
        (out_root / "t2_latency_overview.txt").write_text("No latency values.", encoding="utf-8");
        return
    lines = [
        "Task 2 — Latency overview (threshold crossing)",
        f"n={q.size}  median={np.median(q):.2f}s  IQR={np.percentile(q, 75) - np.percentile(q, 25):.2f}s",
        f"p10={np.percentile(q, 10):.2f}s  p90={np.percentile(q, 90):.2f}s"
    ]
    (out_root / "t2_latency_overview.txt").write_text("\n".join(lines), encoding="utf-8")


# ---------- run ----------
def run(data_root: Path, out_root: Path):
    out_root.mkdir(parents=True, exist_ok=True)
    reports = out_root / "t2_reports"
    reports.mkdir(parents=True, exist_ok=True)

    files = load_task2_files(data_root)
    if not files:
        raise RuntimeError(f"No Task 2 files under {data_root}")
    rec_all = []
    for f in files:
        raw = pd.read_csv(f)
        rec_all.append(recenter_signal_trials(raw))
    rec = pd.concat(rec_all, ignore_index=True) if rec_all else pd.DataFrame()
    rec.to_csv(out_root / "task2_all_signal_segmented.csv", index=False)

    # filter to last 3 segments per participant×cue
    rec_sel = keep_last_k_segments(rec, k=3)
    rec_sel.to_csv(out_root / "task2_last3_per_participant_per_cue.csv", index=False)

    trial_sum = summarize_end_vectors(rec_sel)
    trial_sum.to_csv(out_root / "task2_per_segment_summary_last3.csv", index=False)

    plot_displacement_time_per_segment(rec_sel, out_root)
    plot_displacement_time_grid_mean_sem(rec_sel, out_root / "t2_displacement_vs_time_mean_sem_5x4.png",
                                         nrows=5, ncols=4, dt=0.02)
    plot_trajectories_grid(rec_sel, out_root / "t2_trajectories_grid.png", nrows=5, ncols=4)
    plot_cue_means_all(trial_sum, out_root / "t2_cue_means_all.png")
    plot_xy_grid_all_cues_per_participant(rec_sel, out_root, nrows=5, ncols=4, xlim=(-1.0, 1.0), ylim=(-1.0, 1.0))
    plot_latency_box(trial_sum, out_root / "t2_latency_box.png")
    t2_write_overall(trial_sum, reports)

    rec_for_split = rec_sel.merge(
        summarize_end_vectors(rec_sel),
        on=["participant_id", "session_id", "cue_id", "trial_id", "trial_seg", "cue_label"],
        how="left"
    )
    t2_write_H2_H3_split(rec_for_split, reports)
    t2_write_latency_overview(trial_sum, reports)
    t2_ray_ci = add_rayleigh_and_ci_task2(trial_sum)
    t2_ray_ci.to_csv(out_root / "t2_rayleigh_and_ci_by_cue.csv", index=False)

    return True


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python task2_dynamic_pipeline.py <data_root> <out_root>")
        sys.exit(1)
    run(Path(sys.argv[1]), Path(sys.argv[2]))
