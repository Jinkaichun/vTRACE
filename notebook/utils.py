
"""
Shared utilities for fixed-distance antigenic MDS analysis.

Contains:
- MATLAB/Python datenum conversion
- common plotting helpers
- bootstrap summary helpers
- phase-parameter naming helpers

The original notebook can keep its numerical workflow unchanged while importing
these shared functions.
"""

from datetime import datetime, timedelta
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import matplotlib.dates as mdates
from matplotlib.lines import Line2D


def fillNaN_columns(data):
    """Fill NaN values in columns"""
    data_interp = data.copy()
    rows, cols = data.shape
    
    for col in range(cols):
        current_col = data[:, col].copy()
        
        # Find first and last non-NaN indices
        non_nan_indices = np.where(~np.isnan(current_col))[0]
        
        if len(non_nan_indices) > 0:
            first_idx = non_nan_indices[0]
            last_idx = non_nan_indices[-1]
            
            # Fill beginning NaNs with 0
            current_col[:first_idx] = 0
            
            # Fill ending NaNs with last value
            current_col[last_idx + 1:] = current_col[last_idx]
            
            # Linear interpolation for middle NaNs
            if len(non_nan_indices) > 1:
                # Use pandas for easier interpolation
                series = pd.Series(current_col)
                series = series.interpolate(method='linear')
                current_col = series.values
        
        data_interp[:, col] = current_col
    
    return data_interp

def birth_calculation(freq, start_freq, days):
    """Calculate birth index for variants"""
    judge = np.zeros_like(freq)
    T, n = freq.shape
    
    for i in range(1, days + 1):
        freq_i = np.roll(freq, i, axis=0)
        judge_i = freq_i > start_freq
        judge_i[:i, :] = 0
        judge = judge + judge_i
    
    birth_index = np.zeros(n, dtype=int)
    for k in range(n):
        indices = np.where(judge[:, k] == days)[0]
        if len(indices) > 0:
            birth_index[k] = indices[0] + 1 -days # Add 1 for 1-based indexing compatibility
    
    return birth_index


def death_calculation(freq, threshold):
    """
    Calculate the death index for each variant.
    
    Parameters:
    - freq: ndarray of shape (T, n), frequencies over time
    - threshold: float, frequency cutoff for "death"
    
    Returns:
    - death_index: ndarray of shape (n,), time index (1-based) when each variant 'dies'
    """
    T, n = freq.shape
    death_index = np.zeros(n, dtype=int)
    
    for k in range(n):
        freq_k = freq[:, k]
        peak_idx = np.argmax(freq_k)
        # Search after peak for first drop below threshold
        below_thresh = np.where(freq_k[peak_idx+1:] < threshold)[0]
        if len(below_thresh) > 0:
            death_index[k] = peak_idx + 1 + below_thresh[0] + 1  # +1 for offset, +1 for 1-based index
    
    return death_index



def datenum_to_datetime(datenum):
    """Convert MATLAB datenum to Python datetime."""
    return datetime.fromordinal(int(datenum)) + timedelta(days=datenum % 1) - timedelta(days=366)


def datetime_to_datenum(dt):
    """Convert Python datetime to MATLAB datenum."""
    mdn = dt + timedelta(days=366)
    frac_seconds = (dt - datetime(dt.year, dt.month, dt.day)).total_seconds() / (24 * 3600)
    return mdn.toordinal() + frac_seconds


def bootstrap_median_ci(x, axis=1):
    """Median and 95% bootstrap interval."""
    med = np.nanmedian(x, axis=axis)
    lo, hi = np.nanpercentile(x, [2.5, 97.5], axis=axis)
    return med, lo, hi


def phase_kde_input(values, phase_mask, phase_id=1):
    """Extract values belonging to a specific phase."""
    values = np.asarray(values)
    phase_mask = np.asarray(phase_mask)
    return values[phase_mask == phase_id]


def setup_ax(ax):
    """Publication style used by sensitivity notebooks."""
    ax.tick_params(direction="out", width=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_three_parameter_lines(ax, x, curves, labels, colors):
    """Plot baseline + two perturbations."""
    for y, label, c in zip(curves, labels, colors):
        ax.plot(x, y, lw=1.8, label=label, color=c)


def parameter_label(name, value):
    if name == "tau_past":
        return rf"$\tau_{{past}}={value}$"
    if name == "d":
        return rf"$d={value}$"
    if name == "freq_threshold":
        return rf"$f_{{threshold}}={value:.2g}$"
    if name == "v_thr":
        return rf"$v_{{thr}}={value}$"
    return f"{name}={value}"

# Bootstrap phase classification
# G_boot shape: (time, bootstrap)

def get_phase_mask(v, v_thr, a_thr,  a_thr_down, min_len=2):
    v = np.asarray(v, dtype=float)
    T = v.size
    if T == 0: 
        return np.array([], int), np.array([], int)
    a = np.empty_like(v); a[0] = 0.0; a[1:] = np.diff(np.log(v))
    cond_up   = (a >  a_thr) & (v > v_thr)
    cond_down = (a < a_thr_down)
    mask = np.zeros(T, int)
    state = 0; adp_start = []
    for t in range(T):
        if state == 0:
            if (cond_up[t]) :
                state = 1; adp_start.append(t)
        elif state == 1:
            if cond_down[t]:
                state = 2
        else:
            if  cond_up[t] :
                state = 1; adp_start.append(t)
            elif v[t] < v_thr:
                state = 0
            else:
                state = 2
        mask[t] = state
    i = 0
    adp_start = np.asarray(adp_start, int)
    while i < T:
        if mask[i] != 1:
            i += 1; continue
        j = i
        while j < T and mask[j] == 1: j += 1            # [i, j): 加速段
        if j - i < min_len:                              # 需要并回
            k = j
            while k < T and mask[k] == 2: k += 1        # [j, k): 紧邻减速段
            prev = mask[i-1] if i > 0 else 0
            mask[i:k] = prev
            if adp_start.size:
                keep = (adp_start < i) | (adp_start >= k)
                adp_start = adp_start[keep]
            i = k
        else:
            i = j
    return mask, adp_start

def get_phase_mask_boot(v_boot, v_thr, a_thr, a_thr_down, min_len=2):
    v_boot = np.asarray(v_boot, float)
    T, B = v_boot.shape
    phase_mask_boot = np.empty((T, B), dtype=np.int8)
    adp_start_boot = []
    for b in range(B):
        mask_b, start_b = get_phase_mask(
            v_boot[:, b], v_thr, a_thr, a_thr_down, min_len=min_len
        )
        phase_mask_boot[:, b] = mask_b
        adp_start_boot.append(start_b)
    # 每个时间点取1000个bootstrap中出现最多的phase
    counts = np.stack(
        [(phase_mask_boot == state).sum(axis=1) for state in (0, 1, 2)],
        axis=1
    )  # (time, 3)
    phase_mask = counts.argmax(axis=1)
    phase_prob = counts / B
    # consensus phase mask 中进入 acceleration(state=1) 的时间点
    adp_start = np.flatnonzero(
        (phase_mask == 1) &
        np.r_[True, phase_mask[:-1] != 1]
    )
    # 每个时间点有多少bootstrap将其识别为 adaptive-phase start
    adp_start_prob = np.zeros(T, float)
    for starts in adp_start_boot:
        adp_start_prob[starts] += 1
    adp_start_prob /= B

    return phase_mask_boot, adp_start_boot, phase_mask, adp_start, phase_prob, adp_start_prob




def plot_vaccine_evaluation(
    dates_eval, A_start_boot, vac_model_A, vac_emp_A, dist_model_A, dist_emp_A,
    colors, seq_lineage, *, fig=None, title=None, window_weeks=30, min_pct=0.05,
    line_base=1, line_scale=8, label_size=7.5, report=True,
    n_phase_cols=2, traj_w=3.6, label_band_w=1.65, bar_gap_w=0.22,
    bar_cell_w=0.28, bar_min_w=0.95, row_h=2.15, row_gap=0.52,
    col_gap=0.95, left_margin=0.55, right_margin=0.22,
    bottom_margin=0.45, top_margin=0.62, tick_size=7, bar_label_size=7.5,
    bar_xtick_size=7, legend_fontsize=11, subplot_adjust=None,
):
    """
    Draw vaccine-evaluation trajectories + phase-specific haplotype barplots.

    Layout:
        - 2 columns x 4 rows when N_A=8
        - in each phase panel: trajectory axis on the left + barplot on the right

    Returns
    -------
    fig : matplotlib.figure.Figure
    axes : dict
        {"traj": traj_axes, "bar": bar_axes}
    details : dict
    """
    dates_eval = pd.DatetimeIndex(dates_eval)
    A_start_boot = np.asarray(A_start_boot)
    vac_model_A, vac_emp_A = np.asarray(vac_model_A), np.asarray(vac_emp_A)
    dist_model_A, dist_emp_A = np.asarray(dist_model_A), np.asarray(dist_emp_A)
    B, N_A = A_start_boot.shape
    T_EVAL = len(dates_eval)

    if not B or not N_A or not T_EVAL:
        raise ValueError("Empty bootstrap, phase, or evaluation time axis.")
    if any(v.shape != (N_A, B, 2) for v in (vac_model_A, vac_emp_A)):
        raise ValueError(f"Vaccine arrays must have shape {(N_A, B, 2)}.")
    if any(d.shape != (N_A, T_EVAL, B) for d in (dist_model_A, dist_emp_A)):
        raise ValueError(f"Distance arrays must have shape {(N_A, T_EVAL, B)}.")
    if np.any(A_start_boot >= T_EVAL) or len(colors) != N_A:
        raise ValueError("Onset indices or phase colors do not match the evaluation arrays.")

    if subplot_adjust is None:
        subplot_adjust = {}

    # ---------- Phase ranges ----------
    phase_start_idx = np.full(N_A, -1, int)
    phase_end_idx = np.full(N_A, -1, int)
    phase_end_date = [None] * N_A

    for a in range(N_A):
        s = A_start_boot[:, a]
        s = s[s >= 0]
        if len(s):
            phase_start_idx[a] = s.min()
            phase_end_date[a] = dates_eval[s.max()] + pd.Timedelta(weeks=window_weeks)
            phase_end_idx[a] = min(T_EVAL, dates_eval.searchsorted(phase_end_date[a], side="right"))

    # ---------- Group top-2 combinations ----------
    grouped = []
    for vac_A, dist_A in ((vac_model_A, dist_model_A), (vac_emp_A, dist_emp_A)):
        result = []
        for a in range(N_A):
            groups = {}
            for b in range(B):
                s, pair = A_start_boot[b, a], vac_A[a, b]
                if s >= 0 and np.all(pair >= 0):
                    groups.setdefault(tuple(sorted(pair)), []).append(b)

            rows = []
            for pair, bb in groups.items():
                pct = len(bb) / B
                if pct < min_pct:
                    continue
                starts = A_start_boot[bb, a]
                s = int(starts[starts >= 0].min())
                rows.append(dict(
                    start=s,
                    pair=pair,
                    pct=pct,
                    y=np.nanmedian(dist_A[a, s:phase_end_idx[a]][:, bb], axis=1)
                ))
            result.append(sorted(rows, key=lambda g: -g["pct"]))
        grouped.append(result)

    grouped_model, grouped_emp = grouped

    # ---------- Convert grouped_model -> haplotype frequency for barplot ----------
    def grouped_to_hap_prob(groups):
        hap = {}
        for g in groups:
            h1, h2 = g["pair"]
            hap[h1] = hap.get(h1, 0) + g["pct"]
            hap[h2] = hap.get(h2, 0) + g["pct"]
        return hap

    bar_info = []
    for a in range(N_A):
        hap = grouped_to_hap_prob(grouped_model[a])
        order = sorted(hap, key=hap.get, reverse=True)
        vals = [hap[h] for h in order]
        labels = [seq_lineage[h] for h in order]
        nbar = len(order)
        bar_w = max(bar_min_w, nbar * bar_cell_w)
        bar_info.append(dict(hap=hap, order=order, vals=vals, labels=labels, nbar=nbar, bar_w=bar_w))

    # ---------- Layout ----------
    n_phase_cols = min(n_phase_cols, N_A)
    n_phase_rows = int(np.ceil(N_A / n_phase_cols))

    # fill by columns: A1-A4 in col 1, A5-A8 in col 2
    col_phase_indices = []
    for c in range(n_phase_cols):
        start = c * n_phase_rows
        stop = min((c + 1) * n_phase_rows, N_A)
        col_phase_indices.append(list(range(start, stop)))

    col_widths = []
    for idxs in col_phase_indices:
        panel_ws = [traj_w + label_band_w + bar_gap_w + bar_info[a]["bar_w"] for a in idxs] if idxs else [traj_w]
        col_widths.append(max(panel_ws))

    fig_w = left_margin + right_margin + sum(col_widths) + col_gap * (n_phase_cols - 1)
    fig_h = bottom_margin + top_margin + n_phase_rows * row_h + (n_phase_rows - 1) * row_gap

    if fig is None:
        fig = plt.figure(figsize=(fig_w, fig_h), dpi=150, layout="none")
    else:
        fig.set_size_inches(fig_w, fig_h)

    # allow small manual override
    left_margin = subplot_adjust.get("left_margin", left_margin)
    right_margin = subplot_adjust.get("right_margin", right_margin)
    bottom_margin = subplot_adjust.get("bottom_margin", bottom_margin)
    top_margin = subplot_adjust.get("top_margin", top_margin)
    row_gap = subplot_adjust.get("row_gap", row_gap)
    col_gap = subplot_adjust.get("col_gap", col_gap)

    traj_axes = np.empty(N_A, dtype=object)
    bar_axes = np.empty(N_A, dtype=object)

    # x positions of each phase column
    x_col_lefts = [left_margin]
    for c in range(1, n_phase_cols):
        x_col_lefts.append(x_col_lefts[-1] + col_widths[c - 1] + col_gap)

    if title is not None:
        fig.text(0.5, 0.992, title, ha="center", va="top", fontsize=12, fontweight="bold")

    all_labels = [[] for _ in range(N_A)]

    # ---------- Draw each phase ----------
    for a in range(N_A):
        col = a // n_phase_rows
        row = a % n_phase_rows

        x_panel = x_col_lefts[col]
        y_bottom = bottom_margin + (n_phase_rows - 1 - row) * (row_h + row_gap)

        traj_ax = fig.add_axes([x_panel / fig_w, y_bottom / fig_h, traj_w / fig_w, row_h / fig_h])
        bar_ax = fig.add_axes([
            (x_panel + traj_w + label_band_w + bar_gap_w) / fig_w,
            y_bottom / fig_h,
            bar_info[a]["bar_w"] / fig_w,
            row_h / fig_h
        ])
        traj_axes[a], bar_axes[a] = traj_ax, bar_ax

        traj_ax.set_title(f"A{a+1}", fontsize=10, fontweight="bold", color=colors[a], loc="left")

        if phase_start_idx[a] < 0:
            traj_ax.text(0.5, 0.5, "No valid bootstrap", transform=traj_ax.transAxes,
                         ha="center", va="center")
            bar_ax.text(0.5, 0.5, "No valid bootstrap", transform=bar_ax.transAxes,
                        ha="center", va="center")
            continue

        # ----- trajectory lines -----
        for col_id, (kind, groups, ls) in enumerate((("V", grouped_model[a], "-"), ("F", grouped_emp[a], "--"))):
            for g in groups:
                s, y, pct = g["start"], g["y"], g["pct"]
                good = np.flatnonzero(np.isfinite(y))
                if not len(good):
                    continue
                x = dates_eval[s:phase_end_idx[a]]
                traj_ax.plot(
                    x, y, color=colors[a], ls=ls,
                    lw=line_base + line_scale * pct, alpha=0.85, zorder=2 + pct
                )
                k = good[-1]
                all_labels[a].append(dict(
                    col=col_id, x=x[k], y=y[k],
                    text=f"{kind}: ({seq_lineage[g['pair'][0]]},{seq_lineage[g['pair'][1]]}) {100*pct:.1f}%"
                ))

        start_date = dates_eval[phase_start_idx[a]]
        traj_ax.set_xlim(start_date, phase_end_date[a])

        if phase_end_date[a] > dates_eval[-1]:
            traj_ax.axvspan(dates_eval[-1], phase_end_date[a], color="0.95", zorder=0)
            traj_ax.axvline(dates_eval[-1], color="0.65", lw=0.8, ls=":", zorder=1)
            traj_ax.text(
                dates_eval[-1], 0.97, "Last observed",
                transform=traj_ax.get_xaxis_transform(),
                fontsize=7, color="0.5", ha="right", va="top"
            )

        ticks = pd.date_range(start_date, phase_end_date[a], freq="7D")
        traj_ax.set_xticks(ticks[::2])
        traj_ax.set_xticks(ticks[1::2], minor=True)
        traj_ax.xaxis.set_major_formatter(mdates.DateFormatter("%y-%m-%d"))
        traj_ax.relim()
        traj_ax.autoscale_view(scalex=False, scaley=True)
        traj_ax.margins(y=0.12)
        traj_ax.set(xlabel="Time", ylabel="Antigenic mismatch")
        traj_ax.xaxis.set_ticks_position("bottom")
        traj_ax.yaxis.set_ticks_position("left")
        traj_ax.tick_params(axis="x", which="major", direction="out", width=0.8,
                            length=4, labelsize=tick_size, labelrotation=50)
        traj_ax.tick_params(axis="x", which="minor", direction="out", width=0.6, length=2.5)
        traj_ax.tick_params(axis="y", direction="out", labelsize=tick_size)
        traj_ax.spines[["top", "right"]].set_visible(False)
        traj_ax.grid(False)

        # ----- barplot -----
        order, vals, labels = bar_info[a]["order"], bar_info[a]["vals"], bar_info[a]["labels"]
        if len(order):
            x = np.arange(len(order))
            bar_ax.bar(
                x, vals, width=0.7, color="0.55", edgecolor="0.35", linewidth=0.8
            )
            bar_ax.set_xticks(x)
            bar_ax.set_xticklabels(labels, rotation=50, ha="right", fontsize=bar_xtick_size)
            bar_ax.set_ylim(0, 1)
            bar_ax.set_ylabel("Frac", fontsize=bar_label_size)
        else:
            bar_ax.text(0.5, 0.5, "No variant", transform=bar_ax.transAxes,
                        ha="center", va="center", fontsize=8)
            bar_ax.set_xticks([])
            bar_ax.set_ylim(0, 1)

        if row == n_phase_rows - 1:
            bar_ax.set_xlabel("Lineages of \n selected variants", fontsize=10)

        bar_ax.xaxis.set_ticks_position("bottom")
        bar_ax.yaxis.set_ticks_position("left")
        bar_ax.tick_params(axis="x", which="major", bottom=True, top=False,
                           direction="out", width=0.8, length=3, labelsize=bar_xtick_size)
        bar_ax.tick_params(axis="y", which="major", left=True, right=False,
                           direction="out", width=0.8, length=3, labelsize=tick_size)
        bar_ax.spines[["top", "right"]].set_visible(False)
        bar_ax.grid(False)

    # ---------- right-side labels for trajectories ----------
    fig.canvas.draw()
    rel_band = label_band_w / traj_w
    x_text_left = 1.02
    x_text_right = 1.02 + 0.55 * rel_band

    for a, ax in enumerate(traj_axes):
        if ax is None:
            continue
        y0_ax, y1_ax = ax.get_ylim()
        for col_id, xpos in ((1, x_text_right), (0, x_text_left)):
            labels = sorted((g for g in all_labels[a] if g["col"] == col_id), key=lambda g: g["y"])
            if not labels:
                continue
            n = len(labels)
            target = np.clip([(g["y"] - y0_ax) / (y1_ax - y0_ax) for g in labels], 0.04, 0.96)
            gap = min(0.08, 0.90 / max(n - 1, 1))
            pos = np.maximum.accumulate(target - np.arange(n) * gap) + np.arange(n) * gap
            pos -= max(0, pos[-1] - 0.96)
            pos += max(0, 0.04 - pos[0])

            for g, yy in zip(labels, pos):
                ax.annotate(
                    g["text"], xy=(g["x"], g["y"]), xycoords="data",
                    xytext=(xpos, yy), textcoords=ax.transAxes,
                    ha="left", va="center", fontsize=label_size, color="black",
                    annotation_clip=False, clip_on=False,
                    bbox=dict(fc="white", ec="none", alpha=0.98, pad=0.15),
                    arrowprops=dict(
                        arrowstyle="-", color="0.55", lw=0.65, relpos=(0, 0.5),
                        connectionstyle="arc3,rad=0", shrinkA=3, shrinkB=2
                    ),
                    zorder=10
                )

    # ---------- legend ----------
    handles = [
        Line2D([0], [0], color="black", lw=2, ls="-", label="Velocity-guided strains"),
        Line2D([0], [0], color="black", lw=2, ls="--", label="Frequency-based strains")
    ]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False,
               fontsize=legend_fontsize, bbox_to_anchor=(0.5, 0.982))

    # ---------- report ----------
    if report:
        for a in range(N_A):
            if phase_start_idx[a] < 0:
                print(f"A{a+1}: no onset")
                continue
            end = phase_end_date[a]
            warning = " [OBSERVATION ENDS EARLY]" if end > dates_eval[-1] else ""
            print(
                f"A{a+1}: {dates_eval[phase_start_idx[a]].date()} to {end.date()}, "
                f"M={len(grouped_model[a])}, E={len(grouped_emp[a])} groups "
                f"(>= {min_pct:.0%}){warning}"
            )

    details = dict(
        phase_start_idx=phase_start_idx,
        phase_end_idx=phase_end_idx,
        phase_end_date=phase_end_date,
        grouped_model=grouped_model,
        grouped_emp=grouped_emp,
        bar_info=bar_info,
        all_labels=all_labels,
    )
    axes = dict(traj=traj_axes, bar=bar_axes)
    return fig, axes, details
