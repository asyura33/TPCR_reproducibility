import os
import re
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


TEMP_ORDER = [20.0, 10.0, 0.0, -10.0, -20.0]
MAIN_TEMP_ORDER = [20.0, 0.0, -10.0, -20.0]
TEMP_COLORS = {
    20.0: "#1f77b4",
    10.0: "#17becf",
    0.0: "#2ca02c",
    -10.0: "#ff7f0e",
    -20.0: "#9467bd",
}
REP_MARKERS = {"FAST": "^", "BALANCED": "o", "ENERGY": "s"}
PARAM_ORDER = ["beta_v", "beta_lim", "m_v", "m_c", "m_p", "eta", "Pcold", "Pcap"]


PARAM_DISPLAY = {
    "beta_v":   r"$\beta_v$",
    "beta_lim": r"$\beta_{lim}$",
    "m_v":      r"$m_v$",
    "m_c":      r"$m_c$",
    "m_p":      r"$m_p$",
    "eta":      r"$\eta$",
    "Pcold":    "Pcold",
    "Pcap":     "Pcap",
}

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def set_m1_plot_style():
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "lines.linewidth": 1.35,
        "axes.grid": False,
        "grid.alpha": 0.25,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": True,
    })


def save_fig(fig, out_dir, name, dpi=600):
    ensure_dir(out_dir)
    root = os.path.splitext(name)[0]
    png = os.path.join(out_dir, root + ".png")
    pdf = os.path.join(out_dir, root + ".pdf")
    fig.savefig(png, dpi=dpi, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return png, pdf


def _norm_col(name):
    return re.sub(r"[^a-z0-9]+", "", str(name).lower())


def get_col(df, candidates, required=True):
    if df is None:
        if required:
            raise ValueError(f"dataframe is None; tried columns {candidates}")
        return None
    direct = {str(c): c for c in df.columns}
    for cand in candidates:
        if cand in direct:
            return direct[cand]
    norm = {_norm_col(c): c for c in df.columns}
    for cand in candidates:
        key = _norm_col(cand)
        if key in norm:
            return norm[key]
    if required:
        raise ValueError(f"missing column; tried {candidates}; available={list(df.columns)}")
    return None


def order_temperatures(df, temp_col):
    if df is None or len(df) == 0 or temp_col not in df.columns:
        return df
    out = df.copy()
    out[temp_col] = pd.to_numeric(out[temp_col], errors="coerce")
    out["_temp_order"] = out[temp_col].map({t: i for i, t in enumerate(TEMP_ORDER)}).fillna(999)
    return out.sort_values(["_temp_order", temp_col], ascending=[True, False]).drop(columns=["_temp_order"])


def format_temp_label(T):
    ti = int(round(float(T)))
    return f"−{abs(ti)}°C" if ti < 0 else f"{ti}°C"


def annotate_panel(ax, label):
    ax.text(
        0.015, 0.985, label, transform=ax.transAxes,
        ha="left", va="top", fontsize=10, fontweight="bold",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.78, pad=1.4),
    )


def add_value_labels(ax, xs, ys, fmt="{:.2g}", dy=3, fontsize=7):
    for x, y in zip(xs, ys):
        if pd.notna(y) and np.isfinite(float(y)):
            ax.annotate(
                fmt.format(float(y)), (x, y), textcoords="offset points",
                xytext=(0, dy), ha="center", va="bottom", fontsize=fontsize,
            )


class PlotGenerationLogger:
    def __init__(self, path):
        self.path = path
        self.lines = []
        self.successes = []
        self.skips = []
        self.csvs = []

    def write(self, msg):
        self.lines.append(str(msg))
        print(msg, flush=True)

    def csv(self, name, df):
        if df is None:
            self.csvs.append((name, "missing", []))
            self.write(f"CSV missing/skipped: {name}")
            return
        cols = list(df.columns)
        self.csvs.append((name, "loaded", cols))
        self.write(f"CSV loaded: {name}; columns={cols}")

    def ok(self, name):
        self.successes.append(name)
        self.write(f"OK: {name}")

    def skip(self, name, reason):
        self.skips.append((name, str(reason)))
        self.write(f"WARNING/SKIP: {name}: {reason}")

    def flush(self):
        ensure_dir(os.path.dirname(self.path))
        with open(self.path, "w", encoding="utf-8") as f:
            f.write("tpcr revised plot generation log\n")
            f.write(f"generated_at_epoch={time.time():.3f}\n\n")
            f.write("[csv]\n")
            for name, status, cols in self.csvs:
                f.write(f"{name}: {status}; columns={cols}\n")
            f.write("\n[figures_success]\n")
            for name in self.successes:
                f.write(f"{name}\n")
            f.write("\n[skipped_or_warning]\n")
            for name, reason in self.skips:
                f.write(f"{name}: {reason}\n")
            f.write("\n[stream]\n")
            for line in self.lines:
                f.write(line + "\n")


def _read_csv_optional(table_dir, name, log):
    path = os.path.join(table_dir, name)
    if not os.path.exists(path):
        log.skip(name, "CSV not found")
        log.csv(name, None)
        return None
    try:
        df = pd.read_csv(path)
        log.csv(name, df)
        return df
    except Exception as exc:
        log.skip(name, f"failed to read CSV: {exc}")
        log.csv(name, None)
        return None


def _temp_tag(T):
    ti = int(round(float(T)))
    if ti > 0:
        return f"Tp{ti}"
    if ti < 0:
        return f"Tm{abs(ti)}"
    return "T0"


def _load_all_and_front_tables(table_dir, log):
    samples = {}
    fronts = {}
    for T in TEMP_ORDER:
        all_df = _read_csv_optional(table_dir, f"all_samples_{_temp_tag(T)}.csv", log)
        pf_df = _read_csv_optional(table_dir, f"pareto_front_{_temp_tag(T)}.csv", log)
        if all_df is not None:
            samples[T] = all_df
        if pf_df is not None:
            fronts[T] = pf_df
    return samples, fronts


def _available_temps(frames, four_only=False):
    vals = set()
    for df in frames:
        if df is not None and "T_case" in df.columns:
            vals.update(float(x) for x in pd.to_numeric(df["T_case"], errors="coerce").dropna().unique())
    order = MAIN_TEMP_ORDER if four_only else TEMP_ORDER
    return [t for t in order if t in vals]


def _draw_missing_panel(ax, message):
    ax.axis("off")
    ax.text(0.5, 0.5, message, ha="center", va="center", fontsize=9, color="0.35", wrap=True)


def _gate_loss_arrays(master_df):
    n_all_col = get_col(master_df, ["n_all", "n_samples"], required=False)
    g1_col = get_col(master_df, ["n_gate1_only_fail", "n_gate1_only_fail_y", "gate1_only", "gate1_only_fail", "fail_gate1_only"], required=False)
    g2_col = get_col(master_df, ["n_gate2_only_fail", "n_gate2_only_fail_y", "gate2_only", "gate2_only_fail", "fail_gate2_only"], required=False)
    both_col = get_col(master_df, ["n_both_fail", "n_both_fail_y", "fail_both", "joint_failure", "both_fail"], required=False)
    pass_col = get_col(master_df, ["n_pass_both", "pass_both", "admissible", "pass", "n_admissible"], required=False)
    if n_all_col is None or any(c is None for c in [g1_col, g2_col, both_col, pass_col]):
        return None
    n_all = pd.to_numeric(master_df[n_all_col], errors="coerce").replace(0, np.nan)
    return np.vstack([
        pd.to_numeric(master_df[g1_col], errors="coerce") / n_all,
        pd.to_numeric(master_df[g2_col], errors="coerce") / n_all,
        pd.to_numeric(master_df[both_col], errors="coerce") / n_all,
        pd.to_numeric(master_df[pass_col], errors="coerce") / n_all,
    ])


def plot_deployability_overview_revised(fig_dir, master_df, robust_df, constants, log):
    name = "fig_deployability_overview_2x2_revised"
    try:
        if master_df is None or len(master_df) == 0:
            raise ValueError("tpcr_master_summary.csv unavailable")
        set_m1_plot_style()
        df = order_temperatures(master_df.copy(), "T_case")
        temps = [float(t) for t in df["T_case"]]
        labels = [format_temp_label(t) for t in temps]
        x = np.arange(len(df))
        fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.6), constrained_layout=True)

        ax = axes[0, 0]
        y_col = get_col(df, ["admissible_ratio", "admissible_ratio_mean"])
        y = pd.to_numeric(df[y_col], errors="coerce").to_numpy()
        yerr = None
        if robust_df is not None and len(robust_df) > 0:
            rb = order_temperatures(robust_df.copy(), "T_case").set_index("T_case").reindex(temps)
            mean_col = get_col(rb, ["admissible_ratio_mean"], required=False)
            err_col = get_col(rb, ["admissible_ratio_std"], required=False)
            if mean_col is not None and err_col is not None:
                y = pd.to_numeric(rb[mean_col], errors="coerce").to_numpy()
                yerr = pd.to_numeric(rb[err_col], errors="coerce").to_numpy()
        ax.errorbar(x, y, yerr=yerr, fmt="o-", capsize=3, color=TEMP_COLORS[20.0])
        add_value_labels(ax, x, y, fmt="{:.4f}")
        ax.set_xticks(x); ax.set_xticklabels(labels)
        ax.set_ylabel("Admissible ratio (dimensionless)")
        ax.set_title("Admissible set")
        ax.grid(True, alpha=0.25)
        ax.text(0.03, 0.10, "Cold deployment contracts\nthe admissible set", transform=ax.transAxes, fontsize=8, color="0.25")
        annotate_panel(ax, "(a)")

        ax = axes[0, 1]
        gate_arr = _gate_loss_arrays(df)
        if gate_arr is None:
            _draw_missing_panel(ax, "gate-loss columns not available")
            log.skip(name + " panel b", "gate-loss columns not available")
        else:
            bottom = np.zeros(len(df))
            cats = ["Gate 1 only fail", "Gate 2 only fail", "Fail both gates", "Pass both gates"]
            colors = ["#8c564b", "#d62728", "#7f7f7f", "#2ca02c"]
            for vals, cat, color in zip(gate_arr, cats, colors):
                ax.bar(x, vals * 100.0, bottom=bottom * 100.0, label=cat, color=color, alpha=0.85)
                bottom += vals
            fail_sums = gate_arr[:3, :]
            dom_idx = int(np.nanargmax(np.nanmean(fail_sums, axis=1))) if np.any(np.isfinite(fail_sums)) else 0
            ax.text(0.03, 0.08, f"Dominant rejection:\n{cats[dom_idx]}", transform=ax.transAxes, fontsize=8, color="0.25")
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False)
        ax.set_xticks(x); ax.set_xticklabels(labels)
        ax.set_ylabel("Share of samples (%)")
        ax.set_title("Gate-loss composition")
        ax.grid(True, axis="y", alpha=0.25)
        annotate_panel(ax, "(b)")

        ax = axes[1, 0]
        p_col = get_col(df, ["pareto_size", "pareto_size_mean"])
        pvals = pd.to_numeric(df[p_col], errors="coerce").to_numpy()
        ax.plot(x, pvals, "o-", color=TEMP_COLORS[-20.0])
        add_value_labels(ax, x, pvals, fmt="{:.0f}")
        ax.set_xticks(x); ax.set_xticklabels(labels)
        ax.set_ylabel("Pareto size (count)")
        ax.set_title("Front contraction")
        ax.grid(True, alpha=0.25)
        ax.text(0.03, 0.10, "Fewer deployable\noperating choices", transform=ax.transAxes, fontsize=8, color="0.25")
        annotate_panel(ax, "(c)")

        ax = axes[1, 1]
        t_col = get_col(df, ["knee_time_s", "knee_time_mean_s", "knee_time_mean"])
        e_col = get_col(df, ["knee_Etotal_Wh", "knee_energy_Wh", "knee_Etotal_mean_Wh", "knee_energy_mean"])
        kt = pd.to_numeric(df[t_col], errors="coerce").to_numpy()
        ke = pd.to_numeric(df[e_col], errors="coerce").to_numpy()
        l1 = ax.plot(x, kt, "o-", color=TEMP_COLORS[20.0], label="Knee time")
        ax.set_ylabel("Knee time (s)", color=TEMP_COLORS[20.0])
        ax.tick_params(axis="y", labelcolor=TEMP_COLORS[20.0])
        add_value_labels(ax, x, kt, fmt="{:.1f}")
        ax2 = ax.twinx()
        l2 = ax2.plot(x, ke, "s-", color="#d62728", label="Knee energy")
        ax2.set_ylabel("Knee total energy (Wh)", color="#d62728")
        ax2.tick_params(axis="y", labelcolor="#d62728")
        for xi, yi in zip(x, ke):
            if pd.notna(yi):
                ax2.annotate(f"{yi:.2f}", (xi, yi), textcoords="offset points", xytext=(0, -12), ha="center", fontsize=7)
        ax.set_xticks(x); ax.set_xticklabels(labels)
        ax.set_title("Knee drift")
        ax.grid(True, alpha=0.25)
        ax.text(0.03, 0.12, "Knee shifts toward slower\nand higher-energy regimes", transform=ax.transAxes, fontsize=8, color="0.25")
        ax.legend(l1 + l2, [h.get_label() for h in l1 + l2], loc="upper left", bbox_to_anchor=(0.0, -0.16), ncol=2, frameon=False)
        annotate_panel(ax, "(d)")

        save_fig(fig, fig_dir, name, constants["fig_dpi"])
        log.ok(name + ".png/pdf")
    except Exception as exc:
        log.skip(name, exc)


def plot_retiming_tradeoff_baseline_revised(fig_dir, master_df, reps_df, diag_df, baseline_df, samples_by_T, fronts_by_T, constants, log):
    name = "fig_retiming_tradeoff_baseline_2x2_revised"
    try:
        set_m1_plot_style()
        if reps_df is None:
            raise ValueError("tpcr_representatives_summary.csv unavailable")
        temps = _available_temps([master_df, reps_df], four_only=True) or MAIN_TEMP_ORDER
        fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.1), constrained_layout=True)

        ax = axes[0, 0]
        any_front = False
        for T in temps:
            color = TEMP_COLORS.get(T)
            sdf = samples_by_T.get(T)
            pf = fronts_by_T.get(T)
            if sdf is not None and len(sdf) > 0:
                adm_col = get_col(sdf, ["admissible"], required=False)
                splot = sdf[sdf[adm_col] == 1] if adm_col is not None else sdf
                ax.scatter(splot["time_s"], splot["E_total_Wh"], s=6, alpha=0.09, color=color)
                any_front = True
            if pf is not None and len(pf) > 0:
                pf = pf.sort_values(["time_s", "E_total_Wh"])
                ax.plot(pf["time_s"], pf["E_total_Wh"], "o-", markersize=3, color=color, label=format_temp_label(T))
                if master_df is not None:
                    row = master_df[np.isclose(pd.to_numeric(master_df["T_case"], errors="coerce"), T)]
                    kt_col = get_col(row, ["knee_time_s"], required=False)
                    ke_col = get_col(row, ["knee_Etotal_Wh", "knee_energy_Wh"], required=False)
                    if len(row) > 0 and kt_col and ke_col:
                        ax.scatter(row.iloc[0][kt_col], row.iloc[0][ke_col], marker="*", s=70, color=color, edgecolor="black", linewidth=0.5)
        if not any_front:
            _draw_missing_panel(ax, "admissible sample/Pareto CSVs not available")
            log.skip(name + " panel a", "admissible sample/Pareto CSVs not available")
        ax.set_xlabel("Execution time (s)")
        ax.set_ylabel("Total energy (Wh)")
        ax.set_title("Admissible Pareto fronts")
        ax.text(0.03, 0.08, "same geometric path,\ndifferent retiming", transform=ax.transAxes, fontsize=8, color="0.25")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best", frameon=False)
        annotate_panel(ax, "(a)")

        ax = axes[0, 1]
        r_time = get_col(reps_df, ["time_s"])
        r_energy = get_col(reps_df, ["E_total_Wh", "balanced_energy_Wh"])
        r_rep = get_col(reps_df, ["rep_name", "regime_name"])
        for rep in ["FAST", "BALANCED", "ENERGY"]:
            sub = reps_df[reps_df[r_rep].astype(str).str.upper() == rep]
            for _, row in sub.iterrows():
                T = float(row["T_case"])
                ax.scatter(row[r_time], row[r_energy], marker=REP_MARKERS.get(rep, "o"), s=58,
                           color=TEMP_COLORS.get(T, "0.3"), edgecolor="black", linewidth=0.35,
                           label=rep if T == temps[0] else None)
                if rep == "BALANCED":
                    ax.annotate(format_temp_label(T), (row[r_time], row[r_energy]), textcoords="offset points", xytext=(5, 4), fontsize=7)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Total energy (Wh)")
        ax.set_title("Operating regimes")
        ax.text(0.03, 0.18, "FAST: speed priority\nBALANCED: knee compromise\nENERGY: low-intensity regime", transform=ax.transAxes, fontsize=8, color="0.25")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, frameon=False)
        annotate_panel(ax, "(b)")

        ax = axes[1, 0]
        if baseline_df is None or len(baseline_df) == 0:
            _draw_missing_panel(ax, "baseline comparison not available")
            log.skip(name + " panel c", "baseline comparison not available")
        else:
            method_col = get_col(baseline_df, ["method_family", "method_name"])
            time_col = get_col(baseline_df, ["time_s"])
            ppk_col = get_col(baseline_df, ["Ppk_total_W", "ppk_W"])
            rep_col = get_col(baseline_df, ["regime_name", "method_name"], required=False)
            if rep_col is None:
                tpcr = baseline_df[baseline_df[method_col].astype(str).str.upper().str.contains("TPCR")]
            else:
                tpcr = baseline_df[
                    baseline_df[method_col].astype(str).str.upper().str.contains("TPCR")
                    & baseline_df[rep_col].astype(str).str.upper().str.contains("BALANCED")
                ]
            base = baseline_df[baseline_df[method_col].astype(str).str.upper().str.contains("BASELINE|TOPPRA", regex=True)]
            ax.axhline(constants["Pcap_W"], color="0.25", linestyle="--", linewidth=1.2, label="Pcap")
            if len(tpcr) > 0:
                ax.scatter(tpcr[time_col], tpcr[ppk_col], s=60, marker="o", color=TEMP_COLORS[20.0], edgecolor="black", label="TPCR BALANCED")
                for _, row in tpcr.iterrows():
                    ax.annotate("pass", (row[time_col], row[ppk_col]), textcoords="offset points", xytext=(5, 4), fontsize=7)
            if len(base) > 0:
                ax.scatter(base[time_col], base[ppk_col], s=70, marker="x", color="black", label="TOPP-RA")
                for _, row in base.iterrows():
                    ax.annotate("fail G1/G2", (row[time_col], row[ppk_col]), textcoords="offset points", xytext=(5, 4), fontsize=7)
            ax.text(0.03, 0.88, "TOPP-RA is faster\nbut non-deployable", transform=ax.transAxes, fontsize=8, color="0.25")
            ax.legend(loc="best", frameon=False)
        ax.set_xlabel("Execution time (s)")
        ax.set_ylabel("Peak power (W)")
        ax.set_title("Baseline deployability")
        ax.grid(True, alpha=0.25)
        annotate_panel(ax, "(c)")

        ax = axes[1, 1]
        if diag_df is None or len(diag_df) == 0:
            _draw_missing_panel(ax, "motion-only comparison not available")
            log.skip(name + " panel d", "diagnostic comparisons not available")
        else:
            fam_col = get_col(diag_df, ["comparison_family"], required=False)
            case_col = get_col(diag_df, ["comparison_case", "evaluation"], required=False)
            e_col = get_col(diag_df, ["knee_Etotal_Wh", "knee_energy_Wh"], required=False)
            if fam_col is None or case_col is None or e_col is None:
                _draw_missing_panel(ax, "motion-only comparison not available")
                log.skip(name + " panel d", "motion-only comparison columns not available")
            else:
                sub = diag_df[diag_df[fam_col].astype(str).str.contains("overhead", case=False, na=False)].copy()
                if len(sub) == 0:
                    _draw_missing_panel(ax, "motion-only comparison not available")
                    log.skip(name + " panel d", "with/without overhead rows not available")
                else:
                    piv = sub.pivot_table(index="T_case", columns=case_col, values=e_col, aggfunc="first")
                    piv = piv.reindex([t for t in temps if t in piv.index])
                    x = np.arange(len(piv)); width = 0.34
                    motion_col = next((c for c in piv.columns if "motion" in str(c).lower()), None)
                    full_col = next((c for c in piv.columns if "full" in str(c).lower() or "total" in str(c).lower()), None)
                    if motion_col is not None:
                        ax.bar(x - width / 2, piv[motion_col], width, label="motion-only", color="#7f7f7f")
                    if full_col is not None:
                        ax.bar(x + width / 2, piv[full_col], width, label="full total", color="#d62728")
                    ax.set_xticks(x); ax.set_xticklabels([format_temp_label(t) for t in piv.index])
                    ax.legend(loc="best", frameon=False)
                    ax.text(0.03, 0.88, "Motion-only evaluation\nunderstates deployment demand", transform=ax.transAxes, fontsize=8, color="0.25")
        ax.set_ylabel("Knee energy (Wh)")
        ax.set_title("Energy accounting")
        ax.grid(True, axis="y", alpha=0.25)
        annotate_panel(ax, "(d)")

        save_fig(fig, fig_dir, name, constants["fig_dpi"])
        log.ok(name + ".png/pdf")
    except Exception as exc:
        log.skip(name, exc)


def _metric_col_for_ota(ota_df, metric_key):
    mapping = {
        "admissible_ratio": ["admissible_ratio"],
        "pareto_size": ["pareto_size"],
        "balanced_energy": ["balanced_energy_Wh", "balanced_Etotal_Wh", "E_BAL_Wh", "balanced_total_energy_Wh"],
        "balanced_ppk": ["balanced_ppk_W", "balanced_peak_power_W", "ppk_balanced_W", "Ppk_BAL"],
    }
    return get_col(ota_df, mapping[metric_key], required=False)


def _plot_sensitivity_grid(fig, axes, ota_df, metric_keys, temps, legend_anchor=(0.5, 1.02)):
    params = [p for p in PARAM_ORDER if p in set(ota_df["parameter_name"].astype(str))]
    if not params:
        params = list(ota_df["parameter_name"].astype(str).unique())
    metric_labels = {
        "admissible_ratio": "Admissible ratio\n(dimensionless)",
        "pareto_size": "Pareto size\n(count)",
        "balanced_energy": "E_BAL (Wh)",
        "balanced_ppk": "Ppk,BAL (W)",
    }
    axes_arr = np.asarray(axes)
    if axes_arr.ndim == 1:
        axes_arr = axes_arr.reshape(1, -1)
    nrows, ncols = axes_arr.shape
    handles, labels = [], []
    letters = list("abcdefghijklmnop")
    k = 0
    for r, metric in enumerate(metric_keys):
        col = _metric_col_for_ota(ota_df, metric)
        for c, T in enumerate(temps):
            ax = axes_arr[r, c]
            annotate_panel(ax, f"({letters[k]})")
            k += 1
            if col is None:
                _draw_missing_panel(ax, f"{metric} not available")
                continue
            max_param, max_delta = None, -np.inf
            for param in params:
                sub = ota_df[
                    (ota_df["parameter_name"].astype(str) == param)
                    & np.isclose(pd.to_numeric(ota_df["T_case"], errors="coerce"), T)
                ].copy()
                if len(sub) == 0:
                    continue
                sub = sub.sort_values("perturbation_pct")
                x = pd.to_numeric(sub["perturbation_pct"], errors="coerce")
                y = pd.to_numeric(sub[col], errors="coerce")
                line, = ax.plot(x, y, "o-", markersize=2.8, linewidth=1.05, label=param)
                if param not in labels:
                    handles.append(line); labels.append(param)
                base = y[np.isclose(x, 0.0)]
                if len(base) > 0 and np.isfinite(base.iloc[0]):
                    delta = float(np.nanmax(np.abs(y - base.iloc[0])))
                    if delta > max_delta:
                        max_delta = delta; max_param = param
                    ax.axhline(base.iloc[0], color="0.75", linestyle=":", linewidth=0.8, zorder=0)
                    ax.scatter([0], [base.iloc[0]], color="black", s=12, zorder=5)
            ax.axvline(0, color="0.35", linestyle="--", linewidth=0.8)
            if r == 0:
                ax.set_title(format_temp_label(T))
            if c == 0:
                ax.set_ylabel(metric_labels[metric])
            if r == nrows - 1:
                ax.set_xlabel("Perturbation (%)")
            ax.grid(True, alpha=0.22)
            if max_param is not None and np.isfinite(max_delta):
                ax.text(0.04, 0.08, f"max: {max_param}", transform=ax.transAxes, fontsize=7, color="0.25")
    if handles:
        display_labels = [PARAM_DISPLAY.get(l, l) for l in labels]
        fig.legend(handles, display_labels, loc="upper center", bbox_to_anchor=legend_anchor, ncol=len(labels), frameon=False)


def plot_robustness_sensitivity_revised(fig_dir, ota_df, constants, log):
    if ota_df is None or len(ota_df) == 0:
        for name in ["fig_robustness_sensitivity_4x4_revised", "fig_robustness_sensitivity_2x8_revised", "fig_robustness_sensitivity_2x6_key_revised"]:
            log.skip(name, "tpcr_sensitivity_ota_summary.csv unavailable")
        return
    temps = [t for t in MAIN_TEMP_ORDER if t in set(pd.to_numeric(ota_df["T_case"], errors="coerce"))]
    set_m1_plot_style()
    try:
        fig, axes = plt.subplots(4, len(temps), figsize=(13.6, 10.4), constrained_layout=True)
        _plot_sensitivity_grid(fig, axes, ota_df, ["admissible_ratio", "pareto_size", "balanced_energy", "balanced_ppk"], temps)
        save_fig(fig, fig_dir, "fig_robustness_sensitivity_4x4_revised", constants["fig_dpi"])
        log.ok("fig_robustness_sensitivity_4x4_revised.png/pdf")
    except Exception as exc:
        log.skip("fig_robustness_sensitivity_4x4_revised", exc)

    try:
        fig, axes = plt.subplots(2, 8, figsize=(18.2, 6.6), constrained_layout=True)
        flat_axes = axes.ravel()
        params = [p for p in PARAM_ORDER if p in set(ota_df["parameter_name"].astype(str))]
        handles, labels = [], []
        metrics = ["admissible_ratio", "pareto_size", "balanced_energy", "balanced_ppk"]
        letters = list("abcdefghijklmnop")
        panel_i = 0
        for metric in metrics:
            col = _metric_col_for_ota(ota_df, metric)
            for T in temps:
                ax = flat_axes[panel_i]
                annotate_panel(ax, f"({letters[panel_i]})")
                if col is None:
                    _draw_missing_panel(ax, f"{metric} not available")
                else:
                    for param in params:
                        sub = ota_df[
                            (ota_df["parameter_name"].astype(str) == param)
                            & np.isclose(pd.to_numeric(ota_df["T_case"], errors="coerce"), T)
                        ].sort_values("perturbation_pct")
                        if len(sub) == 0:
                            continue
                        line, = ax.plot(sub["perturbation_pct"], sub[col], "o-", markersize=2.5, linewidth=1.0, label=param)
                        if param not in labels:
                            handles.append(line); labels.append(param)
                    ax.axvline(0, color="0.35", linestyle="--", linewidth=0.8)
                    ax.grid(True, alpha=0.22)
                    ax.set_title(f"{format_temp_label(T)} {metric.replace('_', ' ')}", fontsize=8)
                    if panel_i >= 8:
                        ax.set_xlabel("Perturbation (%)")
                panel_i += 1
        for j in range(panel_i, len(flat_axes)):
            flat_axes[j].axis("off")
        if handles:
            fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=min(6, len(labels)), frameon=False)
        save_fig(fig, fig_dir, "fig_robustness_sensitivity_2x8_revised", constants["fig_dpi"])
        log.ok("fig_robustness_sensitivity_2x8_revised.png/pdf")
    except Exception as exc:
        log.skip("fig_robustness_sensitivity_2x8_revised", exc)

    try:
        fig, axes = plt.subplots(3, len(temps), figsize=(13.6, 7.8), constrained_layout=True)
        _plot_sensitivity_grid(fig, axes, ota_df, ["admissible_ratio", "balanced_energy", "balanced_ppk"], temps)
        save_fig(fig, fig_dir, "fig_robustness_sensitivity_2x6_key_revised", constants["fig_dpi"])
        log.ok("fig_robustness_sensitivity_2x6_key_revised.png/pdf")
    except Exception as exc:
        log.skip("fig_robustness_sensitivity_2x6_key_revised", exc)


def plot_sensitivity_ranking_heatmaps_revised(fig_dir, impact_df, constants, log):
    name = "fig_sensitivity_ranking_heatmaps_2x2_revised"
    try:
        if impact_df is None or len(impact_df) == 0:
            raise ValueError("tpcr_sensitivity_impact_summary.csv unavailable")
        set_m1_plot_style()
        metrics = [
            ("max_abs_delta_admissible_ratio", "max |Δ admissible ratio|"),
            ("max_abs_delta_knee_time_s", "max |Δ knee time| (s)"),
            ("max_abs_delta_balanced_energy_Wh", "max |Δ BALANCED energy| (Wh)"),
            ("max_abs_delta_balanced_ppk_W", "max |Δ BALANCED Ppk| (W)"),
        ]
        fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.8), constrained_layout=True)
        for ax, (col, title), lab in zip(axes.ravel(), metrics, ["(a)", "(b)", "(c)", "(d)"]):
            annotate_panel(ax, lab)
            if col not in impact_df.columns:
                _draw_missing_panel(ax, "not available")
                ax.set_title(title)
                log.skip(name + " " + title, "impact column missing")
                continue
            pivot = impact_df.pivot_table(index="parameter_name", columns="T_case", values=col, aggfunc="first")
            rows = [p for p in PARAM_ORDER if p in pivot.index] + [p for p in pivot.index if p not in PARAM_ORDER]
            cols = [t for t in TEMP_ORDER if t in pivot.columns]
            pivot = pivot.loc[rows, cols]
            arr = pivot.to_numpy(dtype=float)
            im = ax.imshow(arr, aspect="auto")
            ax.set_xticks(np.arange(len(cols))); ax.set_xticklabels([format_temp_label(t) for t in cols])
            ax.set_yticks(np.arange(len(rows))); ax.set_yticklabels([PARAM_DISPLAY.get(r, r) for r in rows])
            ax.set_title(title)
            finite_max = np.nanmax(arr) if np.any(np.isfinite(arr)) else np.nan
            for i in range(arr.shape[0]):
                for j in range(arr.shape[1]):
                    if np.isfinite(arr[i, j]):
                        txt_color = "white" if np.isfinite(finite_max) and arr[i, j] > finite_max * 0.55 else "black"
                        ax.text(j, i, f"{arr[i, j]:.3g}", ha="center", va="center", fontsize=7, color=txt_color)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.suptitle("Parameter-response ranking under bounded one-at-a-time perturbations", fontsize=11)
        save_fig(fig, fig_dir, name, constants["fig_dpi"])
        log.ok(name + ".png/pdf")
    except Exception as exc:
        log.skip(name, exc)


def export_parameter_settings_revised(table_dir, fig_dir, constants, scenarios, log):
    csv_name = "tpcr_parameter_settings_revised.csv"
    try:
        rows = []
        for T in TEMP_ORDER:
            if T not in scenarios:
                continue
            sc = scenarios[T]
            rows.append({
                "temperature_C": T,
                "scenario": sc.get("name", ""),
                "beta_v": sc.get("beta_v", np.nan),
                "beta_lim": sc.get("beta_lim", np.nan),
                "m_v": sc.get("mul_visc", np.nan),
                "m_c": sc.get("mul_coul", np.nan),
                "m_p": sc.get("mul_peak", np.nan),
                "eta": sc.get("eta", np.nan),
                "Pbase_W": constants["P_base_W"],
                "Pcold_W": sc.get("P_cold_W", np.nan),
                "Pcap_W": constants["Pcap_W"],
                "Ebudget_Wh": constants["Ebudget_Wh"],
            })
        df = pd.DataFrame(rows)
        csv_path = os.path.join(table_dir, csv_name)
        df.to_csv(csv_path, index=False)
        log.csv(csv_name, df)
        log.ok(csv_name)

        set_m1_plot_style()
        fig, ax = plt.subplots(figsize=(10.8, 0.56 * len(df) + 1.7))
        ax.axis("off")
        display_df = df.copy()
        display_df["temperature_C"] = display_df["temperature_C"].map(format_temp_label)
        for col in display_df.columns:
            if col not in ["temperature_C", "scenario"]:
                display_df[col] = pd.to_numeric(display_df[col], errors="coerce").map(lambda v: "" if pd.isna(v) else f"{v:.3g}")
        table = ax.table(cellText=display_df.values, colLabels=display_df.columns, loc="center", cellLoc="center")
        table.auto_set_font_size(False)
        table.set_fontsize(7)
        table.scale(1, 1.25)
        ax.set_title("Scenario and deployment settings", pad=10)
        save_fig(fig, fig_dir, "fig_parameter_settings_table_revised", constants["fig_dpi"])
        log.ok("fig_parameter_settings_table_revised.png/pdf")
        return df
    except Exception as exc:
        log.skip(csv_name, exc)
        log.skip("fig_parameter_settings_table_revised", exc)
        return pd.DataFrame()


def generate_reviewer_facing_revised_outputs(table_dir, fig_dir, scenarios, constants):
    ensure_dir(fig_dir)
    log = PlotGenerationLogger(os.path.join(fig_dir, "tpcr_plot_generation_log.txt"))
    log.write(f"table_dir={table_dir}")
    log.write(f"fig_dir={fig_dir}")
    try:
        master_df = _read_csv_optional(table_dir, "tpcr_master_summary.csv", log)
        reps_df = _read_csv_optional(table_dir, "tpcr_representatives_summary.csv", log)
        diag_df = _read_csv_optional(table_dir, "tpcr_diagnostic_comparisons.csv", log)
        ota_df = _read_csv_optional(table_dir, "tpcr_sensitivity_ota_summary.csv", log)
        impact_df = _read_csv_optional(table_dir, "tpcr_sensitivity_impact_summary.csv", log)
        robust_df = _read_csv_optional(table_dir, "tpcr_robustness_summary.csv", log)
        baseline_df = _read_csv_optional(table_dir, "tpcr_baseline_comparison.csv", log)
        samples_by_T, fronts_by_T = _load_all_and_front_tables(table_dir, log)

        export_parameter_settings_revised(table_dir, fig_dir, constants, scenarios, log)
        plot_deployability_overview_revised(fig_dir, master_df, robust_df, constants, log)
        plot_retiming_tradeoff_baseline_revised(fig_dir, master_df, reps_df, diag_df, baseline_df, samples_by_T, fronts_by_T, constants, log)
        plot_robustness_sensitivity_revised(fig_dir, ota_df, constants, log)
        plot_sensitivity_ranking_heatmaps_revised(fig_dir, impact_df, constants, log)
    finally:
        log.flush()
        print("Saved:", log.path, flush=True)
    return log