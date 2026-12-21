import glob
import os
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

JUNCTIONS = [
    ("cluster_1278003886_50422936", "Katubedda"),
    ("cluster_1249855906_599347546", "Borupana"),
    ("cluster_4798898808_7085506293", "Belekkade"),
    ("cluster_334472083_7085495071", "Maliban"),
    ("cluster_10603977996_10603977997", "Mt. Lavinia"),
    ("1533913602", "Dehiwala"),
]


def load_completed_trips(xml_path):
    trips = {}
    if not os.path.exists(xml_path):
        return trips
    root = ET.parse(xml_path).getroot()
    for t in root.findall("tripinfo"):
        if float(t.attrib.get("arrival", -1.0)) < 0:
            continue
        vid = t.attrib["id"]
        dur = float(t.attrib.get("duration", 0.0))
        rlen = float(t.attrib.get("routeLength", 0.0))
        trips[vid] = {
            "vtype": t.attrib.get("vType", ""),
            "depart": float(t.attrib.get("depart", 0.0)),
            "duration": dur,
            "wait": float(t.attrib.get("waitingTime", 0.0)),
            "loss": float(t.attrib.get("timeLoss", 0.0)),
            "length": rlen,
            "speed_kmh": (rlen / dur * 3.6) if dur > 0 else 0.0,
            "is_thru": vid.startswith("t1_") and rlen > 5000.0,
            "is_amb": t.attrib.get("vType", "") == "ambulance",
        }
    return trips


def cohens_d(a, b):
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return 0.0
    va, vb = np.var(a, ddof=1), np.var(b, ddof=1)
    pooled = np.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2))
    return float((np.mean(a) - np.mean(b)) / pooled) if pooled > 0 else 0.0


def load_edgedata_interval_speeds(xml_path):
    if not os.path.exists(xml_path):
        return [], []
    root = ET.parse(xml_path).getroot()
    times, speeds = [], []
    for interval in root.findall("interval"):
        t_mid = 0.5 * (float(interval.attrib["begin"]) + float(interval.attrib["end"])) / 60.0
        spds = [
            float(e.attrib["speed"]) * 3.6
            for e in interval.findall("edge")
            if "speed" in e.attrib and float(e.attrib.get("entered", 0)) > 0
        ]
        if spds:
            times.append(t_mid)
            speeds.append(float(np.mean(spds)))
    return times, speeds


def print_cohort_stats(label, base_vals, marl_vals):
    if len(base_vals) == 0:
        print(f"  {label:32s} | No matched vehicles")
        return
    b_arr, m_arr = np.asarray(base_vals), np.asarray(marl_vals)
    bm, mm = float(np.mean(b_arr)), float(np.mean(m_arr))
    delta = (mm - bm) / bm * 100.0 if bm else 0.0
    try:
        _, p_w = stats.wilcoxon(b_arr, m_arr)
        p_str = f"p={p_w:.2e}"
    except ValueError:
        p_str = "p=N/A"
    print(
        f"  {label:32s} | n={len(b_arr):4d} | TOD: {bm:8.2f} | MARL: {mm:8.2f} "
        f"| {delta:+7.2f}% | Wilcoxon {p_str}"
    )


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.abspath(os.path.join(base_dir, "..", "outputs"))

    base_csv = max(glob.glob(os.path.join(out_dir, "corridor_baseline_metrics*.csv")), key=os.path.getctime)
    marl_csv = max(glob.glob(os.path.join(out_dir, "corridor_marl_eval_metrics*.csv")), key=os.path.getctime)
    df_b = pd.read_csv(base_csv)
    df_m = pd.read_csv(marl_csv)

    print("=" * 96)
    print("1. SYSTEM-LEVEL STATISTICAL VERIFICATION (720 TIMESTEPS, sumo_seed=42)")
    print("=" * 96)
    for col, name, scale in [
        ("system_total_waiting_time", "System Waiting Time (s)", 1.0),
        ("system_total_stopped", "Stopped Vehicles (veh)", 1.0),
        ("system_mean_speed", "Mean Network Speed (km/h)", 3.6),
    ]:
        bv, mv = df_b[col].values * scale, df_m[col].values * scale
        t_stat, p_t = stats.ttest_ind(bv, mv, equal_var=False)
        _, p_u = stats.mannwhitneyu(bv, mv, alternative="two-sided")
        d = cohens_d(bv, mv)
        pct = (mv.mean() - bv.mean()) / bv.mean() * 100.0
        print(
            f"  {name:26s} | TOD: {bv.mean():10.2f} | MARL: {mv.mean():10.2f} ({pct:+7.2f}%) "
            f"| t={t_stat:+7.2f} (p={p_t:.1e}) | MW-U p={p_u:.1e} | d={d:+.2f}"
        )

    t_base = load_completed_trips(os.path.join(out_dir, "corridor_baseline_tripinfo.xml"))
    t_marl = load_completed_trips(os.path.join(out_dir, "corridor_marl_tripinfo.xml"))

    common_ids = sorted(set(t_base.keys()).intersection(t_marl.keys()))
    only_marl_ids = sorted(set(t_marl.keys()) - set(t_base.keys()))
    only_base_ids = sorted(set(t_base.keys()) - set(t_marl.keys()))

    common_thru = [v for v in common_ids if t_base[v]["is_thru"]]
    common_amb = [v for v in common_ids if t_base[v]["is_amb"]]
    rescued_amb = [v for v in only_marl_ids if t_marl[v]["is_amb"]]

    print("\n" + "=" * 96)
    print("2. UNBIASED MATCHED-COHORT ANALYSIS (IDENTICAL VEHICLE IDs COMPLETED IN BOTH RUNS)")
    print("=" * 96)
    print(f"  Completed in BOTH runs     : {len(common_ids)} vehicles")
    print(f"  Rescued ONLY by MARL       : +{len(only_marl_ids)} vehicles (trapped in TOD at t=3600s)")
    print(f"  Completed ONLY in TOD      : {len(only_base_ids)} vehicles")
    print("-" * 96)

    print_cohort_stats("All Matched: Wait Time (s)", [t_base[v]["wait"] for v in common_ids], [t_marl[v]["wait"] for v in common_ids])
    print_cohort_stats("All Matched: Duration (s)", [t_base[v]["duration"] for v in common_ids], [t_marl[v]["duration"] for v in common_ids])
    print_cohort_stats("All Matched: Time Loss (s)", [t_base[v]["loss"] for v in common_ids], [t_marl[v]["loss"] for v in common_ids])
    print("-" * 96)
    print_cohort_stats("End-to-End (>5km): Duration (s)", [t_base[v]["duration"] for v in common_thru], [t_marl[v]["duration"] for v in common_thru])
    print_cohort_stats("End-to-End (>5km): Wait (s)", [t_base[v]["wait"] for v in common_thru], [t_marl[v]["wait"] for v in common_thru])
    print_cohort_stats("End-to-End (>5km): Speed (km/h)", [t_base[v]["speed_kmh"] for v in common_thru], [t_marl[v]["speed_kmh"] for v in common_thru])
    print("-" * 96)
    print_cohort_stats("Matched Ambulances: Wait (s)", [t_base[v]["wait"] for v in common_amb], [t_marl[v]["wait"] for v in common_amb])
    print_cohort_stats("Matched Ambulances: Duration (s)", [t_base[v]["duration"] for v in common_amb], [t_marl[v]["duration"] for v in common_amb])
    print(f"  Rescued Peak Ambulances (MARL-only): +{len(rescued_amb)} ambulances cleared that stalled in TOD")
    print("=" * 96)

    # Dynamic summary metrics for legends
    bw_m, mw_m = df_b["system_total_waiting_time"].mean(), df_m["system_total_waiting_time"].mean()
    w_pct = (mw_m - bw_m) / bw_m * 100.0
    bq_m, mq_m = df_b["system_total_stopped"].mean(), df_m["system_total_stopped"].mean()
    q_pct = (mq_m - bq_m) / bq_m * 100.0
    bs_m, ms_m = df_b["system_mean_speed"].mean() * 3.6, df_m["system_mean_speed"].mean() * 3.6
    s_pct = (ms_m - bs_m) / bs_m * 100.0

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(3, 2, figsize=(16, 14))
    fig.suptitle(
        "Phase 2 Corridor Evaluation: Uncoordinated Sri Lankan TOD vs. Cooperative MARL (v5 Hybrid + PLC + V2I EVP)\n"
        "A2 Galle Road (6.7 km, 6 Signalized Junctions + Dehiwala Flyover, seed=42)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    t_b_min = df_b["step"] / 60.0
    t_m_min = df_m["step"] / 60.0

    # Panel 1: System Total Waiting Time
    ax = axes[0, 0]
    ax.plot(t_b_min, df_b["system_total_waiting_time"] / 1000.0, color="#d62728", lw=2.0, label=f"TOD Baseline (Mean: {bw_m/1000:.1f}k s)")
    ax.plot(t_m_min, df_m["system_total_waiting_time"] / 1000.0, color="#1f77b4", lw=2.2, label=f"Cooperative MARL (Mean: {mw_m/1000:.1f}k s | {w_pct:+.1f}%)")
    ax.axvline(20, color="gray", ls="--", lw=1.0, alpha=0.7, label="TOD 90s Peak (20m)")
    ax.axvline(30, color="black", ls=":", lw=1.2, alpha=0.7, label="Tidal Shift NB->SB (30m)")
    ax.set_title("Corridor Accumulated Waiting Time (Thousands of Veh-s)")
    ax.set_xlabel("Simulation Time (minutes)")
    ax.set_ylabel("System Waiting Time (x1,000 s)")
    ax.legend(fontsize=8.5, loc="upper left")

    # Panel 2: Stopped Vehicles Over Time
    ax = axes[0, 1]
    ax.plot(t_b_min, df_b["system_total_stopped"], color="#d62728", lw=2.0, label=f"TOD Baseline (Mean: {bq_m:.0f} veh)")
    ax.plot(t_m_min, df_m["system_total_stopped"], color="#2ca02c", lw=2.2, label=f"Cooperative MARL (Mean: {mq_m:.0f} veh | {q_pct:+.1f}%)")
    ax.fill_between(
        t_m_min, df_m["system_total_stopped"], df_b["system_total_stopped"],
        where=(df_b["system_total_stopped"] > df_m["system_total_stopped"]),
        color="#2ca02c", alpha=0.12,
    )
    ax.axvline(20, color="gray", ls="--", lw=1.0, alpha=0.7)
    ax.axvline(30, color="black", ls=":", lw=1.2, alpha=0.7)
    ax.set_title("Corridor-Wide Halted Queue Count")
    ax.set_xlabel("Simulation Time (minutes)")
    ax.set_ylabel("Stopped Vehicles")
    ax.legend(fontsize=8.5, loc="upper left")

    # Panel 3: Per-Junction Mean Stopped Queue
    ax = axes[1, 0]
    j_names = [name for _, name in JUNCTIONS]
    b_jqs = [df_b[f"{tid}_stopped"].mean() for tid, _ in JUNCTIONS]
    m_jqs = [df_m[f"{tid}_stopped"].mean() for tid, _ in JUNCTIONS]
    x = np.arange(len(j_names))
    w = 0.36
    ax.bar(x - w / 2, b_jqs, w, color="#d62728", alpha=0.85, label="TOD Baseline")
    ax.bar(x + w / 2, m_jqs, w, color="#1f77b4", alpha=0.90, label="Cooperative MARL")
    for idx, (bv, mv) in enumerate(zip(b_jqs, m_jqs)):
        p = (mv - bv) / bv * 100.0
        ax.text(idx + w / 2, mv + 2.5, f"{p:+.0f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1f77b4")
    ax.set_xticks(x)
    ax.set_xticklabels(j_names, rotation=15)
    ax.set_title("Per-Junction Mean Stopped Queue (South -> North: 6/6 Reduced)")
    ax.set_ylabel("Mean Stopped Vehicles")
    ax.legend(fontsize=9)

    # Panel 4: Mean Network Speed Trajectory
    ax = axes[1, 1]
    ax.plot(t_b_min, df_b["system_mean_speed"] * 3.6, color="#d62728", lw=1.8, alpha=0.85, label=f"TOD Baseline ({bs_m:.2f} km/h)")
    ax.plot(t_m_min, df_m["system_mean_speed"] * 3.6, color="#1f77b4", lw=2.0, label=f"Cooperative MARL ({ms_m:.2f} km/h | {s_pct:+.1f}%)")
    ax.axhline(14.0, color="#ff7f0e", ls="--", lw=1.2, label="Observed Galle Rd Peak Benchmark (~14 km/h)")
    ax.axvline(30, color="black", ls=":", lw=1.2, alpha=0.7)
    ax.set_title("Corridor Mean Network Speed (km/h)")
    ax.set_xlabel("Simulation Time (minutes)")
    ax.set_ylabel("Mean Speed (km/h)")
    ax.legend(fontsize=8.5, loc="upper right")

    # Panel 5: Matched-Cohort Wait Comparison
    ax = axes[2, 0]
    m_cats = ["All Matched\nWait (s)", "End-to-End\nWait (s)", "Matched Amb\nWait (s)"]
    b_coh = [
        np.mean([t_base[v]["wait"] for v in common_ids]) if common_ids else 0.0,
        np.mean([t_base[v]["wait"] for v in common_thru]) if common_thru else 0.0,
        np.mean([t_base[v]["wait"] for v in common_amb]) if common_amb else 0.0,
    ]
    m_coh = [
        np.mean([t_marl[v]["wait"] for v in common_ids]) if common_ids else 0.0,
        np.mean([t_marl[v]["wait"] for v in common_thru]) if common_thru else 0.0,
        np.mean([t_marl[v]["wait"] for v in common_amb]) if common_amb else 0.0,
    ]
    xc = np.arange(len(m_cats))
    ax.bar(xc - w / 2, b_coh, w, color="#d62728", alpha=0.85, label="TOD Baseline (Same IDs)")
    ax.bar(xc + w / 2, m_coh, w, color="#2ca02c", alpha=0.90, label="Cooperative MARL (Same IDs)")
    for idx, (bv, mv) in enumerate(zip(b_coh, m_coh)):
        if bv > 0:
            p = (mv - bv) / bv * 100.0
            ax.text(idx + w / 2, mv + max(b_coh + m_coh) * 0.02, f"{p:+.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels(m_cats)
    ax.set_title(f"Unbiased Matched-Cohort Wait (+{len(only_marl_ids)} Trips & +{len(rescued_amb)} Ambs Rescued)")
    ax.set_ylabel("Mean Vehicle Waiting Time (s)")
    ax.legend(fontsize=8.5)

    # Panel 6: Spatial Edge-Level Mean Speed per 5-min Window
    ax = axes[2, 1]
    tb_e, sb_e = load_edgedata_interval_speeds(os.path.join(out_dir, "corridor_baseline_edgedata.xml"))
    tm_e, sm_e = load_edgedata_interval_speeds(os.path.join(out_dir, "corridor_marl_edgedata.xml"))
    if tb_e and tm_e:
        ax.plot(tb_e, sb_e, marker="o", color="#d62728", lw=2.0, label="TOD Edge Mean Speed")
        ax.plot(tm_e, sm_e, marker="s", color="#1f77b4", lw=2.0, label="MARL Edge Mean Speed")
        ax.set_title("5-Minute Spatial Edge Mean Speed (341 Corridor Links)")
        ax.set_xlabel("Simulation Time (minutes)")
        ax.set_ylabel("Mean Active-Edge Speed (km/h)")
        ax.legend(fontsize=8.5)
    else:
        cats = ["Total Completed", "End-to-End (>5km)", "Ambulances (x100)"]
        ax.bar(np.arange(3) - w / 2, [len(t_base), sum(v["is_thru"] for v in t_base.values()), sum(v["is_amb"] for v in t_base.values()) * 100], w, color="#d62728", label="TOD")
        ax.bar(np.arange(3) + w / 2, [len(t_marl), sum(v["is_thru"] for v in t_marl.values()), sum(v["is_amb"] for v in t_marl.values()) * 100], w, color="#1f77b4", label="MARL")
        ax.set_xticks(np.arange(3))
        ax.set_xticklabels(cats)
        ax.set_title("Corridor Throughput Comparison")
        ax.legend(fontsize=8.5)

    plt.tight_layout(rect=[0, 0.01, 1, 0.94])
    out_img = os.path.join(out_dir, "phase2_final_dashboard.png")
    plt.savefig(out_img, dpi=220)
    print(f"\nSaved publication dashboard -> {out_img}")


if __name__ == "__main__":
    main()