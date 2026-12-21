import glob
import os
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from scipy import stats


def load_edgedata_top_waits(xml_path, top_n=10):
    if not os.path.exists(xml_path):
        return []
    root = ET.parse(xml_path).getroot()
    edge_wait = {}
    edge_speed = {}
    for interval in root.findall("interval"):
        for edge in interval.findall("edge"):
            eid = edge.attrib["id"]
            w = float(edge.attrib.get("waitingTime", 0.0))
            spd = edge.attrib.get("speed", None)
            edge_wait[eid] = edge_wait.get(eid, 0.0) + w
            if spd is not None:
                edge_speed.setdefault(eid, []).append(float(spd) * 3.6)

    ranked = sorted(edge_wait.items(), key=lambda x: x[1], reverse=True)[:top_n]
    return [(eid, w, np.mean(edge_speed.get(eid, [0.0]))) for eid, w in ranked]


def parse_summary_final(xml_path):
    if not os.path.exists(xml_path):
        return None
    root = ET.parse(xml_path).getroot()
    steps = root.findall("step")
    if not steps:
        return None
    last = steps[-1].attrib
    return {
        "loaded": int(last.get("loaded", 0)),
        "inserted": int(last.get("inserted", 0)),
        "running": int(last.get("running", 0)),
        "waiting_buf": int(last.get("waiting", 0)),
        "ended": int(last.get("ended", 0)),
        "halting": int(last.get("halting", 0)),
        "teleports": int(last.get("teleports", 0)),
    }


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.abspath(os.path.join(base_dir, "..", "outputs"))

    base_csv = max(glob.glob(os.path.join(out_dir, "corridor_baseline_metrics*.csv")), key=os.path.getctime)
    marl_csv = max(glob.glob(os.path.join(out_dir, "corridor_marl_eval_metrics*.csv")), key=os.path.getctime)
    df_b, df_m = pd.read_csv(base_csv), pd.read_csv(marl_csv)

    print("=" * 80)
    print("1. STATISTICAL HYPOTHESIS TESTS (720 TIMESTEPS: TOD vs. MARL v2)")
    print("=" * 80)
    for col, label in [
        ("system_total_stopped", "Stopped Vehicles"),
        ("system_mean_speed", "Mean Network Speed"),
        ("system_total_waiting_time", "System Waiting Time"),
    ]:
        t_stat, p_t = stats.ttest_ind(df_b[col], df_m[col], equal_var=False)
        u_stat, p_u = stats.mannwhitneyu(df_b[col], df_m[col], alternative="two-sided")
        sig = "SIGNIFICANT (p < 0.001)" if p_u < 0.001 else f"p_U = {p_u:.4e}"
        print(f"  {label:22s} | Welch t={t_stat:+7.2f} (p={p_t:.2e}) | MW-U p={p_u:.2e} -> {sig}")

    print("\n" + "=" * 80)
    print("2. END-OF-HOUR NETWORK BALANCE (summary.xml at t = 3600s)")
    print("=" * 80)
    for tag, fname in [("TOD Baseline", "corridor_baseline_summary.xml"), ("MARL (PPO)  ", "corridor_marl_summary.xml")]:
        s = parse_summary_final(os.path.join(out_dir, fname))
        if s:
            print(
                f"  {tag} | Loaded:{s['loaded']:5d} | Inserted:{s['inserted']:5d} | "
                f"Completed:{s['ended']:4d} | Active:{s['running']:4d} | "
                f"SpawnBuf:{s['waiting_buf']:4d} | Halted:{s['halting']:4d} | Teleports:{s['teleports']}"
            )

    print("\n" + "=" * 80)
    print("3. TOP 10 WORST WAITING-TIME EDGES UNDER MARL (edgedata.xml)")
    print("=" * 80)
    marl_edges = load_edgedata_top_waits(os.path.join(out_dir, "corridor_marl_edgedata.xml"), top_n=10)
    base_edges = dict((e, w) for e, w, _ in load_edgedata_top_waits(os.path.join(out_dir, "corridor_baseline_edgedata.xml"), top_n=350))
    for eid, mw, mspd in marl_edges:
        bw = base_edges.get(eid, 0.0)
        print(f"  Edge {eid:24s} | MARL Wait: {mw:10.0f}s (avg {mspd:4.1f} km/h) | TOD Wait: {bw:10.0f}s")

    print("\n" + "=" * 80)
    print("4. PER-JUNCTION ACCUMULATED WAITING TIME (TOD vs. MARL)")
    print("=" * 80)
    jcts = [
        ("cluster_1278003886_50422936", "Katubedda"),
        ("cluster_1249855906_599347546", "Borupana"),
        ("cluster_4798898808_7085506293", "Belekkade"),
        ("cluster_334472083_7085495071", "Maliban"),
        ("cluster_10603977996_10603977997", "MtLavinia"),
        ("1533913602", "Dehiwala"),
    ]
    for tid, name in jcts:
        col = f"{tid}_accumulated_waiting_time"
        if col in df_b.columns and col in df_m.columns:
            bw, mw = df_b[col].mean(), df_m[col].mean()
            delta = (mw - bw) / bw * 100.0 if bw else 0.0
            print(f"  {name:12s} | TOD: {bw:9.1f}s | MARL: {mw:9.1f}s | {delta:+7.1f}%")


if __name__ == "__main__":
    main()