import glob
import os
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import torch
from ray.rllib.core.rl_module import RLModule

from corridor_marl_env import (
    CORRIDOR_ORDER,
    JUNCTION_LABELS,
    GalleCorridorMARLEnv,
)

if "SUMO_HOME" not in os.environ:
    os.environ["SUMO_HOME"] = "/usr/share/sumo"


def parse_tripinfo_metrics(tripinfo_path):
    if not os.path.exists(tripinfo_path):
        return None
    root = ET.parse(tripinfo_path).getroot()
    all_dur, all_wait, all_loss = [], [], []
    amb_dur, amb_wait, amb_loss = [], [], []
    thru_dur, thru_speed = [], []

    for trip in root.findall("tripinfo"):
        if float(trip.attrib.get("arrival", -1.0)) < 0:
            continue
        vtype = trip.attrib.get("vType", "")
        tid = trip.attrib.get("id", "")
        dur = float(trip.attrib.get("duration", 0.0))
        wait = float(trip.attrib.get("waitingTime", 0.0))
        loss = float(trip.attrib.get("timeLoss", 0.0))
        rlen = float(trip.attrib.get("routeLength", 0.0))

        all_dur.append(dur)
        all_wait.append(wait)
        all_loss.append(loss)

        if vtype == "ambulance":
            amb_dur.append(dur)
            amb_wait.append(wait)
            amb_loss.append(loss)

        if tid.startswith("t1_") and rlen > 5000.0 and dur > 0:
            thru_dur.append(dur)
            thru_speed.append((rlen / dur) * 3.6)

    return {
        "completed": len(all_dur),
        "mean_dur": float(np.mean(all_dur)) if all_dur else 0.0,
        "mean_wait": float(np.mean(all_wait)) if all_wait else 0.0,
        "mean_loss": float(np.mean(all_loss)) if all_loss else 0.0,
        "thru_count": len(thru_dur),
        "thru_time": float(np.mean(thru_dur)) if thru_dur else 0.0,
        "thru_speed": float(np.mean(thru_speed)) if thru_speed else 0.0,
        "amb_count": len(amb_dur),
        "amb_wait": float(np.mean(amb_wait)) if amb_wait else 0.0,
        "amb_p95_wait": float(np.percentile(amb_wait, 95)) if amb_wait else 0.0,
        "amb_loss": float(np.mean(amb_loss)) if amb_loss else 0.0,
    }


def check_training_curve(train_csv_dir):
    csvs = sorted(glob.glob(os.path.join(train_csv_dir, "*.csv")), key=os.path.getctime)
    if not csvs:
        print("\n[Training Curve] No training episode CSVs found.")
        return

    ep_waits, ep_stops = [], []
    for path in csvs:
        try:
            df = pd.read_csv(path)
            if "system_total_waiting_time" in df.columns and len(df) > 100:
                ep_waits.append(df["system_total_waiting_time"].mean())
                ep_stops.append(df["system_total_stopped"].mean())
        except Exception:
            continue

    n = len(ep_waits)
    if n < 6:
        print(f"\n[Training Curve] Only {n} complete episode CSVs logged.")
        return

    k = min(5, max(2, n // 5))
    first_w = np.mean(ep_waits[:k])
    mid_w = np.mean(ep_waits[n // 2 - k // 2 : n // 2 + k // 2 + 1])
    last_w = np.mean(ep_waits[-k:])
    first_s, last_s = np.mean(ep_stops[:k]), np.mean(ep_stops[-k:])
    best_ep = int(np.argmin(ep_waits)) + 1

    print("\n" + "=" * 78)
    print(f"TRAINING CONVERGENCE CHECK ({n} logged episodes in marl_train_logs/)")
    print("=" * 78)
    print(f"Mean System Waiting Time -> First {k} eps: {first_w:10.1f}s | Mid: {mid_w:10.1f}s | Last {k} eps: {last_w:10.1f}s")
    print(f"Mean Stopped Vehicles    -> First {k} eps: {first_s:10.1f}  | Last {k} eps: {last_s:10.1f}")
    print(f"Best Episode During Train: Episode #{best_ep}/{n} (Mean Wait: {min(ep_waits):.1f}s, Avg Stopped: {ep_stops[best_ep-1]:.1f})")


def evaluate_corridor(use_gui=False):
    base_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(base_dir, ".."))
    os.chdir(project_root)

    output_dir = os.path.join(project_root, "outputs")
    checkpoint_dir = os.path.join(output_dir, "corridor_marl_v5_final")
    train_csv_dir = os.path.join(output_dir, "marl_train_logs")

    if not os.path.exists(checkpoint_dir):
        print(f"Error: Checkpoint not found at {checkpoint_dir}")
        return

    net_path = os.path.join(project_root, "envs", "galle_corridor.net.xml")
    rou_path = os.path.join(project_root, "envs", "galle_corridor.rou.xml")
    out_csv = os.path.join(output_dir, "corridor_marl_eval_metrics")
    tripinfo_rel = "outputs/corridor_marl_tripinfo.xml"
    tripinfo_abs = os.path.join(project_root, tripinfo_rel)

    for f in glob.glob(out_csv + "*.csv"):
        try:
            os.remove(f)
        except OSError:
            pass
    if os.path.exists(tripinfo_abs):
        os.remove(tripinfo_abs)

    det_xml_rel = "outputs/corridor_marl_detectors.add.xml"
    det_xml_abs = os.path.join(project_root, det_xml_rel)
    with open(det_xml_abs, "w", encoding="utf-8") as df_xml:
        df_xml.write(
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<additional>\n'
            '    <edgeData id="corridor_spatial" freq="300" '
            'file="corridor_marl_edgedata.xml" excludeEmpty="true"/>\n'
            '</additional>\n'
        )

    print(f"Loading 6 PyTorch RLModules directly from: {checkpoint_dir}")
    rl_root = Path(checkpoint_dir) / "learner_group" / "learner" / "rl_module"
    rl_modules = {tid: RLModule.from_checkpoint(rl_root / tid) for tid in CORRIDOR_ORDER}

    sumo_extra = (
        f"--tripinfo-output {tripinfo_rel} "
        "--tripinfo-output.write-unfinished true "
        "--summary-output outputs/corridor_marl_summary.xml "
        "--statistic-output outputs/corridor_marl_stats.xml "
        f"--additional-files {det_xml_rel} "
        "--collision.action none"
    )
    eval_env_cfg = {
        "net_file": net_path,
        "route_file": rou_path,
        "out_csv_name": out_csv,
        "use_gui": use_gui,
        "num_seconds": 3600,
        "delta_time": 5,
        "min_green": 15,
        "yellow_time": 2,
        "sumo_seed": 42,
        "overload_thresh": 0.80,
        "additional_sumo_cmd": sumo_extra,
    }

    print("=" * 78)
    print("RUNNING DETERMINISTIC MARL EVALUATION (v5 Hybrid + PLC + V2I EVP)")
    print("=" * 78)

    env = GalleCorridorMARLEnv(eval_env_cfg)
    obs, _ = env.reset()
    done = False
    step = 0
    total_rewards = {tid: 0.0 for tid in CORRIDOR_ORDER}

    # --- 1. while not done loop with enable_evp=True ---
    while not done:
        actions = {}
        with torch.no_grad():
            for tid in CORRIDOR_ORDER:
                obs_tensor = torch.tensor(obs[tid], dtype=torch.float32).unsqueeze(0)
                fwd_out = rl_modules[tid].forward_inference({"obs": obs_tensor})
                logits = fwd_out["action_dist_inputs"]
                act = int(torch.argmax(logits, dim=-1).item())
                act, _ = env.apply_plc_guard(tid, act, enable_evp=True)
                actions[tid] = act

        obs, rewards, terminateds, truncateds, _ = env.step(actions)
        for tid in CORRIDOR_ORDER:
            total_rewards[tid] += rewards[tid]

        done = bool(terminateds.get("__all__", False) or truncateds.get("__all__", False))
        step += 1
        if step % 120 == 0:
            print(f"  Progress: {step * 5:4d} / 3600 s evaluated...")

    plc_total = sum(env.gb[tid]["plc_overrides"] for tid in CORRIDOR_ORDER)
    evp_total = sum(env.gb[tid]["evp_overrides"] for tid in CORRIDOR_ORDER)
    print(f"\nDeployment Interlocks -> PLC_Overrides: {plc_total} | EVP_Overrides: {evp_total}")

    # --- 2. Flush CSV & Glass-Box report (no algo.stop() / ray.shutdown()) ---
    env.save_csv(out_csv, 1)
    env.print_glassbox_report()
    env.close()

    base_csvs = glob.glob(os.path.join(output_dir, "corridor_baseline_metrics*.csv"))
    marl_csvs = glob.glob(out_csv + "*.csv")
    if not base_csvs or not marl_csvs:
        print("Error: Could not find both baseline and MARL evaluation CSVs.")
        return

    df_base = pd.read_csv(max(base_csvs, key=os.path.getctime))
    df_marl = pd.read_csv(max(marl_csvs, key=os.path.getctime))

    def pct_delta(base_v, marl_v):
        return ((marl_v - base_v) / base_v * 100.0) if base_v else 0.0

    bw, mw = df_base["system_total_waiting_time"].mean(), df_marl["system_total_waiting_time"].mean()
    bq, mq = df_base["system_total_stopped"].mean(), df_marl["system_total_stopped"].mean()
    bp99 = np.percentile(df_base["system_total_waiting_time"], 99)
    mp99 = np.percentile(df_marl["system_total_waiting_time"], 99)
    bs, ms = df_base["system_mean_speed"].mean() * 3.6, df_marl["system_mean_speed"].mean() * 3.6

    # --- 3. Updated header print string ---
    print("\n" + "=" * 78)
    print("PHASE 2 CORRIDOR BENCHMARK: UNCOORDINATED TOD vs. MARL (v5 Hybrid + PLC + V2I EVP)")
    print("=" * 78)
    print(f"{'Metric':34s} | {'TOD Baseline':>13s} | {'MARL (PPO)':>13s} | {'Change':>9s}")
    print("-" * 78)
    print(f"{'Mean System Waiting Time (s)':34s} | {bw:13.2f} | {mw:13.2f} | {pct_delta(bw, mw):+8.2f}%")
    print(f"{'P99 Tail Waiting Time (s)':34s} | {bp99:13.2f} | {mp99:13.2f} | {pct_delta(bp99, mp99):+8.2f}%")
    print(f"{'Mean Stopped Vehicles':34s} | {bq:13.2f} | {mq:13.2f} | {pct_delta(bq, mq):+8.2f}%")
    print(f"{'Mean Network Speed (km/h)':34s} | {bs:13.2f} | {ms:13.2f} | {pct_delta(bs, ms):+8.2f}%")

    base_trip = parse_tripinfo_metrics(os.path.join(output_dir, "corridor_baseline_tripinfo.xml"))
    marl_trip = parse_tripinfo_metrics(tripinfo_abs)
    if base_trip and marl_trip:
        print("-" * 78)
        print(f"{'Completed Trips (All)':34s} | {base_trip['completed']:13d} | {marl_trip['completed']:13d} | {pct_delta(base_trip['completed'], marl_trip['completed']):+8.2f}%")
        print(f"{'Completed End-to-End (>5km)':34s} | {base_trip['thru_count']:13d} | {marl_trip['thru_count']:13d} | {pct_delta(base_trip['thru_count'], marl_trip['thru_count']):+8.2f}%")
        print(f"{'End-to-End Travel Time (s)':34s} | {base_trip['thru_time']:13.2f} | {marl_trip['thru_time']:13.2f} | {pct_delta(base_trip['thru_time'], marl_trip['thru_time']):+8.2f}%")
        print(f"{'Completed Ambulances':34s} | {base_trip['amb_count']:13d} | {marl_trip['amb_count']:13d} | {pct_delta(base_trip['amb_count'], marl_trip['amb_count']):+8.2f}%")
        print(f"{'Ambulance Mean Wait Time (s)':34s} | {base_trip['amb_wait']:13.2f} | {marl_trip['amb_wait']:13.2f} | {pct_delta(base_trip['amb_wait'], marl_trip['amb_wait']):+8.2f}%")
        print(f"{'Ambulance P95 Wait Time (s)':34s} | {base_trip['amb_p95_wait']:13.2f} | {marl_trip['amb_p95_wait']:13.2f} | {pct_delta(base_trip['amb_p95_wait'], marl_trip['amb_p95_wait']):+8.2f}%")

    print("\n" + "-" * 78)
    print("PER-JUNCTION MEAN STOPPED QUEUE COMPARISON (South -> North)")
    print("-" * 78)
    for tid in CORRIDOR_ORDER:
        col = f"{tid}_stopped"
        if col in df_base.columns and col in df_marl.columns:
            b_jq, m_jq = df_base[col].mean(), df_marl[col].mean()
            print(f"  {JUNCTION_LABELS[tid]:12s} | TOD: {b_jq:6.1f} veh | MARL: {m_jq:6.1f} veh | {pct_delta(b_jq, m_jq):+7.1f}%")

    check_training_curve(train_csv_dir)
    print("=" * 78)


if __name__ == "__main__":
    import sys
    evaluate_corridor(use_gui=("--gui" in sys.argv))