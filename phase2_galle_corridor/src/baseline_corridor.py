import glob
import os
import sys
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd

if "SUMO_HOME" not in os.environ:
    os.environ["SUMO_HOME"] = "/usr/share/sumo"

from sumo_rl import SumoEnvironment

# Exact verified Green-phase roles per junction (South -> North)
# Roles: "major" (Galle Rd), "major_filter" (Galle Rd right turn),
#        "minor" (Cross-street), "minor_filter" (Cross-street right turn)
JUNCTION_PLANS = {
    "cluster_1278003886_50422936": {  # 1. Katubedda Jct
        "name": "Katubedda Jct",
        "sequence": [(0, "major"), (1, "major_filter"), (2, "minor")],
        "offset_steps": 0,
    },
    "cluster_1249855906_599347546": {  # 2. Borupana Jct
        "name": "Borupana Jct",
        "sequence": [(0, "major"), (1, "major_filter"), (2, "minor")],
        "offset_steps": 4,
    },
    "cluster_4798898808_7085506293": {  # 3. Belekkade Jct
        "name": "Belekkade Jct",
        "sequence": [(0, "major"), (1, "minor")],
        "offset_steps": 7,
    },
    "cluster_334472083_7085495071": {  # 4. Maliban Jct
        "name": "Maliban Jct",
        "sequence": [(0, "major"), (1, "major_filter"), (2, "minor")],
        "offset_steps": 2,
    },
    "cluster_10603977996_10603977997": {  # 5. Mount Lavinia Jct
        "name": "Mount Lavinia Jct",
        "sequence": [(0, "major"), (1, "minor")],
        "offset_steps": 6,
    },
    "1533913602": {  # 6. Dehiwala Jct (Action 2/3 = Galle Rd, Action 0/1 = Cross-street)
        "name": "Dehiwala Jct",
        "sequence": [(2, "major"), (3, "major_filter"), (0, "minor"), (1, "minor_filter")],
        "offset_steps": 5,
    },
}


def get_tod_durations_steps(sim_time):
    """
    Sri Lankan Time-of-Day (TOD) durations in 5-second steps (all >= min_green=15s = 3 steps).
      0–20 min (Ramp-Up)   : 45s Major | 15s Filter | 20s Minor
     20–45 min (Peak Hold) : 90s Major | 15s Filter | 30s Minor
     45–60 min (Ramp-Down) : 60s Major | 15s Filter | 20s Minor
    """
    if sim_time < 1200:
        return {"major": 9, "major_filter": 3, "minor": 4, "minor_filter": 3}
    elif sim_time < 2700:
        return {"major": 18, "major_filter": 3, "minor": 6, "minor_filter": 3}
    else:
        return {"major": 12, "major_filter": 3, "minor": 4, "minor_filter": 3}


def summarize_tripinfo(tripinfo_path):
    if not os.path.exists(tripinfo_path):
        print(f"Warning: Tripinfo file not found at {tripinfo_path}")
        return

    root = ET.parse(tripinfo_path).getroot()
    all_dur, all_wait, all_loss = [], [], []
    unfinished_wait = []
    amb_dur, amb_wait, amb_loss, amb_unfinished = [], [], [], 0
    thru_dur, thru_speed = [], []

    for trip in root.findall("tripinfo"):
        vtype = trip.attrib.get("vType", "")
        tid = trip.attrib.get("id", "")
        arrival = float(trip.attrib.get("arrival", -1.0))
        dur = float(trip.attrib.get("duration", 0.0))
        wait = float(trip.attrib.get("waitingTime", 0.0))
        loss = float(trip.attrib.get("timeLoss", 0.0))
        route_len = float(trip.attrib.get("routeLength", 0.0))

        # Separate unfinished/trapped vehicles (arrival < 0) from completed trips
        if arrival < 0:
            unfinished_wait.append(wait)
            if vtype == "ambulance":
                amb_unfinished += 1
            continue

        all_dur.append(dur)
        all_wait.append(wait)
        all_loss.append(loss)

        if vtype == "ambulance":
            amb_dur.append(dur)
            amb_wait.append(wait)
            amb_loss.append(loss)

        if tid.startswith("t1_") and route_len > 5000.0 and dur > 0:
            thru_dur.append(dur)
            thru_speed.append((route_len / dur) * 3.6)  # km/h

    print("\n" + "-" * 72)
    print("TRIP-LEVEL CORRIDOR & EMERGENCY METRICS (tripinfo.xml)")
    print("-" * 72)
    print(f"Completed Trips (All)         : {len(all_dur)}")
    print(f"Unfinished / Trapped Trips    : {len(unfinished_wait)}"
          + (f" (Mean trapped wait: {np.mean(unfinished_wait):.2f} s)" if unfinished_wait else ""))
    if all_dur:
        print(f"  Mean Completed Duration     : {np.mean(all_dur):.2f} s")
        print(f"  Mean Completed Wait Time    : {np.mean(all_wait):.2f} s")
        print(f"  Mean Completed Time Loss    : {np.mean(all_loss):.2f} s")
    if thru_dur:
        print(f"End-to-End Corridor Trips (>5km): {len(thru_dur)}")
        print(f"  Mean Corridor Travel Time   : {np.mean(thru_dur):.2f} s ({np.mean(thru_dur)/60:.2f} min)")
        print(f"  Mean Corridor Speed         : {np.mean(thru_speed):.2f} km/h")
    print(f"Emergency Vehicles (Ambulance): {len(amb_dur)} completed | {amb_unfinished} trapped")
    if amb_dur:
        print(f"  Mean Ambulance Travel Time  : {np.mean(amb_dur):.2f} s")
        print(f"  Mean Ambulance Wait Time    : {np.mean(amb_wait):.2f} s (P95: {np.percentile(amb_wait, 95):.2f} s)")
        print(f"  Mean Ambulance Time Loss    : {np.mean(amb_loss):.2f} s")


def run_corridor_baseline(use_gui=False):
    base_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(base_dir, ".."))
    os.chdir(project_root)

    output_dir = os.path.join(project_root, "outputs")
    os.makedirs(output_dir, exist_ok=True)

    net_path = os.path.join(project_root, "envs", "galle_corridor.net.xml")
    rou_path = os.path.join(project_root, "envs", "galle_corridor.rou.xml")
    out_csv = os.path.join(output_dir, "corridor_baseline_metrics")
    tripinfo_rel = "outputs/corridor_baseline_tripinfo.xml"
    tripinfo_abs = os.path.join(project_root, tripinfo_rel)

    for f in glob.glob(out_csv + "*.csv"):
        try:
            os.remove(f)
        except OSError:
            pass
    if os.path.exists(tripinfo_abs):
        os.remove(tripinfo_abs)

    # Generate spatial edgeData detector config BEFORE instantiating SumoEnvironment
    det_xml_rel = "outputs/corridor_baseline_detectors.add.xml"
    det_xml_abs = os.path.join(project_root, det_xml_rel)
    with open(det_xml_abs, "w", encoding="utf-8") as df_xml:
        df_xml.write(
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<additional>\n'
            '    <edgeData id="corridor_spatial" freq="300" '
            'file="corridor_baseline_edgedata.xml" excludeEmpty="true"/>\n'
            '</additional>\n'
        )

    sumo_extra = (
        f"--tripinfo-output {tripinfo_rel} "
        "--tripinfo-output.write-unfinished true "
        "--summary-output outputs/corridor_baseline_summary.xml "
        "--statistic-output outputs/corridor_baseline_stats.xml "
        f"--additional-files {det_xml_rel} "
        "--collision.action none"
    )

    env = SumoEnvironment(
        net_file=net_path,
        route_file=rou_path,
        out_csv_name=out_csv,
        use_gui=use_gui,
        num_seconds=3600,
        delta_time=5,
        min_green=15,
        yellow_time=2,
        single_agent=False,
        reward_fn="diff-waiting-time",
        additional_sumo_cmd=sumo_extra,
        sumo_seed=42,
    )

    env.reset()

    # Initialize independent per-junction state machines with staggered offsets
    controllers = {}
    for tid in env.ts_ids:
        plan = JUNCTION_PLANS[tid]
        controllers[tid] = {
            "seq": plan["sequence"],
            "seq_idx": 0,
            "steps_in_phase": -plan["offset_steps"],  # Staggered uncoordinated start
        }

    print("=" * 72)
    print("RUNNING PHASE 2 CORRIDOR UNCOORDINATED TOD BASELINE (6 JUNCTIONS)")
    print("Schedule: 45s -> 90s Peak -> 60s Galle Rd | delta_time=5s | min_green=15s")
    print("=" * 72)

    done = False
    total_steps = 0

    while not done:
        sim_time = total_steps * 5
        durs = get_tod_durations_steps(sim_time)
        actions = {}

        for tid, ctrl in controllers.items():
            action_idx, role = ctrl["seq"][ctrl["seq_idx"]]
            target_steps = durs[role]

            if ctrl["steps_in_phase"] >= target_steps:
                ctrl["seq_idx"] = (ctrl["seq_idx"] + 1) % len(ctrl["seq"])
                ctrl["steps_in_phase"] = 0
                action_idx, _ = ctrl["seq"][ctrl["seq_idx"]]

            actions[tid] = action_idx
            ctrl["steps_in_phase"] += 1

        step_out = env.step(actions)
        if len(step_out) == 4:
            _, _, dones, _ = step_out
            done = dones.get("__all__", False)
        else:
            _, _, terminated, truncated, _ = step_out
            done = terminated.get("__all__", False) or truncated.get("__all__", False)

        total_steps += 1
        if total_steps % 120 == 0:
            print(f"  Progress: {total_steps * 5:4d} / 3600 s simulated...")

    # Explicit RAM-to-disk flush (sumo-rl single-episode requirement)
    (env.unwrapped if hasattr(env, "unwrapped") else env).save_csv(out_csv, 1)
    env.close()

    # Print Baseline KPI Summary
    csv_files = glob.glob(out_csv + "*.csv")
    if csv_files:
        latest_csv = max(csv_files, key=os.path.getctime)
        df = pd.read_csv(latest_csv)
        print("\n" + "=" * 72)
        print(f"CORRIDOR TOD BASELINE BENCHMARK ({os.path.basename(latest_csv)})")
        print("=" * 72)
        print(f"Simulated Timesteps           : {len(df)} (delta_time=5s)")
        print(f"Mean System Waiting Time      : {df['system_total_waiting_time'].mean():.2f} s")
        print(f"Max System Waiting Time       : {df['system_total_waiting_time'].max():.2f} s")
        print(f"P99 Tail Waiting Time         : {np.percentile(df['system_total_waiting_time'], 99):.2f} s")
        print(f"Cumulative System Delay       : {df['system_total_waiting_time'].sum():,.2f} veh-s")
        print(f"Mean Stopped Queue Count      : {df['system_total_stopped'].mean():.2f} vehicles")
        print(f"Max Stopped Queue Count       : {df['system_total_stopped'].max():.2f} vehicles")
        if "system_mean_speed" in df.columns:
            print(f"Mean Network Speed            : {df['system_mean_speed'].mean() * 3.6:.2f} km/h")

    summarize_tripinfo(tripinfo_abs)
    print("=" * 72)


if __name__ == "__main__":
    run_corridor_baseline(use_gui=("--gui" in sys.argv))