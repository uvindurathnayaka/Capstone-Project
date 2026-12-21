import copy
import os
from pathlib import Path
import random
import sys
import time
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from ray.rllib.core.rl_module import RLModule

if "SUMO_HOME" not in os.environ:
    os.environ["SUMO_HOME"] = "/usr/share/sumo"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, ".."))
sys.path.append(os.path.join(PROJECT_ROOT, "src"))

from sumo_rl import SumoEnvironment
from baseline_corridor import JUNCTION_PLANS, get_tod_durations_steps
from corridor_marl_env import (
    CORRIDOR_ORDER,
    GalleCorridorMARLEnv,
)


def load_rl_modules(ckpt_dir):
    """Load all 6 PyTorch RLModules directly from disk (no Ray overhead)."""
    rl_root = Path(ckpt_dir) / "learner_group" / "learner" / "rl_module"
    mods = {}
    for tid in CORRIDOR_ORDER:
        mod_path = rl_root / tid
        if not mod_path.exists():
            raise FileNotFoundError(f"Missing RLModule checkpoint: {mod_path}")
        mods[tid] = RLModule.from_checkpoint(mod_path)
    return mods


def build_scenario_route_file(base_rou_path, out_rou_path, mode, gen_seed=123):
    """
    Generate reproducible unseen traffic demand variants from galle_corridor.rou.xml.
    Preserves all <vType> definitions (including ambulance blue-light devices) and
    keeps exact vehicle IDs sorted by departure time for valid matched-cohort testing.
    """
    rng = random.Random(gen_seed)
    tree = ET.parse(base_rou_path)
    root = tree.getroot()

    new_root = ET.Element("routes")
    trips = []

    for child in root:
        if child.tag == "vType":
            new_root.append(copy.deepcopy(child))
        elif child.tag in ("trip", "vehicle"):
            trips.append(child)

    out_trips = []

    if mode == "moderate_75":
        for t in trips:
            if t.attrib.get("type") == "ambulance" or rng.random() < 0.75:
                out_trips.append(copy.deepcopy(t))

    elif mode == "surge_115":
        for t in trips:
            out_trips.append(copy.deepcopy(t))
            if rng.random() < 0.15:
                clone = copy.deepcopy(t)
                clone.attrib["id"] = f"{t.attrib['id']}_s15"
                dep = min(3550.0, float(t.attrib.get("depart", 0.0)) + rng.uniform(15.0, 45.0))
                clone.attrib["depart"] = f"{dep:.2f}"
                out_trips.append(clone)

    elif mode == "jitter_100":
        for t in trips:
            nt = copy.deepcopy(t)
            dep = float(t.attrib.get("depart", 0.0)) + rng.uniform(-120.0, 120.0)
            nt.attrib["depart"] = f"{max(0.0, min(3550.0, dep)):.2f}"
            out_trips.append(nt)

    elif mode == "cross_surge":
        for t in trips:
            tid = t.attrib.get("id", "")
            is_amb = t.attrib.get("type") == "ambulance"
            if is_amb:
                out_trips.append(copy.deepcopy(t))
            elif tid.startswith("t1_"):
                if rng.random() < 0.90:
                    out_trips.append(copy.deepcopy(t))
            else:
                out_trips.append(copy.deepcopy(t))
                if rng.random() < 0.40:
                    clone = copy.deepcopy(t)
                    clone.attrib["id"] = f"{tid}_cs"
                    dep = min(3550.0, float(t.attrib.get("depart", 0.0)) + rng.uniform(10.0, 40.0))
                    clone.attrib["depart"] = f"{dep:.2f}"
                    out_trips.append(clone)
    else:
        raise ValueError(f"Unknown scenario mode: {mode}")

    out_trips.sort(key=lambda e: float(e.attrib.get("depart", 0.0)))
    for nt in out_trips:
        new_root.append(nt)

    ET.indent(new_root, space="    ")
    ET.ElementTree(new_root).write(out_rou_path, encoding="utf-8", xml_declaration=True)
    return len(out_trips)


def parse_completed_trips(tripinfo_path):
    trips = {}
    if not os.path.exists(tripinfo_path):
        return trips
    root = ET.parse(tripinfo_path).getroot()
    for t in root.findall("tripinfo"):
        if float(t.attrib.get("arrival", -1.0)) < 0:
            continue
        vid = t.attrib["id"]
        dur = float(t.attrib.get("duration", 0.0))
        rlen = float(t.attrib.get("routeLength", 0.0))
        trips[vid] = {
            "duration": dur,
            "wait": float(t.attrib.get("waitingTime", 0.0)),
            "loss": float(t.attrib.get("timeLoss", 0.0)),
            "is_thru": vid.startswith("t1_") and rlen > 5000.0,
            "is_amb": t.attrib.get("vType", "") == "ambulance",
        }
    return trips


def run_tod_episode(net_path, route_path, seed, tripinfo_rel):
    """Run exact Phase 2 Uncoordinated TOD Baseline on a given route file & seed."""
    if os.path.exists(tripinfo_rel):
        os.remove(tripinfo_rel)

    env = SumoEnvironment(
        net_file=net_path,
        route_file=route_path,
        use_gui=False,
        num_seconds=3600,
        delta_time=5,
        min_green=15,
        yellow_time=2,
        single_agent=False,
        reward_fn="diff-waiting-time",
        sumo_seed=seed,
        additional_sumo_cmd=f"--tripinfo-output {tripinfo_rel} --collision.action none",
    )
    env.reset()

    controllers = {
        tid: {
            "seq": JUNCTION_PLANS[tid]["sequence"],
            "seq_idx": 0,
            "steps_in_phase": -JUNCTION_PLANS[tid]["offset_steps"],
        }
        for tid in env.ts_ids
    }

    done = False
    steps = 0
    wait_sum, stop_sum, speed_sum = 0.0, 0.0, 0.0

    while not done:
        durs = get_tod_durations_steps(steps * 5)
        actions = {}
        for tid, ctrl in controllers.items():
            action_idx, role = ctrl["seq"][ctrl["seq_idx"]]
            if ctrl["steps_in_phase"] >= durs[role]:
                ctrl["seq_idx"] = (ctrl["seq_idx"] + 1) % len(ctrl["seq"])
                ctrl["steps_in_phase"] = 0
                action_idx, _ = ctrl["seq"][ctrl["seq_idx"]]
            actions[tid] = action_idx
            ctrl["steps_in_phase"] += 1

        step_out = env.step(actions)
        if len(step_out) == 4:
            _, _, dones, info = step_out
            done = bool(dones.get("__all__", False))
        else:
            _, _, term, trunc, info = step_out
            done = bool(term.get("__all__", False) or trunc.get("__all__", False))

        if isinstance(info, dict):
            wait_sum += float(info.get("system_total_waiting_time", 0.0))
            stop_sum += float(info.get("system_total_stopped", 0.0))
            speed_sum += float(info.get("system_mean_speed", 0.0))
        steps += 1

    env.close()
    n = max(1, steps)
    return {
        "mean_wait": wait_sum / n,
        "mean_stopped": stop_sum / n,
        "mean_speed_kmh": (speed_sum / n) * 3.6,
        "trips": parse_completed_trips(tripinfo_rel),
    }


def run_marl_episode(rl_modules, net_path, route_path, seed, tripinfo_rel, enable_evp=True):
    """Run Locked Cooperative MARL (v5 Hybrid + Asymmetric PLC + V2I EVP)."""
    if os.path.exists(tripinfo_rel):
        os.remove(tripinfo_rel)

    cfg = {
        "net_file": net_path,
        "route_file": route_path,
        "out_csv_name": None,
        "use_gui": False,
        "num_seconds": 3600,
        "delta_time": 5,
        "min_green": 15,
        "yellow_time": 2,
        "sumo_seed": seed,
        "overload_thresh": 0.80,
        "additional_sumo_cmd": f"--tripinfo-output {tripinfo_rel} --collision.action none",
    }
    env = GalleCorridorMARLEnv(cfg)
    obs, _ = env.reset()
    done = False

    while not done:
        actions = {}
        with torch.no_grad():
            for tid in CORRIDOR_ORDER:
                t_obs = torch.tensor(obs[tid], dtype=torch.float32).unsqueeze(0)
                logits = rl_modules[tid].forward_inference({"obs": t_obs})["action_dist_inputs"]
                act = int(torch.argmax(logits, dim=-1).item())
                act, _ = env.apply_plc_guard(tid, act, enable_evp=enable_evp)
                actions[tid] = act
        obs, _, terms, truncs, _ = env.step(actions)
        done = bool(terms.get("__all__", False) or truncs.get("__all__", False))

    kpis = env.get_episode_kpis()
    kpis["plc_overrides"] = sum(env.gb[tid]["plc_overrides"] for tid in CORRIDOR_ORDER)
    kpis["evp_overrides"] = sum(env.gb[tid]["evp_overrides"] for tid in CORRIDOR_ORDER)
    env.close()
    kpis["trips"] = parse_completed_trips(tripinfo_rel)
    return kpis


def pct(base_v, marl_v):
    return ((marl_v - base_v) / base_v * 100.0) if base_v else 0.0


def main():
    os.chdir(PROJECT_ROOT)
    out_dir = os.path.join(PROJECT_ROOT, "outputs")
    stress_dir = os.path.join(out_dir, "stress_test")
    os.makedirs(stress_dir, exist_ok=True)

    ckpt_override = None
    if "--ckpt" in sys.argv:
        ckpt_override = sys.argv[sys.argv.index("--ckpt") + 1]

    candidates = (
        [ckpt_override]
        if ckpt_override
        else ["corridor_marl_v5_final", "corridor_marl_v5_repaired", "final_locked_v5_checkpoint", "corridor_marl_checkpoint"]
    )
    ckpt_dir = None
    for cand in candidates:
        p = os.path.join(out_dir, cand)
        if os.path.exists(p):
            ckpt_dir = p
            break
    if ckpt_dir is None:
        print("Error: No trained MARL checkpoint found in outputs/.")
        return

    net_path = os.path.join(PROJECT_ROOT, "envs", "galle_corridor.net.xml")
    base_rou = os.path.join(PROJECT_ROOT, "envs", "galle_corridor.rou.xml")

    print("=" * 104)
    print(f"PREPARING 7-SCENARIO GENERALIZATION & STRESS TEST | Checkpoint: {os.path.basename(ckpt_dir)}")
    print("=" * 104)

    rou_mod = os.path.join(stress_dir, "routes_moderate_75.rou.xml")
    rou_srg = os.path.join(stress_dir, "routes_surge_115.rou.xml")
    rou_jit = os.path.join(stress_dir, "routes_jitter_100.rou.xml")
    rou_crs = os.path.join(stress_dir, "routes_cross_surge.rou.xml")

    n_mod = build_scenario_route_file(base_rou, rou_mod, "moderate_75", gen_seed=303)
    n_srg = build_scenario_route_file(base_rou, rou_srg, "surge_115", gen_seed=404)
    n_jit = build_scenario_route_file(base_rou, rou_jit, "jitter_100", gen_seed=505)
    n_crs = build_scenario_route_file(base_rou, rou_crs, "cross_surge", gen_seed=606)
    print(f"Generated unseen demand files -> Mod75: {n_mod} | Surge115: {n_srg} | Jitter100: {n_jit} | CrossSurge: {n_crs} trips")

    scenarios = [
        ("1_Nominal_s42",       base_rou,  42),
        ("2_Nominal_s101",      base_rou, 101),
        ("3_Nominal_s202",      base_rou, 202),
        ("4_Moderate_75%",      rou_mod,  303),
        ("5_HeavySurge_115%",   rou_srg,  404),
        ("6_UnseenJitter_100%", rou_jit,  505),
        ("7_CrossStreet_Surge", rou_crs,  606),
    ]
    if "--fast" in sys.argv:
        scenarios = [scenarios[0], scenarios[3], scenarios[4]]
        print("FAST MODE (--fast): Running 3 key scenarios (Nominal s42, Moderate 75%, Heavy Surge 115%)")

    print(f"Loading 6 PyTorch RLModules directly from: {ckpt_dir}")
    rl_modules = load_rl_modules(ckpt_dir)

    records = []
    t0 = time.time()

    for name, rpath, seed in scenarios:
        s_start = time.time()
        print(f"\n>>> Running Scenario [{name}] (seed={seed}) ...")

        tod_trip_rel = f"outputs/stress_test/tod_{name}_tripinfo.xml"
        marl_trip_rel = f"outputs/stress_test/marl_{name}_tripinfo.xml"

        tod = run_tod_episode(net_path, rpath, seed, tod_trip_rel)
        marl = run_marl_episode(rl_modules, net_path, rpath, seed, marl_trip_rel, enable_evp=True)

        tb, tm = tod["trips"], marl["trips"]
        common_ids = sorted(set(tb.keys()).intersection(tm.keys()))
        common_thru = [v for v in common_ids if tb[v]["is_thru"]]
        common_amb = [v for v in common_ids if tb[v]["is_amb"]]

        tod_comp, marl_comp = len(tb), len(tm)
        tod_amb_n = sum(1 for v in tb.values() if v["is_amb"])
        marl_amb_n = sum(1 for v in tm.values() if v["is_amb"])

        m_all_wait_tod = float(np.mean([tb[v]["wait"] for v in common_ids])) if common_ids else np.nan
        m_all_wait_marl = float(np.mean([tm[v]["wait"] for v in common_ids])) if common_ids else np.nan

        m_thru_dur_tod = float(np.mean([tb[v]["duration"] for v in common_thru])) if common_thru else np.nan
        m_thru_dur_marl = float(np.mean([tm[v]["duration"] for v in common_thru])) if common_thru else np.nan

        m_amb_wait_tod = float(np.mean([tb[v]["wait"] for v in common_amb])) if common_amb else np.nan
        m_amb_wait_marl = float(np.mean([tm[v]["wait"] for v in common_amb])) if common_amb else np.nan

        rec = {
            "scenario": name,
            "seed": seed,
            "tod_wait": tod["mean_wait"],
            "marl_wait": marl["mean_wait"],
            "wait_pct": pct(tod["mean_wait"], marl["mean_wait"]),
            "tod_stopped": tod["mean_stopped"],
            "marl_stopped": marl["mean_stopped"],
            "stopped_pct": pct(tod["mean_stopped"], marl["mean_stopped"]),
            "tod_speed": tod["mean_speed_kmh"],
            "marl_speed": marl["mean_speed_kmh"],
            "speed_pct": pct(tod["mean_speed_kmh"], marl["mean_speed_kmh"]),
            "tod_completed": tod_comp,
            "marl_completed": marl_comp,
            "comp_pct": pct(tod_comp, marl_comp),
            "tod_amb_n": tod_amb_n,
            "marl_amb_n": marl_amb_n,
            "matched_all_n": len(common_ids),
            "matched_all_wait_tod": m_all_wait_tod,
            "matched_all_wait_marl": m_all_wait_marl,
            "matched_all_wait_pct": pct(m_all_wait_tod, m_all_wait_marl) if not np.isnan(m_all_wait_tod) else np.nan,
            "matched_thru_n": len(common_thru),
            "matched_thru_dur_tod": m_thru_dur_tod,
            "matched_thru_dur_marl": m_thru_dur_marl,
            "matched_thru_dur_pct": pct(m_thru_dur_tod, m_thru_dur_marl) if not np.isnan(m_thru_dur_tod) else np.nan,
            "matched_amb_n": len(common_amb),
            "matched_amb_wait_tod": m_amb_wait_tod,
            "matched_amb_wait_marl": m_amb_wait_marl,
            "matched_amb_wait_pct": pct(m_amb_wait_tod, m_amb_wait_marl) if not np.isnan(m_amb_wait_tod) else np.nan,
            "plc_overrides": marl["plc_overrides"],
            "evp_overrides": marl["evp_overrides"],
        }
        records.append(rec)

        print(
            f"   Wait: {rec['tod_wait']:9.0f} -> {rec['marl_wait']:8.0f} ({rec['wait_pct']:+6.1f}%) | "
            f"Stopped: {rec['tod_stopped']:6.0f} -> {rec['marl_stopped']:5.0f} ({rec['stopped_pct']:+5.1f}%) | "
            f"Speed: {rec['tod_speed']:4.1f} -> {rec['marl_speed']:4.1f} km/h | "
            f"Done: {tod_comp} -> {marl_comp} ({rec['comp_pct']:+5.1f}%) | "
            f"PLC/EVP: {marl['plc_overrides']}/{marl['evp_overrides']} ({time.time()-s_start:.0f}s)"
        )
        print(
            f"   [MATCHED COHORT] AllWait(n={rec['matched_all_n']}): {m_all_wait_tod:5.1f}->{m_all_wait_marl:5.1f}s ({rec['matched_all_wait_pct']:+5.1f}%) | "
            f"ThruDur(n={rec['matched_thru_n']}): {m_thru_dur_tod:6.1f}->{m_thru_dur_marl:6.1f}s ({rec['matched_thru_dur_pct']:+5.1f}%) | "
            f"AmbWait(n={rec['matched_amb_n']}, comp {tod_amb_n}->{marl_amb_n}): {m_amb_wait_tod:5.1f}->{m_amb_wait_marl:5.1f}s ({rec['matched_amb_wait_pct']:+5.1f}%)"
        )

    df = pd.DataFrame(records)
    csv_out = os.path.join(stress_dir, "generalization_results.csv")
    df.to_csv(csv_out, index=False)

    print("\n" + "=" * 114)
    print(f"MULTI-SCENARIO & MULTI-SEED GENERALIZATION REPORT ({os.path.basename(ckpt_dir)} | Runtime: {(time.time()-t0)/60:.1f} min)")
    print("=" * 114)
    print(
        f"{'Scenario':20s} | {'Wait %':>8s} | {'Stop %':>7s} | {'Speed %':>8s} | {'Trips %':>8s} "
        f"| {'M-AllW%':>8s} | {'M-Thru%':>8s} | {'M-AmbW%':>8s} | {'AmbComp':>7s} | {'PLC/EVP':>7s}"
    )
    print("-" * 114)
    for _, r in df.iterrows():
        print(
            f"{r['scenario']:20s} | {r['wait_pct']:+7.1f}% | {r['stopped_pct']:+6.1f}% | {r['speed_pct']:+7.1f}% | "
            f"{r['comp_pct']:+7.1f}% | {r['matched_all_wait_pct']:+7.1f}% | {r['matched_thru_dur_pct']:+7.1f}% | "
            f"{r['matched_amb_wait_pct']:+7.1f}% | {int(r['tod_amb_n']):2d}->{int(r['marl_amb_n']):2d}   | "
            f"{int(r['plc_overrides']):3d}/{int(r['evp_overrides']):<3d}"
        )
    print("-" * 114)
    mean_lbl = f"MEAN ACROSS ALL {len(df)}"
    print(
        f"{mean_lbl:20s} | {df['wait_pct'].mean():+7.1f}% | {df['stopped_pct'].mean():+6.1f}% | "
        f"{df['speed_pct'].mean():+7.1f}% | {df['comp_pct'].mean():+7.1f}% | {df['matched_all_wait_pct'].mean():+7.1f}% | "
        f"{df['matched_thru_dur_pct'].mean():+7.1f}% | {df['matched_amb_wait_pct'].mean():+7.1f}% | "
        f"{df['tod_amb_n'].mean():2.0f}->{df['marl_amb_n'].mean():2.0f}   | "
        f"{df['plc_overrides'].mean():3.0f}/{df['evp_overrides'].mean():<3.0f}"
    )
    print("=" * 114)
    print(f"Saved full CSV -> {csv_out}")

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(
        "Phase 2 Generalization Stress Test: Uncoordinated TOD vs. Cooperative MARL (v5 Hybrid + PLC + V2I EVP)\n"
        "Across Unseen Seeds, Off-Peak (75%), Extreme Surge (115%), Departure Jitter & Cross-Street Surge",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    x = np.arange(len(df))
    w = 0.36
    labels = [s.split("_", 1)[1] for s in df["scenario"]]

    ax = axes[0, 0]
    ax.bar(x - w / 2, df["tod_stopped"], w, color="#d62728", alpha=0.85, label="TOD Baseline")
    ax.bar(x + w / 2, df["marl_stopped"], w, color="#1f77b4", alpha=0.90, label="Cooperative MARL")
    ax.set_title("Mean Stopped Vehicles Across Scenarios")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Stopped Vehicles")
    ax.legend()

    ax = axes[0, 1]
    ax.bar(x - w / 2, df["tod_completed"], w, color="#d62728", alpha=0.85, label="TOD Baseline")
    ax.bar(x + w / 2, df["marl_completed"], w, color="#2ca02c", alpha=0.90, label="Cooperative MARL")
    ax.set_title("Total Completed Trips (Throughput)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Completed Vehicles")
    ax.legend()

    ax = axes[1, 0]
    ax.bar(x - w / 2, df["tod_speed"], w, color="#d62728", alpha=0.85, label="TOD Baseline")
    ax.bar(x + w / 2, df["marl_speed"], w, color="#1f77b4", alpha=0.90, label="Cooperative MARL")
    ax.set_title("Mean Corridor Network Speed (km/h)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Speed (km/h)")
    ax.legend()

    ax = axes[1, 1]
    ax.bar(x - w / 2, df["matched_all_wait_tod"], w, color="#d62728", alpha=0.85, label="TOD (Matched All)")
    ax.bar(x + w / 2, df["matched_all_wait_marl"], w, color="#2ca02c", alpha=0.90, label="MARL (Matched All)")
    ax.set_title("Unbiased Matched-Cohort Mean Wait Time (Same Vehicle IDs)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Mean Wait Time (s)")
    ax.legend()

    plt.tight_layout(rect=[0, 0.01, 1, 0.93])
    plot_out = os.path.join(stress_dir, "generalization_benchmark.png")
    plt.savefig(plot_out, dpi=220)
    print(f"Saved generalization chart -> {plot_out}")


if __name__ == "__main__":
    main()