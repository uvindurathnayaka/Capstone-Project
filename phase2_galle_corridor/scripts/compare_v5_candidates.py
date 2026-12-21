import glob
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import torch
from ray.rllib.core.rl_module import RLModule

if "SUMO_HOME" not in os.environ:
    os.environ["SUMO_HOME"] = "/usr/share/sumo"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, ".."))
sys.path.append(os.path.join(PROJECT_ROOT, "src"))

from corridor_marl_env import (
    ARTERIAL_GREEN_ACTION,
    CORRIDOR_ORDER,
    JUNCTION_LABELS,
    GalleCorridorMARLEnv,
)

MTL_ID = "cluster_10603977996_10603977997"
KAT_ID = "cluster_1278003886_50422936"


def load_rl_modules(ckpt_dir):
    """Load standalone PyTorch RLModules directly from a checkpoint directory."""
    rl_root = Path(ckpt_dir) / "learner_group" / "learner" / "rl_module"
    mods = {}
    for tid in CORRIDOR_ORDER:
        mod_path = rl_root / tid
        if not mod_path.exists():
            raise FileNotFoundError(f"Missing RLModule checkpoint: {mod_path}")
        mods[tid] = RLModule.from_checkpoint(mod_path)
    return mods


def weight_l1_diff(mod_a, mod_b):
    return sum(
        float((pa.detach() - pb.detach()).abs().sum().item())
        for pa, pb in zip(mod_a.parameters(), mod_b.parameters())
    )


def parse_completed_trips(path):
    trips = {}
    if not os.path.exists(path):
        return trips
    root = ET.parse(path).getroot()
    for t in root.findall("tripinfo"):
        if float(t.attrib.get("arrival", -1.0)) < 0:
            continue
        vid = t.attrib["id"]
        dur = float(t.attrib.get("duration", 0.0))
        rlen = float(t.attrib.get("routeLength", 0.0))
        trips[vid] = {
            "duration": dur,
            "wait": float(t.attrib.get("waitingTime", 0.0)),
            "is_thru": vid.startswith("t1_") and rlen > 5000.0,
            "is_amb": t.attrib.get("vType", "") == "ambulance",
        }
    return trips


def pct(b, m):
    return ((m - b) / b * 100.0) if b else 0.0


def eval_candidate(label, rl_modules, base_cfg, tripinfo_rel, tod_trips, enable_evp=True):
    if os.path.exists(tripinfo_rel):
        os.remove(tripinfo_rel)

    cfg = dict(base_cfg)
    cfg["additional_sumo_cmd"] = f"--tripinfo-output {tripinfo_rel} --collision.action none"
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
    plc_total = sum(env.gb[tid]["plc_overrides"] for tid in CORRIDOR_ORDER)
    evp_total = sum(env.gb[tid]["evp_overrides"] for tid in CORRIDOR_ORDER)

    kat_tot = max(1, int(env.gb[KAT_ID]["phase_steps"].sum()))
    mtl_tot = max(1, int(env.gb[MTL_ID]["phase_steps"].sum()))
    kat_a0 = env.gb[KAT_ID]["phase_steps"][ARTERIAL_GREEN_ACTION[KAT_ID]] / kat_tot * 100.0
    mtl_a0 = env.gb[MTL_ID]["phase_steps"][ARTERIAL_GREEN_ACTION[MTL_ID]] / mtl_tot * 100.0

    print(f"\n>>> CANDIDATE: {label}")
    print(f"    KatA0: {kat_a0:4.1f}% | MtLA0: {mtl_a0:4.1f}% | PLC_Overrides: {plc_total} | EVP_Overrides: {evp_total}")
    env.print_glassbox_report()
    env.close()

    tm = parse_completed_trips(tripinfo_rel)
    common = sorted(set(tod_trips.keys()).intersection(tm.keys()))
    c_thru = [v for v in common if tod_trips[v]["is_thru"]]
    c_amb = [v for v in common if tod_trips[v]["is_amb"]]

    return {
        "label": label,
        "wait": kpis["mean_wait"],
        "stopped": kpis["mean_stopped"],
        "speed": kpis["mean_speed_kmh"],
        "completed": len(tm),
        "amb_comp": sum(1 for v in tm.values() if v["is_amb"]),
        "m_all_w_pct": pct(
            np.mean([tod_trips[v]["wait"] for v in common]),
            np.mean([tm[v]["wait"] for v in common]),
        ) if common else 0.0,
        "m_thru_pct": pct(
            np.mean([tod_trips[v]["duration"] for v in c_thru]),
            np.mean([tm[v]["duration"] for v in c_thru]),
        ) if c_thru else 0.0,
        "m_amb_w_pct": pct(
            np.mean([tod_trips[v]["wait"] for v in c_amb]),
            np.mean([tm[v]["wait"] for v in c_amb]),
        ) if c_amb else 0.0,
        "plc": plc_total,
        "evp": evp_total,
    }


def main():
    os.chdir(PROJECT_ROOT)
    out_dir = os.path.join(PROJECT_ROOT, "outputs")
    locked_ckpt = os.path.join(out_dir, "final_locked_v5_checkpoint")
    repaired_ckpt = os.path.join(out_dir, "corridor_marl_v5_repaired")

    if not os.path.exists(locked_ckpt) or not os.path.exists(repaired_ckpt):
        print("Error: Need both final_locked_v5_checkpoint and corridor_marl_v5_repaired in outputs/.")
        return

    base_csv = max(glob.glob(os.path.join(out_dir, "corridor_baseline_metrics*.csv")), key=os.path.getctime)
    df_b = pd.read_csv(base_csv)
    tod_trips = parse_completed_trips(os.path.join(out_dir, "corridor_baseline_tripinfo.xml"))
    tod = {
        "wait": float(df_b["system_total_waiting_time"].mean()),
        "stopped": float(df_b["system_total_stopped"].mean()),
        "speed": float(df_b["system_mean_speed"].mean() * 3.6),
        "completed": len(tod_trips),
        "amb_comp": sum(1 for v in tod_trips.values() if v["is_amb"]),
    }

    print("Loading PyTorch RLModules directly from disk (no Ray cluster overhead)...")
    locked_mods = load_rl_modules(locked_ckpt)
    repaired_mods = load_rl_modules(repaired_ckpt)

    print("Weight L1 Diff Verification (Locked vs. Repaired):")
    for tid in CORRIDOR_ORDER:
        diff = weight_l1_diff(locked_mods[tid], repaired_mods[tid])
        tag = "RETRAINED" if diff > 1e-4 else "FROZEN"
        print(f"  {JUNCTION_LABELS[tid]:10s} | L1 Diff: {diff:10.4f} [{tag}]")

    # 5+1 Hybrid: Repaired Katubedda + Locked Mt. Lavinia + 4 Frozen junctions
    hybrid_mods = dict(repaired_mods)
    hybrid_mods[MTL_ID] = locked_mods[MTL_ID]

    env_cfg = {
        "net_file": os.path.join(PROJECT_ROOT, "envs", "galle_corridor.net.xml"),
        "route_file": os.path.join(PROJECT_ROOT, "envs", "galle_corridor.rou.xml"),
        "out_csv_name": None,
        "use_gui": False,
        "num_seconds": 3600,
        "delta_time": 5,
        "min_green": 15,
        "yellow_time": 2,
        "sumo_seed": 42,
        "overload_thresh": 0.80,
        "additional_sumo_cmd": "--collision.action none",
    }

    res_locked = eval_candidate(
        "A_Locked_v5 + EVP",
        locked_mods,
        env_cfg,
        "outputs/cmp_locked_evp_tripinfo.xml",
        tod_trips,
    )
    res_repaired = eval_candidate(
        "B_Repaired_v5 + EVP",
        repaired_mods,
        env_cfg,
        "outputs/cmp_repaired_evp_tripinfo.xml",
        tod_trips,
    )
    res_hybrid = eval_candidate(
        "C_Hybrid(RepKat+LockMtL) + EVP",
        hybrid_mods,
        env_cfg,
        "outputs/cmp_hybrid_evp_tripinfo.xml",
        tod_trips,
        enable_evp=True,
    )
    res_hybrid_no_evp = eval_candidate(
        "D_Hybrid(RepKat+LockMtL) NoEVP",
        hybrid_mods,
        env_cfg,
        "outputs/cmp_hybrid_noevp_tripinfo.xml",
        tod_trips,
        enable_evp=False,
    )

    print("\n" + "=" * 114)
    print("3-WAY CANDIDATE COMPARISON ON sumo_seed=42 (vs. TOD BASELINE, ACTIVE V2I EVP)")
    print("=" * 114)
    print(
        f"{'Candidate':30s} | {'Wait %':>8s} | {'Stop %':>7s} | {'Spd %':>7s} | {'Trips %':>8s} "
        f"| {'M-AllW%':>8s} | {'M-Thru%':>8s} | {'M-AmbW%':>8s} | {'Amb':>5s} | {'PLC/EVP':>7s}"
    )
    print("-" * 114)
    for r in (res_locked, res_repaired, res_hybrid, res_hybrid_no_evp):
        print(
            f"{r['label']:30s} | {pct(tod['wait'], r['wait']):+7.1f}% | {pct(tod['stopped'], r['stopped']):+6.1f}% "
            f"| {pct(tod['speed'], r['speed']):+6.1f}% | {pct(tod['completed'], r['completed']):+7.1f}% "
            f"| {r['m_all_w_pct']:+7.1f}% | {r['m_thru_pct']:+7.1f}% | {r['m_amb_w_pct']:+7.1f}% "
            f"| {tod['amb_comp']:2d}->{r['amb_comp']:2d} | {r['plc']:3d}/{r['evp']:<3d}"
        )
    print("=" * 114)


if __name__ == "__main__":
    main()