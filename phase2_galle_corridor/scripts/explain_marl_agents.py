import os
import sys
import xml.etree.ElementTree as ET
import numpy as np
import torch
import ray
from ray.tune.registry import register_env
from ray.rllib.algorithms.ppo import PPOConfig

if "SUMO_HOME" not in os.environ:
    os.environ["SUMO_HOME"] = "/usr/share/sumo"
sys.path.append(os.path.join(os.environ["SUMO_HOME"], "tools"))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

import sumolib
from corridor_marl_env import (
    CORRIDOR_ORDER,
    JUNCTION_LABELS,
    GalleCorridorMARLEnv,
)


def policy_mapping_fn(agent_id, episode, **kwargs):
    return agent_id


def env_creator(env_config):
    return GalleCorridorMARLEnv(env_config)


def map_worst_edges(net_path, edgedata_path, top_n=10):
    print("=" * 84)
    print("1. SPATIAL LOCATION OF TOP-10 WORST WAITING EDGES (MARL v2)")
    print("=" * 84)
    if not os.path.exists(edgedata_path):
        print(f"Missing {edgedata_path}")
        return

    net = sumolib.net.readNet(net_path)
    jct_coords = {
        tid: net.getNode(tid).getCoord()
        for tid in CORRIDOR_ORDER
        if net.hasNode(tid)
    }

    root = ET.parse(edgedata_path).getroot()
    edge_wait = {}
    for interval in root.findall("interval"):
        for edge in interval.findall("edge"):
            eid = edge.attrib["id"]
            edge_wait[eid] = edge_wait.get(eid, 0.0) + float(edge.attrib.get("waitingTime", 0.0))

    for eid, w in sorted(edge_wait.items(), key=lambda x: x[1], reverse=True)[:top_n]:
        if not net.hasEdge(eid):
            continue
        e = net.getEdge(eid)
        ex, ey = e.getToNode().getCoord()
        nearest_tid = min(
            jct_coords,
            key=lambda tid: np.hypot(ex - jct_coords[tid][0], ey - jct_coords[tid][1]),
        )
        dist = np.hypot(ex - jct_coords[nearest_tid][0], ey - jct_coords[nearest_tid][1])
        name = e.getName() or "Unnamed"
        print(
            f"  {eid:18s} | Wait: {w:8.0f}s | Lanes:{e.getLaneNumber()} | "
            f"Near {JUNCTION_LABELS[nearest_tid]:9s} ({dist:5.0f}m) | {name}"
        )


def compute_policy_probs(rl_module, obs_batch):
    with torch.no_grad():
        t = torch.tensor(obs_batch, dtype=torch.float32)
        logits = rl_module.forward_inference({"obs": t})["action_dist_inputs"]
        return torch.softmax(logits, dim=-1).numpy()


def explain_policies():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(base_dir, ".."))
    os.chdir(project_root)

    out_dir = os.path.join(project_root, "outputs")
    net_path = os.path.join(project_root, "envs", "galle_corridor.net.xml")
    rou_path = os.path.join(project_root, "envs", "galle_corridor.rou.xml")
    ckpt_dir = os.path.join(out_dir, "corridor_marl_checkpoint")

    # 1. Map worst edges spatially first
    map_worst_edges(net_path, os.path.join(out_dir, "corridor_marl_edgedata.xml"))

    # Check baseline XML presence
    print("\n[Baseline XML File Check]")
    for fn in ("corridor_baseline_summary.xml", "corridor_baseline_edgedata.xml", "corridor_baseline_stats.xml"):
        p = os.path.join(out_dir, fn)
        sz = os.path.getsize(p) if os.path.exists(p) else -1
        print(f"  {fn:36s}: {'EXISTS (' + str(sz) + ' bytes)' if sz >= 0 else 'MISSING'}")

    env_cfg = {
        "net_file": net_path,
        "route_file": rou_path,
        "out_csv_name": None,
        "use_gui": False,
        "num_seconds": 3600,
        "delta_time": 5,
        "min_green": 15,
        "max_green": 90,
        "yellow_time": 2,
        "additional_sumo_cmd": "--collision.action none",
    }

    ray.init(ignore_reinit_error=True)
    register_env("galle_corridor_explain", env_creator)

    config = (
        PPOConfig()
        .api_stack(
            enable_rl_module_and_learner=True,
            enable_env_runner_and_connector_v2=True,
        )
        .environment("galle_corridor_explain", env_config=env_cfg)
        .env_runners(num_env_runners=0)
        .framework("torch")
        .multi_agent(
            policies=set(CORRIDOR_ORDER),
            policy_mapping_fn=policy_mapping_fn,
            policies_to_train=list(CORRIDOR_ORDER),
        )
    )
    algo = config.build_algo()
    algo.restore(ckpt_dir)
    rl_modules = {tid: algo.get_module(tid) for tid in CORRIDOR_ORDER}

    env = GalleCorridorMARLEnv(env_cfg)
    obs, _ = env.reset()

    phase_counts = {tid: np.zeros(env.action_spaces[tid].n, dtype=int) for tid in CORRIDOR_ORDER}
    switches = {tid: 0 for tid in CORRIDOR_ORDER}
    max_green_overrides = {tid: 0 for tid in CORRIDOR_ORDER}
    emg_events = {tid: 0 for tid in CORRIDOR_ORDER}
    emg_served = {tid: 0 for tid in CORRIDOR_ORDER}
    obs_history = {tid: [] for tid in CORRIDOR_ORDER}
    prev_actual = {tid: int(env._current_phase[tid]) for tid in CORRIDOR_ORDER}

    max_steps = env.max_green // env.delta_time
    done = False

    while not done:
        actions = {}
        for tid in CORRIDOR_ORDER:
            o = obs[tid]
            obs_history[tid].append(o.copy())

            probs = compute_policy_probs(rl_modules[tid], o[None, :])[0]
            chosen = int(np.argmax(probs))

            # Check if max_green safety shield will override the policy
            curr_p = env._current_phase[tid]
            if chosen == curr_p and env._green_hold_steps[tid] >= max_steps and env._has_competing_queue(tid, curr_p):
                max_green_overrides[tid] += 1

            # Check emergency reaction: emg_phase_vec sits right before the last 6 neighbor dims
            n_act = env.action_spaces[tid].n
            emg_vec = o[-6 - n_act : -6]
            if emg_vec.sum() > 0:
                emg_events[tid] += 1
                if emg_vec[chosen] > 0.5:
                    emg_served[tid] += 1

            actions[tid] = chosen

        obs, _, terms, truncs, _ = env.step(actions)
        for tid in CORRIDOR_ORDER:
            actual_p = int(env._current_phase[tid])
            phase_counts[tid][actual_p] += 1
            if actual_p != prev_actual[tid]:
                switches[tid] += 1
                prev_actual[tid] = actual_p

        done = bool(terms.get("__all__", False) or truncs.get("__all__", False))

    print("\n" + "=" * 84)
    print("2. GLASS-BOX POLICY BEHAVIOR AUDIT (PHASE SPLITS, OVERRIDES, AMBULANCE RESPONSE)")
    print("=" * 84)
    for tid in CORRIDOR_ORDER:
        total = max(1, phase_counts[tid].sum())
        pct_str = " | ".join(f"Act{p}:{phase_counts[tid][p]/total*100:5.1f}%" for p in range(len(phase_counts[tid])))
        emg_str = (
            f"{emg_served[tid]}/{emg_events[tid]} ({emg_served[tid]/emg_events[tid]*100:.0f}%)"
            if emg_events[tid] > 0
            else "0 events"
        )
        print(
            f"  {JUNCTION_LABELS[tid]:10s} | {pct_str:38s} | Switches:{switches[tid]:3d} "
            f"| MaxGreenOverrides:{max_green_overrides[tid]:3d} | EmgMatch:{emg_str}"
        )

    print("\n" + "=" * 84)
    print("3. INPUT SENSITIVITY / FEATURE ATTRIBUTION (WHAT EACH AGENT ACTUALLY USES)")
    print("   (Mean L1 action-probability shift when feature group is zeroed/flipped)")
    print("=" * 84)
    print(f"  {'Junction':10s} | {'Local State':>12s} | {'Green Clock':>12s} | {'Local Emg':>12s} | {'Neighbor Bus':>13s}")
    print("-" * 84)
    for tid in CORRIDOR_ORDER:
        arr = np.asarray(obs_history[tid], dtype=np.float32)
        base_probs = compute_policy_probs(rl_modules[tid], arr)
        n_act = env.action_spaces[tid].n
        dim = arr.shape[1]
        idx_clock = dim - 6 - n_act - 1
        idx_emg_s = dim - 6 - n_act
        idx_nb_s = dim - 6

        # Perturb each feature group independently
        p_local = arr.copy()
        p_local[:, :idx_clock] = 0.0
        s_local = np.mean(np.sum(np.abs(base_probs - compute_policy_probs(rl_modules[tid], p_local)), axis=1))

        p_clock = arr.copy()
        p_clock[:, idx_clock] = 1.0 - p_clock[:, idx_clock]
        s_clock = np.mean(np.sum(np.abs(base_probs - compute_policy_probs(rl_modules[tid], p_clock)), axis=1))

        p_emg = arr.copy()
        p_emg[:, idx_emg_s:idx_nb_s] = 1.0  # Simulate ambulance alert
        s_emg = np.mean(np.sum(np.abs(base_probs - compute_policy_probs(rl_modules[tid], p_emg)), axis=1))

        p_nb = arr.copy()
        p_nb[:, idx_nb_s:] = 1.0 - p_nb[:, idx_nb_s:]
        s_nb = np.mean(np.sum(np.abs(base_probs - compute_policy_probs(rl_modules[tid], p_nb)), axis=1))

        print(f"  {JUNCTION_LABELS[tid]:10s} | {s_local:12.4f} | {s_clock:12.4f} | {s_emg:12.4f} | {s_nb:13.4f}")

    env.close()
    algo.stop()
    ray.shutdown()


if __name__ == "__main__":
    explain_policies()