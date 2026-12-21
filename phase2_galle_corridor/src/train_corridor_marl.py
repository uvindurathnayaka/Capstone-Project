import glob
import json
import os
import shutil
import time
import numpy as np
import pandas as pd
import torch
import ray
from ray.tune.registry import register_env
from ray.rllib.algorithms.ppo import PPOConfig

from corridor_marl_env import (
    CORRIDOR_ORDER,
    JUNCTION_LABELS,
    GalleCorridorMARLEnv,
)

if "SUMO_HOME" not in os.environ:
    os.environ["SUMO_HOME"] = "/usr/share/sumo"


def policy_mapping_fn(agent_id, episode, **kwargs):
    return agent_id


def env_creator(env_config):
    return GalleCorridorMARLEnv(env_config)


def summarize_new_csvs(train_csv_dir, seen_files):
    """Read freshly flushed episode CSVs from this iteration for live traffic KPI tracking."""
    all_csvs = set(glob.glob(os.path.join(train_csv_dir, "*.csv")))
    new_csvs = sorted(all_csvs - seen_files, key=os.path.getctime)
    seen_files.update(new_csvs)

    waits, stops = [], []
    for path in new_csvs:
        try:
            df = pd.read_csv(path)
            if "system_total_waiting_time" in df.columns and len(df) >= 700:
                waits.append(float(df["system_total_waiting_time"].mean()))
                stops.append(float(df["system_total_stopped"].mean()))
        except Exception:
            continue

    if not waits:
        return None, None
    return float(np.mean(waits)), float(np.mean(stops))


def train_corridor():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(base_dir, ".."))
    os.chdir(project_root)

    output_dir = os.path.join(project_root, "outputs")
    train_csv_dir = os.path.join(output_dir, "marl_train_logs")
    os.makedirs(train_csv_dir, exist_ok=True)

    best_checkpoint_dir = os.path.join(output_dir, "corridor_marl_checkpoint")
    latest_checkpoint_dir = os.path.join(output_dir, "corridor_marl_latest")
    state_file = os.path.join(output_dir, "corridor_training_state.json")

    num_iterations = 75
    start_iter = 0
    best_wait = float("inf")
    best_reward = float("-inf")
    resume_from_latest = False

    has_latest_ckpt = os.path.isdir(latest_checkpoint_dir) and len(os.listdir(latest_checkpoint_dir)) > 0

    if has_latest_ckpt and os.path.exists(state_file):
        try:
            with open(state_file, "r", encoding="utf-8") as sf:
                state = json.load(sf)
            start_iter = int(state.get("completed_iterations", 0))
            best_wait = float(state.get("best_wait", float("inf")))
            best_reward = float(state.get("best_reward", float("-inf")))
            resume_from_latest = start_iter > 0
            print(
                f"Resuming from Iteration {start_iter + 1}/{num_iterations} "
                f"(Best Det Wait: {best_wait:.1f}s | Best Return: {best_reward:+.2f})"
            )
        except (json.JSONDecodeError, ValueError):
            resume_from_latest = True
            print("Warning: state file corrupted; recovering intact latest checkpoint...")
    elif has_latest_ckpt:
        resume_from_latest = True
        print("Found latest checkpoint without state file; recovering...")
    else:
        print("Starting fresh Glass-Box Phase 2 MARL (v4) training...")

    if start_iter >= num_iterations:
        print(f"Already completed {start_iter}/{num_iterations} iterations. Raise `num_iterations` to continue.")
        return

    train_csv_prefix = os.path.join(train_csv_dir, f"corridor_v5_from_iter{start_iter:02d}")
    seen_csvs = set(glob.glob(os.path.join(train_csv_dir, "*.csv")))

    print("Initializing Ray for Phase 2 Cooperative Corridor MARL (v4)...")
    ray.init(ignore_reinit_error=True)
    register_env("galle_corridor_marl", env_creator)

    env_cfg = {
        "net_file": os.path.join(project_root, "envs", "galle_corridor.net.xml"),
        "route_file": os.path.join(project_root, "envs", "galle_corridor.rou.xml"),
        "out_csv_name": train_csv_prefix,
        "use_gui": False,
        "num_seconds": 3600,
        "delta_time": 5,
        "min_green": 15,
        "yellow_time": 2,
        "sumo_seed": "random",
        "overload_thresh": 0.80,
        "additional_sumo_cmd": "--collision.action none",
    }

    config = (
        PPOConfig()
        .api_stack(
            enable_rl_module_and_learner=True,
            enable_env_runner_and_connector_v2=True,
        )
        .environment("galle_corridor_marl", env_config=env_cfg)
        .env_runners(
            num_env_runners=0,
            sample_timeout_s=1800,
        )
        .framework("torch")
        .multi_agent(
            policies=set(CORRIDOR_ORDER),
            policy_mapping_fn=policy_mapping_fn,
            policies_to_train=list(CORRIDOR_ORDER),
        )
        .training(
            gamma=0.99,
            lr=3e-5,
            train_batch_size=2160,   # 3 full corridor episodes per PPO update
            minibatch_size=256,
            num_epochs=5,
            clip_param=0.15,
            vf_clip_param=50.0,
            entropy_coeff=0.005,
        )
    )

    algo = config.build_algo()

    if resume_from_latest:
        print(f"Restoring latest checkpoint from: {latest_checkpoint_dir}")
        algo.restore(latest_checkpoint_dir)
        restored_iter = getattr(algo, "iteration", 0)
        if restored_iter and restored_iter > 0:
            start_iter = int(restored_iter)
            print(f"Exact iteration synced from checkpoint: {start_iter}/{num_iterations}")

    # --- Helpers defined BEFORE the training loop ---
    def safe_save_checkpoint(target_dir):
        tmp_dir = target_dir + "_tmp"
        if os.path.exists(tmp_dir):
            shutil.rmtree(tmp_dir)
        algo.save(tmp_dir)
        if os.path.exists(target_dir):
            shutil.rmtree(target_dir)
        os.rename(tmp_dir, target_dir)

    def save_state_atomic(completed_iters):
        tmp_state = state_file + ".tmp"
        with open(tmp_state, "w", encoding="utf-8") as sf:
            json.dump(
                {
                    "completed_iterations": completed_iters,
                    "best_wait": best_wait,
                    "best_reward": best_reward,
                },
                sf,
                indent=2,
            )
            sf.flush()
            os.fsync(sf.fileno())
        os.replace(tmp_state, state_file)

    def run_det_eval():
        """Run 1 deterministic argmax + PLC-guarded rollout on sumo_seed=42."""
        eval_cfg = dict(env_cfg)
        eval_cfg["out_csv_name"] = None
        eval_cfg["sumo_seed"] = 42
        eval_env = GalleCorridorMARLEnv(eval_cfg)
        rl_mods = {tid: algo.get_module(tid) for tid in CORRIDOR_ORDER}
        e_obs, _ = eval_env.reset()
        e_done = False
        plc_ov = 0
        while not e_done:
            e_acts = {}
            with torch.no_grad():
                for tid in CORRIDOR_ORDER:
                    t_obs = torch.tensor(e_obs[tid], dtype=torch.float32).unsqueeze(0)
                    logits = rl_mods[tid].forward_inference({"obs": t_obs})["action_dist_inputs"]
                    act = int(torch.argmax(logits, dim=-1).item())
                    act, triggered = eval_env.apply_plc_guard(tid, act)
                    if triggered:
                        plc_ov += 1
                    e_acts[tid] = act
            e_obs, _, e_terms, e_truncs, _ = eval_env.step(e_acts)
            e_done = bool(e_terms.get("__all__", False) or e_truncs.get("__all__", False))
        kpis = eval_env.get_episode_kpis()
        kpis["plc_overrides"] = plc_ov
        eval_env.close()
        return kpis

    start_time = time.time()

    print("\n" + "=" * 86)
    print(f"RUNNING GLASS-BOX CORRIDOR MARL v4 (Iterations {start_iter + 1} -> {num_iterations})")
    print("Batch: 2160 env steps (3 eps/iter) | lr=5e-5 | Det Eval: seed=42 every 5 iters")
    print("=" * 86)

    try:
        for i in range(start_iter, num_iterations):
            iter_start = time.time()
            result = algo.train()
            iter_sec = time.time() - iter_start

            env_stats = result.get("env_runners", {})
            total_return = env_stats.get("episode_return_mean", None)
            agent_returns = env_stats.get("agent_episode_returns_mean", {})
            iter_wait, iter_stop = summarize_new_csvs(train_csv_dir, seen_csvs)

            if total_return is None:
                print(f"Iter {i+1:02d}/{num_iterations} | Computing... ({iter_sec:.1f}s)")
                continue

            total_return = float(total_return)
            elapsed_min = (time.time() - start_time) / 60.0
            kpi_str = (
                f"MeanWait: {iter_wait:9.1f}s | Stopped: {iter_stop:6.1f}"
                if iter_wait is not None
                else "MeanWait: flushing..."
            )
            print(
                f"Iter {i+1:02d}/{num_iterations} | Return: {total_return:+8.1f} | {kpi_str} "
                f"| {iter_sec:.0f}s ({elapsed_min:.1f}m)"
            )
            per_jct_str = " | ".join(
                f"{JUNCTION_LABELS[tid]}:{agent_returns.get(tid, 0.0):+.1f}"
                for tid in CORRIDOR_ORDER
            )
            print(f"   Per-Jct -> {per_jct_str}")

            # Run deterministic deployment check at Iter 1 and every 5 iterations
            if (i + 1) == 1 or (i + 1) % 2 == 0 or (i + 1) == num_iterations:
                det = run_det_eval()
                print(
                    f"   [DET+PLC seed=42] MeanWait: {det['mean_wait']:9.1f}s | "
                    f"Stopped: {det['mean_stopped']:6.1f} | Speed: {det['mean_speed_kmh']:5.2f} km/h "
                    f"| MinArt%: {det['min_art_pct']:4.1f}% | PLC_Ov: {det['plc_overrides']}"
                )
                if det["mean_wait"] < best_wait:
                    best_wait = det["mean_wait"]
                    best_reward = total_return
                    print(f"   -> NEW BEST DEPLOYMENT POLICY ({best_wait:.1f}s | PLC_Ov {det['plc_overrides']})! Saving best checkpoint...")
                    safe_save_checkpoint(best_checkpoint_dir)

            safe_save_checkpoint(latest_checkpoint_dir)
            save_state_atomic(i + 1)

    except KeyboardInterrupt:
        print("\nTraining paused safely! Run `python src/train_corridor_marl.py` again anytime to resume.")

    print("\n" + "=" * 86)
    print(f"Session Ended     | Best Det Mean Wait: {best_wait:.1f}s | Best Return: {best_reward:+.2f}")
    print(f"Best Checkpoint   : {best_checkpoint_dir}")
    print(f"Latest Checkpoint : {latest_checkpoint_dir}")
    print("=" * 86)

    algo.stop()
    ray.shutdown()


if __name__ == "__main__":
    train_corridor()