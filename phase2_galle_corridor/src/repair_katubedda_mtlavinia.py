import json
import os
from pathlib import Path
import shutil
import time
import numpy as np
import torch
import ray
from ray.tune.registry import register_env
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.core import (
    COMPONENT_LEARNER,
    COMPONENT_LEARNER_GROUP,
    COMPONENT_RL_MODULE,
)

from corridor_marl_env import (
    ARTERIAL_GREEN_ACTION,
    CORRIDOR_ORDER,
    JUNCTION_LABELS,
    GalleCorridorMARLEnv,
)

if "SUMO_HOME" not in os.environ:
    os.environ["SUMO_HOME"] = "/usr/share/sumo"

# Freeze the 4 converged agents; reset & retrain ONLY Katubedda and Mt. Lavinia
REPAIR_AGENTS = [
    "cluster_1278003886_50422936",      # Katubedda Jct
    "cluster_10603977996_10603977997",  # Mount Lavinia Jct
]
FROZEN_AGENTS = [tid for tid in CORRIDOR_ORDER if tid not in REPAIR_AGENTS]


def policy_mapping_fn(agent_id, episode, **kwargs):
    return agent_id


def env_creator(env_config):
    return GalleCorridorMARLEnv(env_config)


def repair_policies():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(base_dir, ".."))
    os.chdir(project_root)

    output_dir = os.path.join(project_root, "outputs")
    source_ckpt = os.path.join(output_dir, "final_locked_v5_checkpoint")
    orig_ckpt = os.path.join(output_dir, "corridor_marl_checkpoint")

    # Protect the working v5 checkpoint automatically before doing anything
    if not os.path.exists(source_ckpt):
        if not os.path.exists(orig_ckpt):
            print("Error: Neither final_locked_v5_checkpoint nor corridor_marl_checkpoint exists.")
            return
        print(f"Creating locked backup -> {source_ckpt}")
        shutil.copytree(orig_ckpt, source_ckpt)

    best_repaired_dir = os.path.join(output_dir, "corridor_marl_v5_repaired")
    latest_repaired_dir = os.path.join(output_dir, "corridor_marl_v5_repaired_latest")
    state_file = os.path.join(output_dir, "repair_training_state.json")

    num_iterations = 20
    start_iter = 0
    best_wait = float("inf")
    resume_repair = False

    has_latest = os.path.isdir(latest_repaired_dir) and len(os.listdir(latest_repaired_dir)) > 0
    if has_latest and os.path.exists(state_file):
        try:
            with open(state_file, "r", encoding="utf-8") as sf:
                st = json.load(sf)
            start_iter = int(st.get("completed_iterations", 0))
            best_wait = float(st.get("best_wait", float("inf")))
            resume_repair = start_iter > 0
            print(f"Resuming targeted repair from Iter {start_iter + 1}/{num_iterations} (Best Wait: {best_wait:.1f}s)")
        except (json.JSONDecodeError, ValueError):
            resume_repair = True
            print("Warning: repair state corrupted; recovering latest repair checkpoint...")
    else:
        print("Starting fresh targeted repair of Katubedda & Mt. Lavinia (4 other junctions FROZEN)...")

    if start_iter >= num_iterations:
        print(f"Repair already completed ({start_iter}/{num_iterations} iters). Increase `num_iterations` to continue.")
        return

    ray.init(ignore_reinit_error=True)
    register_env("galle_corridor_repair", env_creator)

    env_cfg = {
        "net_file": os.path.join(project_root, "envs", "galle_corridor.net.xml"),
        "route_file": os.path.join(project_root, "envs", "galle_corridor.rou.xml"),
        "out_csv_name": None,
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
        .environment("galle_corridor_repair", env_config=env_cfg)
        .env_runners(
            num_env_runners=0,
            sample_timeout_s=1800,
        )
        .framework("torch")
        .multi_agent(
            policies=set(CORRIDOR_ORDER),
            policy_mapping_fn=policy_mapping_fn,
            policies_to_train=REPAIR_AGENTS,  # ONLY Katubedda & Mt. Lavinia receive gradient updates
        )
        .training(
            gamma=0.99,
            lr=8e-5,                 # Faster convergence against a stationary 4-agent corridor
            train_batch_size=1440,   # 2 full corridor episodes per update (~6-8 min/iter)
            minibatch_size=256,
            num_epochs=6,
            clip_param=0.2,
            vf_clip_param=50.0,
            entropy_coeff=0.015,     # Fresh exploration so Katubedda & MtLavinia never collapse
        )
    )

    algo = config.build_algo()

    if resume_repair:
        print(f"Restoring repair session from: {latest_repaired_dir}")
        algo.restore(latest_repaired_dir)
        restored_iter = getattr(algo, "iteration", 0)
        if restored_iter and restored_iter > 0:
            start_iter = int(restored_iter)
    else:
        # Selectively load ONLY the 4 frozen agents' weights from final_locked_v5_checkpoint
        print("\nLoading FROZEN weights from final_locked_v5_checkpoint:")
        for tid in FROZEN_AGENTS:
            mod_path = (
                Path(source_ckpt)
                / COMPONENT_LEARNER_GROUP
                / COMPONENT_LEARNER
                / COMPONENT_RL_MODULE
                / tid
            )
            if not mod_path.exists():
                raise FileNotFoundError(f"Expected RLModule checkpoint missing at: {mod_path}")
            comp_key = f"{COMPONENT_LEARNER_GROUP}/{COMPONENT_LEARNER}/{COMPONENT_RL_MODULE}/{tid}"
            algo.restore_from_path(mod_path, component=comp_key)
            print(f"  [FROZEN]  {JUNCTION_LABELS[tid]:10s} <- loaded cleanly")

        for tid in REPAIR_AGENTS:
            print(f"  [RETRAIN] {JUNCTION_LABELS[tid]:10s} <- freshly initialized weights")

        # Sync restored frozen weights from LearnerGroup -> local EnvRunner
        algo.env_runner_group.sync_weights(
            from_worker_or_learner_group=algo.learner_group,
            policies=list(CORRIDOR_ORDER),
            inference_only=True,
        )
        print("Weights synced to EnvRunner successfully.\n")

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
            json.dump({"completed_iterations": completed_iters, "best_wait": best_wait}, sf, indent=2)
            sf.flush()
            os.fsync(sf.fileno())
        os.replace(tmp_state, state_file)

    def run_det_eval():
        """Deterministic seed=42 eval with Asymmetric PLC + V2I EVP reporting autonomy."""
        eval_cfg = dict(env_cfg)
        eval_cfg["sumo_seed"] = 42
        eval_env = GalleCorridorMARLEnv(eval_cfg)
        rl_mods = {tid: algo.get_module(tid) for tid in CORRIDOR_ORDER}
        e_obs, _ = eval_env.reset()
        e_done = False

        while not e_done:
            e_acts = {}
            with torch.no_grad():
                for tid in CORRIDOR_ORDER:
                    t_obs = torch.tensor(e_obs[tid], dtype=torch.float32).unsqueeze(0)
                    logits = rl_mods[tid].forward_inference({"obs": t_obs})["action_dist_inputs"]
                    act = int(torch.argmax(logits, dim=-1).item())
                    act, _ = eval_env.apply_plc_guard(tid, act, enable_evp=True)
                    e_acts[tid] = act
            e_obs, _, e_terms, e_truncs, _ = eval_env.step(e_acts)
            e_done = bool(e_terms.get("__all__", False) or e_truncs.get("__all__", False))

        kpis = eval_env.get_episode_kpis()
        kat_id, mtl_id = REPAIR_AGENTS[0], REPAIR_AGENTS[1]
        k_tot = max(1, int(eval_env.gb[kat_id]["phase_steps"].sum()))
        m_tot = max(1, int(eval_env.gb[mtl_id]["phase_steps"].sum()))
        kpis["kat_art_pct"] = eval_env.gb[kat_id]["phase_steps"][ARTERIAL_GREEN_ACTION[kat_id]] / k_tot * 100.0
        kpis["mtl_art_pct"] = eval_env.gb[mtl_id]["phase_steps"][ARTERIAL_GREEN_ACTION[mtl_id]] / m_tot * 100.0
        kpis["plc_ov"] = sum(eval_env.gb[tid]["plc_overrides"] for tid in CORRIDOR_ORDER)
        kpis["evp_ov"] = sum(eval_env.gb[tid]["evp_overrides"] for tid in CORRIDOR_ORDER)
        eval_env.close()
        return kpis

    start_time = time.time()
    print("=" * 94)
    print(f"TARGETED POLICY REPAIR: Katubedda & Mt. Lavinia (Iters {start_iter + 1} -> {num_iterations})")
    print("Frozen: Borupana, Belekkade, Maliban, Dehiwala | Det Eval: seed=42 + PLC + V2I EVP every 2 iters")
    print("=" * 94)

    try:
        for i in range(start_iter, num_iterations):
            iter_start = time.time()
            result = algo.train()
            iter_sec = time.time() - iter_start

            env_stats = result.get("env_runners", {})
            total_return = env_stats.get("episode_return_mean", None)
            agent_returns = env_stats.get("agent_episode_returns_mean", {})
            if total_return is None:
                continue

            elapsed_min = (time.time() - start_time) / 60.0
            kat_r = agent_returns.get(REPAIR_AGENTS[0], 0.0)
            mtl_r = agent_returns.get(REPAIR_AGENTS[1], 0.0)
            print(
                f"Iter {i+1:02d}/{num_iterations} | CorridorRet: {float(total_return):+8.1f} "
                f"| Kat:{kat_r:+7.1f} | MtL:{mtl_r:+7.1f} | {iter_sec:.0f}s ({elapsed_min:.1f}m)"
            )

            if (i + 1) == 1 or (i + 1) % 2 == 0 or (i + 1) == num_iterations:
                det = run_det_eval()
                print(
                    f"   [DET+PLC+EVP s42] Wait: {det['mean_wait']:8.1f}s | Stop: {det['mean_stopped']:6.1f} "
                    f"| Spd: {det['mean_speed_kmh']:5.2f} km/h | KatA0:{det['kat_art_pct']:4.1f}% "
                    f"| MtLA0:{det['mtl_art_pct']:4.1f}% | PLC:{det['plc_ov']:2d} | EVP:{det['evp_ov']:2d}"
                )
                # Require autonomous arterial balance (Katubedda >= 40% Galle Rd, MtL <= 82% Galle Rd)
                balanced = (det["kat_art_pct"] >= 40.0) and (45.0 <= det["mtl_art_pct"] <= 82.0)
                if (balanced and det["mean_wait"] < best_wait) or (best_wait == float("inf")):
                    if balanced:
                        best_wait = det["mean_wait"]
                    print(f"   -> SAVING BEST REPAIRED POLICY ({det['mean_wait']:.1f}s | PLC:{det['plc_ov']})...")
                    safe_save_checkpoint(best_repaired_dir)

            safe_save_checkpoint(latest_repaired_dir)
            save_state_atomic(i + 1)

    except KeyboardInterrupt:
        print("\nRepair training paused safely! Re-run `python src/repair_katubedda_mtlavinia.py` to resume.")

    print("\n" + "=" * 94)
    print(f"Repair Session Ended | Best Balanced Wait: {best_wait:.1f}s")
    print(f"Best Repaired Ckpt   : {best_repaired_dir}")
    print("=" * 94)

    algo.stop()
    ray.shutdown()


if __name__ == "__main__":
    repair_policies()