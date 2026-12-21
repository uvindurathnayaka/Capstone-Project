import argparse
import os
import subprocess
import sys

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

COMMANDS = {
    "sanity": ("src/corridor_marl_env.py", "5-step environment & topology sanity check"),
    "baseline": ("src/baseline_corridor.py", "Run Uncoordinated Sri Lankan TOD Baseline (seed=42)"),
    "train": ("src/train_corridor_marl.py", "Train 6-agent Cooperative MARL PPO (pause/resume)"),
    "repair": ("src/repair_katubedda_mtlavinia.py", "Targeted freeze-and-retrain of Katubedda & Mt. Lavinia"),
    "eval": ("src/evaluate_corridor_marl.py", "Evaluate locked v5_final model + Glass-Box report"),
    "dashboard": ("scripts/generate_phase2_dashboard.py", "Run statistical tests + generate 6-panel dashboard"),
    "stress": ("scripts/stress_test_generalization.py", "Run 7-scenario multi-seed generalization stress test"),
    "ablation": ("scripts/compare_v5_candidates.py", "Run 4-way candidate & V2I EVP ablation on seed=42"),
    "diagnose": ("scripts/diagnose_marl_vs_tod.py", "Run edge-level bottleneck & summary diagnostics"),
}


def ensure_environment():
    """Verify SUMO_HOME and core network/route files before running."""
    if "SUMO_HOME" not in os.environ:
        os.environ["SUMO_HOME"] = "/usr/share/sumo"

    for rel in ("envs/galle_corridor.net.xml", "envs/galle_corridor.rou.xml"):
        full = os.path.join(PROJECT_ROOT, rel)
        if not os.path.exists(full):
            print(f"[ERROR] Required SUMO asset missing: {full}")
            sys.exit(1)


def run_script(rel_path, extra_args=None):
    script_path = os.path.join(PROJECT_ROOT, rel_path)
    if not os.path.exists(script_path):
        print(f"[ERROR] Script not found: {script_path}")
        sys.exit(1)

    cmd = [sys.executable, script_path] + (extra_args or [])
    print("\n" + "=" * 86)
    print(f"EXECUTING: {' '.join(cmd)}")
    print("=" * 86)
    result = subprocess.run(cmd, cwd=PROJECT_ROOT)
    if result.returncode != 0:
        print(f"\n[FAILED] {rel_path} exited with status {result.returncode}")
        sys.exit(result.returncode)


def main():
    parser = argparse.ArgumentParser(
        description="A2 Galle Road Cooperative MARL Traffic Control (Phase 2) — Single-Point CLI",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # Register standard single-script subcommands
    for name, (_, help_text) in COMMANDS.items():
        p = sub.add_parser(name, help=help_text)
        if name in ("baseline", "eval"):
            p.add_argument("--gui", action="store_true", help="Launch live SUMO-GUI visualization")
        if name == "stress":
            p.add_argument("--fast", action="store_true", help="Run fast 3-scenario subset (s42, Mod75, Surge115)")
            p.add_argument("--ckpt", type=str, default=None, help="Override checkpoint folder name inside outputs/")

    # End-to-end verification pipeline
    p_pipe = sub.add_parser(
        "pipeline",
        help="Run full reproducible evaluation pipeline: baseline -> eval -> dashboard -> stress",
    )
    p_pipe.add_argument("--fast", action="store_true", help="Use fast 3-scenario stress test inside pipeline")
    p_pipe.add_argument("--skip-stress", action="store_true", help="Skip stress test (run baseline + eval + dashboard only)")

    args = parser.parse_args()
    ensure_environment()

    if args.command == "pipeline":
        run_script("src/baseline_corridor.py")
        run_script("src/evaluate_corridor_marl.py")
        run_script("scripts/generate_phase2_dashboard.py")
        if not args.skip_stress:
            stress_args = ["--fast"] if args.fast else []
            run_script("scripts/stress_test_generalization.py", stress_args)
        print("\n[DONE] Full Phase 2 verification pipeline completed successfully.")
        return

    rel_path, _ = COMMANDS[args.command]
    extra_args = []
    if getattr(args, "gui", False):
        extra_args.append("--gui")
    if getattr(args, "fast", False):
        extra_args.append("--fast")
    if getattr(args, "ckpt", None):
        extra_args.extend(["--ckpt", args.ckpt])

    run_script(rel_path, extra_args)


if __name__ == "__main__":
    main()