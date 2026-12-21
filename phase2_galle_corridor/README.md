# Cooperative Multi-Agent Reinforcement Learning (MARL) for A2 Galle Road Corridor Traffic Signal Control

A Glass-Box Cooperative Multi-Agent Reinforcement Learning (PPO) traffic signal control system engineered and validated in **SUMO** for a **6.7 km arterial corridor along Sri Lanka's A2 Galle Road** (Katubedda to Dehiwala, including 6 signalized junctions and the Dehiwala Flyover).

The system pairs **decentralized local-sensor PPO agents** and a **hybrid directional neighbor communication bus** with a **deployment-only asymmetric hardware PLC safety interlock** and **bounded V2I Emergency Vehicle Preemption (EVP)**—eliminating corridor-wide gridlock cascades while maintaining phase fairness and generalizing across unseen traffic regimes.

---

## Corridor Topology (South → North)

| Order | Junction Name | SUMO Traffic Light ID | Arterial Green Action | Role in Corridor |
| :---: | :--- | :--- | :---: | :--- |
| 1 | **Katubedda** | `cluster_1278003886_50422936` | `A0` | Southern arterial gateway & University/B204 feeder |
| 2 | **Borupana** | `cluster_1249855906_599347546` | `A0` | Mid-south Tier-2 feeder junction |
| 3 | **Belekkade** | `cluster_4798898808_7085506293` | `A0` | High-demand central bottleneck |
| 4 | **Maliban** | `cluster_334472083_7085495071` | `A0` | Mid-north arterial & side-street junction |
| 5 | **Mount Lavinia** | `cluster_10603977996_10603977997` | `A0` | Major commercial bottleneck |
| 6 | **Dehiwala** | `1533913602` | `A2` | Northern terminus beneath Dehiwala Flyover |

---

## Architecture & Key Engineering Design

1. **Decentralized Perception + Hybrid Directional Neighbor Bus (`src/corridor_marl_env.py`)**
   * Each junction observes purely local stop-bar lane telemetry (density, queue, active phase, normalized elapsed green clock, per-phase max waiting time, and local ambulance flags) plus an **8-feature directional neighbor bus** exchanged with immediate South and North neighbors: arterial release status, directional physical saturation, **≥80% physical overload alert**, and neighbor emergency alert.
   * **True Mixed-Fleet Physical Occupancy:** Queue saturation sums actual halted vehicle lengths (`getLength() + 1.5 m`) over a 200 m stop-bar zone rather than assuming uniform car lengths, preventing false overload alerts under Sri Lankan motorcycle/three-wheeler mixes.
   * **Strict Shared-Lane Red-Link Tracking:** Tracks `phase_red_lanes` so single lanes with split movements (e.g., Katubedda Campus Road `L0`) are never misclassified as served while a turning movement remains blocked on Red.

2. **Unhackable Bilateral Game-Theoretic Reward & Zero-Inversion Training**
   * **Zero Silent Training Overrides:** Hardware safety shields are **never** invoked during PPO rollouts, eliminating Action-Override Credit Inversion. Fairness and asymmetric max-green bounds (`120 s` Arterial / `45 s` Side / `20 s` Filter) are learned directly through smooth overtime and starvation penalties.
   * **Prosocial Utility (`70%` Local + `30%` Immediate Neighbors):** Combines `diff-waiting-time` and uncapped logarithmic queue pressure (`-0.60 * log1p(total_queued / 10.0)`) with a non-choking spillback penalty triggered *only* when flushing into a physically overloaded (≥80%) neighbor after receiving at least `30 s` of arterial green while ≥3 side-street vehicles wait.
   * **Targeted Freeze-and-Retrain Policy Repair (`src/repair_katubedda_mtlavinia.py`):** Converged policies (`Borupana`, `Belekkade`, `Maliban`, `Dehiwala`) were frozen while repairing Katubedda's perimeter-gating bottleneck, producing the final **`corridor_marl_v5_final`** 5+1 hybrid policy (Repaired Katubedda + Locked Mount Lavinia + 4 Frozen junctions).

3. **Deployment-Only Asymmetric Hardware PLC Interlock & Bounded V2I EVP**
   * Applied strictly at evaluation/deployment via `apply_plc_guard()`:
     * **Bounded V2I Emergency Preemption:** Holds green for an approaching ambulance or preempts red-blocked approaches (after `15 s` min-green for Galle Road, or `30 s` arterial green for side streets), strictly subordinate to hardware `max_green` so downstream congestion can never cause infinite holds.
     * **Asymmetric Max-Green Interlock:** Rotates to the competing phase unblocking the longest-waiting red lane only if an agent exceeds `120 s` (Arterial), `45 s` (Side Street), or `20 s` (Right-Turn Filter) *and* halted vehicles are waiting.

4. **Glass-Box Auditing**
   * Every evaluation prints per-junction phase splits, switch counts, overtime violations (`Ovt`), overload alerts (`OvlSent`), spillback flushes (`SpillFlush`), PLC/EVP intervention counts, and 5-term reward decomposition (`R_Local`, `R_Starve`, `R_GameThy`, `R_Corridor`, `R_Emerg`).

---

## Primary Benchmark Results (`sumo_seed=42`: Uncoordinated TOD vs. MARL `v5_final`)

### 1. Corridor-Wide System Performance & Statistical Verification (720 Timesteps)

| Metric | Sri Lankan TOD Baseline | MARL (`v5_final` + PLC + EVP) | Change | Statistical Significance |
| :--- | :---: | :---: | :---: | :--- |
| **Mean System Waiting Time** | `1,236,556.27 s` | **`82,121.48 s`** | **`-93.36%`** | Welch $t=+18.22$ ($p=2.6\times10^{-61}$), MW-U $p=2.0\times10^{-29}$, $d=+0.96$ |
| **P99 Tail Waiting Time** | `5,667,591.07 s` | **`280,441.56 s`** | **`-95.05%`** | Eliminates peak shockwave cascade |
| **Mean Stopped Vehicles** | `2,058.89 veh` | **`806.96 veh`** | **`-60.81%`** | Welch $t=+20.07$ ($p=9.7\times10^{-74}$), MW-U $p=7.2\times10^{-37}$, $d=+1.06$ |
| **Mean Network Speed** | `10.82 km/h` | **`16.01 km/h`** | **`+47.96%`** | Welch $t=-10.18$ ($p=1.7\times10^{-23}$), MW-U $p=3.1\times10^{-31}$, $d=-0.54$ |
| **Completed Trips (All)** | `2,384` | **`4,365`** | **`+83.10%`** | `+1,981` net additional trips completed within 1 hour |
| **Completed End-to-End (>5 km)** | `575` | **`988`** | **`+71.83%`** | `+413` additional full-corridor completions |
| **Completed Ambulances** | `13` | **`21`** | **`+61.54%`** | `+8` peak-hour ambulances rescued from gridlock |
| **Ambulance Mean Wait (All)** | `251.46 s` | **`170.14 s`** | **`-32.34%`** | P95 Wait reduced `-43.75%` (`670.20 s → 377.00 s`) |

*Safety & Glass-Box Audit (`seed=42`):* `Ovt = 0` and `SpillFlush = 0` across all 6 junctions (`PLC_Overrides = 37`, `EVP_Overrides = 141`).

### 2. Per-Junction Mean Stopped Queue Reduction (6 / 6 Improved)

| Junction (South → North) | TOD Baseline | MARL (`v5_final`) | Queue Change | Autonomous Arterial Split |
| :--- | :---: | :---: | :---: | :---: |
| **Katubedda** | `46.2 veh` | **`21.6 veh`** | **`-53.2%`** | `A0: 49.0% / A2: 51.0%` |
| **Borupana** | `12.6 veh` | **`7.0 veh`** | **`-44.7%`** | `A0: 55.8% / A2: 44.2%` |
| **Belekkade** | `134.7 veh` | **`86.5 veh`** | **`-35.8%`** | `A0: 70.4% / A1: 29.6%` |
| **Maliban** | `4.6 veh` | **`2.4 veh`** | **`-48.9%`** | `A0: 48.8% / A2: 51.2%` |
| **Mount Lavinia** | `53.2 veh` | **`42.1 veh`** | **`-20.9%`** | `A0: 84.3% / A1: 15.7%` |
| **Dehiwala** | `5.9 veh` | **`5.8 veh`** | **`-1.4%`** | `A2: 57.8% / A0: 42.2%` |

### 3. Unbiased Matched-Cohort Verification (Identical Vehicle IDs Completed in Both Runs)

Comparing only vehicles that completed under **both** controllers eliminates survivorship bias caused by TOD trapping peak-hour vehicles on the network (`+2,045` trips rescued exclusively by MARL vs. `64` TOD-only):

| Matched Cohort (`seed=42`) | Sample (`n`) | TOD Baseline | MARL (`v5_final`) | Change | Paired Wilcoxon $p$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **All Matched: Wait Time** | `2,320` | `177.58 s` | **`140.75 s`** | **`-20.74%`** | `5.58e-15` |
| **All Matched: Trip Duration** | `2,320` | `707.18 s` | **`665.56 s`** | **`-5.89%`** | `1.52e-06` |
| **All Matched: Time Loss** | `2,320` | `380.68 s` | **`339.19 s`** | **`-10.90%`** | `2.24e-06` |
| **End-to-End (>5 km): Wait Time** | `575` | `183.61 s` | **`159.04 s`** | **`-13.38%`** | `5.38e-06` |
| **End-to-End (>5 km): Duration** | `575` | `1,088.88 s` | **`1,078.00 s`** | **`-1.00%`** | `8.64e-01` |
| **Matched Ambulances: Wait Time** | `13` | `251.46 s` | **`179.46 s`** | **`-28.63%`** | `4.24e-01` *(+8 rescued)* |

![Phase 2 Corridor Evaluation Dashboard](outputs/phase2_final_dashboard.png)

---

## 7-Scenario Generalization & Stress-Test Matrix

Evaluated zero-shot (frozen `corridor_marl_v5_final` weights) across unseen random seeds, off-peak demand (`75%`), extreme surge (`115%`), ±120 s departure jitter, and a `+40%` cross-street surge:

| Scenario | Seed | Wait % | Stopped % | Speed % | Trips % | Matched All Wait % | Matched Thru % | Matched Amb Wait % | Amb Comp | PLC / EVP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1_Nominal_s42` | 42 | `-93.4%` | `-60.8%` | `+48.0%` | `+83.1%` | `-20.7%` | `-1.0%` | `-28.6%` | `13 → 21` | `37 / 141` |
| `2_Nominal_s101` | 101 | `-45.3%` | `-34.3%` | `+23.9%` | `+23.1%` | `-27.9%` | `+2.5%` | `-65.8%` | `13 → 13` | `58 / 92` |
| `3_Nominal_s202` | 202 | `-86.8%` | `-50.0%` | `+27.8%` | `+39.0%` | `+2.8%` | `+5.3%` | `-45.2%` | `19 → 16` | `40 / 307` |
| `4_Moderate_75%` | 303 | `-5.5%` | `-21.1%` | `+7.7%` | `+5.2%` | `-8.9%` | `+0.8%` | `-24.7%` | `24 → 27` | `37 / 203` |
| `5_HeavySurge_115%` | 404 | `+7.1%` | `-14.0%` | `+9.5%` | `+4.6%` | `+1.7%` | `+16.5%` | `-42.1%` | `19 → 13` | `51 / 159` |
| `6_UnseenJitter_100%` | 505 | `+53.8%` | `-11.3%` | `+12.9%` | `+6.9%` | `-47.6%` | `-13.5%` | `-79.6%` | `21 → 14` | `59 / 238` |
| `7_CrossStreet_Surge` | 606 | `-40.3%` | `-27.5%` | `+13.3%` | `+27.1%` | `-17.7%` | `+7.6%` | `-2.8%` | `12 → 13` | `61 / 193` |
| **MEAN ACROSS ALL 7** | — | **`-30.0%`** | **`-31.3%`** | **`+20.4%`** | **`+27.0%`** | **`-16.9%`** | **`+2.6%`** | **`-41.3%`** | `17 → 17` | `49 / 190` |

* **7 / 7 Scenario Wins:** Stopped Vehicles (`-31.3%`), Network Speed (`+20.4%`), Completed Throughput (`+27.0%`), and Matched Ambulance Wait (`-41.3%`).

![7-Scenario Generalization Stress Test](outputs/stress_test/generalization_benchmark.png)

---

## Architecture & V2I EVP Ablation (`sumo_seed=42`)

| Candidate | Wait % | Stopped % | Speed % | Trips % | M-AllW % | M-Thru % | M-AmbW % | Amb Comp | PLC / EVP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A_Locked_v5 + EVP` | `-96.0%` | `-58.9%` | `+45.1%` | `+71.2%` | `+21.5%` | `+14.6%` | `-35.9%` | `13 → 17` | `101 / 105` |
| `B_Repaired_v5 + EVP` | `-92.9%` | `-54.9%` | `+35.2%` | `+70.1%` | `+1.0%` | `+16.1%` | `+3.1%` | `13 → 20` | `30 / 259` |
| **`C_Hybrid (v5_final) + EVP`** | **`-93.4%`** | **`-60.8%`** | **`+48.0%`** | **`+83.1%`** | **`-20.7%`** | **`-1.0%`** | **`-28.6%`** | **`13 → 21`** | **`37 / 141`** |
| `D_Hybrid (v5_final) No EVP` | `-62.6%` | `-42.6%` | `+31.8%` | `+55.1%` | `-25.4%` | `-0.4%` | `-11.4%` | `13 → 13` | `67 / 0` |

---

## Repository Structure

```text
.
├── main.py                              # Single-point CLI entrypoint for all workflows
├── requirements.txt                     # Python dependencies
├── .gitignore                           # Excludes heavy XML/training logs; tracks final model & plots
├── envs/
│   ├── galle_corridor.net.xml           # 6.7 km A2 Galle Road network (6 junctions + flyover)
│   └── galle_corridor.rou.xml           # Calibrated 3-tier Sri Lankan mixed-traffic demand
├── src/
│   ├── corridor_marl_env.py             # v5 MARL environment + Hybrid Neighbor Bus + PLC/EVP guard
│   ├── baseline_corridor.py             # Uncoordinated Sri Lankan Time-of-Day (TOD) baseline
│   ├── train_corridor_marl.py           # Full 6-agent PPO training with pause/resume support
│   ├── repair_katubedda_mtlavinia.py    # Targeted 2-agent freeze-and-retrain repair script
│   └── evaluate_corridor_marl.py        # Deterministic direct-load evaluation + Glass-Box report
├── scripts/
│   ├── generate_phase2_dashboard.py     # Hypothesis tests, matched-cohort audit & 6-panel dashboard
│   ├── stress_test_generalization.py    # 7-scenario multi-seed generalization stress test
│   ├── compare_v5_candidates.py         # 4-way candidate & V2I EVP ablation script
│   ├── diagnose_marl_vs_tod.py          # Edge-level bottleneck diagnostics
│   └── explain_marl_agents.py           # Policy behavior & feature attribution audit
└── outputs/
    ├── corridor_marl_v5_final/          # Locked 6-agent PyTorch RLModules (inference-ready)
    ├── phase2_final_dashboard.png       # 6-panel primary benchmark figure
    └── stress_test/
        ├── generalization_results.csv   # Full 7-scenario generalization table
        └── generalization_benchmark.png # 4-panel generalization chart
```

---

## Prerequisites & Setup

### 1. System Requirements
* **SUMO (Simulation of Urban MObility)** `>= 1.18.0` installed on Ubuntu/Linux (`sumo` and `sumo-gui` on `PATH`).
* **Python** `3.10+`

```bash
# Ubuntu installation for SUMO (if not already installed)
sudo apt-get update && sudo apt-get install -y sumo sumo-tools sumo-doc
export SUMO_HOME=/usr/share/sumo
```

### 2. Python Environment

```bash
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# Optional: install CPU-only PyTorch first to avoid ~2.5 GB CUDA downloads
pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

---

## Quick Start (Single-Point CLI via `main.py`)

All evaluation and stress-test commands load the 6 PyTorch `RLModule` checkpoints directly from `outputs/corridor_marl_v5_final/` without Ray cluster startup overhead.

```bash
# 1. Verify SUMO network topology & 5-step environment sanity check
python main.py sanity

# 2. Reproduce full seed=42 benchmark (TOD Baseline -> MARL v5_final -> Statistical Dashboard)
python main.py pipeline --skip-stress

# 3. Launch live side-by-side SUMO-GUI visual demos
python main.py baseline --gui
python main.py eval --gui

# 4. Run generalization stress tests
python main.py stress --fast   # Fast 3-scenario subset (Nominal s42, Moderate 75%, Heavy Surge 115%)
python main.py stress          # Full 7-scenario multi-seed stress-test matrix

# 5. Re-run full 6-agent PPO training or targeted 2-agent repair (pause/resume supported)
python main.py train
python main.py repair
```

Run `python main.py --help` to view all available subcommands and flags.

---

## Reproducibility Notes

* **Deterministic Baseline Parity:** Both `src/baseline_corridor.py` and `src/evaluate_corridor_marl.py` lock `sumo_seed=42` on the identical calibrated demand file (`envs/galle_corridor.rou.xml`), while `scripts/stress_test_generalization.py` seeds all derived route generators (`303`, `404`, `505`, `606`) deterministically so matched vehicle IDs align 1-to-1 between TOD and MARL.
* **Lightweight Deployment:** At inference time, each junction's policy runs as a standalone PyTorch `RLModule` (`RLModule.from_checkpoint`) executing in milliseconds per 5-second control step on CPU.

