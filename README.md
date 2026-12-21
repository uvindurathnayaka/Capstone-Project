# Adaptive Traffic Signal Control for Sri Lanka's A2 Galle Road Corridor (RL & Cooperative MARL)

**Author:** Uvindu Maneesha — Masters of Data Science & Artificial Intelligence, University of Moratuwa

A two-phase Intelligent Transportation Systems (ITS) capstone progressing from single-intersection Reinforcement Learning at Katubedda Junction to full **Glass-Box Cooperative Multi-Agent Reinforcement Learning (MARL)** across a 6.7 km arterial corridor in **SUMO**.

---

## Project Phases

| Phase | Folder | Scope & Architecture | Key Deliverables |
| :---: | :--- | :--- | :--- |
| **Phase 1** | [`phase1_katubedda/`](./phase1_katubedda/) | Single-intersection PPO (`sumo-rl` + Ray RLlib) at **Katubedda Junction** (A2 Galle Rd / B204) with OSM/Netedit sanitization, 5-class JICA mixed-fleet demand, and 3-phase Sri Lankan TOD baseline | Calibrated single-junction SUMO network, TOD vs. PPO benchmark, EDA & MDP pipeline |
| **Phase 2** | [`phase2_galle_corridor/`](./phase2_galle_corridor/) | **6.7 km A2 Galle Road Corridor** (Katubedda → Dehiwala, 6 signalized junctions + Dehiwala Flyover, 341 links) using 6 decentralized PPO agents (`corridor_marl_v5_final` 5+1 Hybrid), 8-feature directional neighbor bus, deployment-only asymmetric PLC caps (`120 s / 45 s / 20 s`), and bounded V2I Emergency Vehicle Preemption (EVP) | Single-point CLI (`main.py`), locked standalone PyTorch `RLModule` checkpoints, statistical proofs, 7-scenario stress test |

---

## Phase 2 Headline Benchmark (`sumo_seed=42`, Uncoordinated TOD vs. `corridor_marl_v5_final`)

* **Mean System Waiting Time:** `−93.36%` (`1,236,556 s → 82,121 s`, Welch $p = 2.6\times10^{-61}$, Cohen's $d = +0.96$)
* **Mean Stopped Vehicles:** `−60.81%` (`2,059 → 807 veh`), with halted queues reduced across **all 6 junctions simultaneously**
* **Mean Network Speed:** `+47.96%` (`10.82 → 16.01 km/h`)
* **Completed Throughput:** `+83.10%` total trips (`2,384 → 4,365`) and `+61.54%` completed ambulances (`13 → 21`)
* **Unbiased Matched-Cohort Proof ($n=2,320$):** `−20.74%` wait (Wilcoxon $p = 5.58\times10^{-15}$), `−28.63%` matched ambulance wait, `+2,045` extra peak vehicles rescued
* **Zero-Shot 7-Scenario Generalization:** **7/7 wins** in stopped vehicles (`−31.3%` mean), speed (`+20.4%`), throughput (`+27.0%`), and matched ambulance wait (`−41.3%`)

---

## Quick Start (Phase 2)

```bash
cd phase2_galle_corridor
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# Verify topology & standalone CPU policy loading
python main.py sanity

# Reproduce seed=42 TOD vs. MARL benchmark + statistical dashboard
python main.py pipeline --skip-stress

# Launch live SUMO-GUI demos
python main.py baseline --gui
python main.py eval --gui
```

See [`phase2_galle_corridor/README.md`](./phase2_galle_corridor/README.md) for full methodology, ablation tables, and reproducibility details.