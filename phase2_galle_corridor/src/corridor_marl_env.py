import os
import xml.etree.ElementTree as ET
import numpy as np
import gymnasium as gym
from ray.rllib.env.multi_agent_env import MultiAgentEnv

if "SUMO_HOME" not in os.environ:
    os.environ["SUMO_HOME"] = "/usr/share/sumo"

from sumo_rl import SumoEnvironment

# Exact South -> North corridor chain (Katubedda -> Dehiwala)
CORRIDOR_ORDER = [
    "cluster_1278003886_50422936",      # 0: Katubedda Jct
    "cluster_1249855906_599347546",     # 1: Borupana Jct
    "cluster_4798898808_7085506293",    # 2: Belekkade Jct
    "cluster_334472083_7085495071",     # 3: Maliban Jct
    "cluster_10603977996_10603977997",  # 4: Mount Lavinia Jct
    "1533913602",                       # 5: Dehiwala Jct
]

JUNCTION_LABELS = {
    "cluster_1278003886_50422936": "Katubedda",
    "cluster_1249855906_599347546": "Borupana",
    "cluster_4798898808_7085506293": "Belekkade",
    "cluster_334472083_7085495071": "Maliban",
    "cluster_10603977996_10603977997": "MtLavinia",
    "1533913602": "Dehiwala",
}

ARTERIAL_GREEN_ACTION = {
    "cluster_1278003886_50422936": 0,
    "cluster_1249855906_599347546": 0,
    "cluster_4798898808_7085506293": 0,
    "cluster_334472083_7085495071": 0,
    "cluster_10603977996_10603977997": 0,
    "1533913602": 2,  # Dehiwala: Action 2 is Galle Rd N-S
}

NEIGHBOR_MAP = {
    CORRIDOR_ORDER[i]: (
        CORRIDOR_ORDER[i - 1] if i > 0 else None,
        CORRIDOR_ORDER[i + 1] if i < len(CORRIDOR_ORDER) - 1 else None,
    )
    for i in range(len(CORRIDOR_ORDER))
}

# ==============================================================================
# v5 ZERO-INVERSION COOPERATIVE REWARD & TRUE PHYSICAL OCCUPANCY PARAMETERS
# ==============================================================================
OVERLOAD_THRESH = 0.80        # Hybrid alert triggers at >= 80% TRUE physical queue fill
APPROACH_ZONE_M = 200.0       # Stop-bar physical queue measurement zone (meters)
ARTERIAL_MAX_GREEN_S = 120    # Galle Road arterial max green
SIDE_MAX_GREEN_S = 45         # Cross-street / Tier 2 feeder max green
FILTER_MAX_GREEN_S = 20       # Short right-turn filter arrow max green
STARVE_PENALTY_START_S = 90.0 # Smooth starvation penalty starts above 90s on any red lane
METER_MIN_ART_GREEN_S = 30    # Never penalize Galle Rd metering until it got >= 30s green

# 1. Local Self-Management (Uncapped Log Queue + Phase 1 Diff-Wait + Voluntary Fairness)
DIFF_WAIT_CLIP = 4.0
W_DIFF_WAIT = 0.60
W_LOCAL_QUEUE = 0.60          # -0.60 * log1p(total_queued / 10.0) -> strong gradient even at 150 veh
W_STARVE_SCALE = 0.80         # Scales up to -1.60/step if a red lane is starved
W_OVERTIME_BASE = -1.00       # Direct penalty for exceeding max_green while competing lanes wait
W_EMPTY_FILTER = -0.35        # Discourages holding a right-turn filter arrow when empty

# 2. Unhackable Prosocial Game-Theoretic Coupling + Non-Choking Spillback Guard
ALPHA_NEIGHBOR = 0.30         # 70% own traffic + 30% immediate neighbors' traffic
GT_SPILLBACK_PENALTY = -0.35  # Applied ONLY after >=30s arterial green & side street has >=3 cars

# 3. Small Corridor Flow Bonus & Actionable Emergency Priority
LAMBDA_CORRIDOR = 0.25
EMG_SPEED_THRESH = 5.0
EMG_LOCAL_GREEN_MOVE = +1.00
EMG_LOCAL_RED_BLOCK = -1.20
EMG_NEIGHBOR_PREEMPT = 0.25


def _parse_ambulance_ids(route_path):
    root = ET.parse(route_path).getroot()
    amb_ids = set()
    for tag in ("trip", "vehicle"):
        for elem in root.findall(tag):
            if elem.attrib.get("type") == "ambulance":
                amb_ids.add(elem.attrib["id"])
    return amb_ids


def _parse_network_topology(net_path):
    root = ET.parse(net_path).getroot()

    lane_meta = {}
    for edge in root.findall("edge"):
        eid = edge.attrib.get("id", "")
        if eid.startswith(":"):
            continue
        etype = edge.attrib.get("type", "")
        ename = edge.attrib.get("name", "")
        is_galle = (
            (etype == "highway.trunk")
            or ("Galle" in ename)
            or (eid in ("E2", "E4", "E12", "-E12", "E13", "E14"))
        )
        for lane in edge.findall("lane"):
            lid = lane.attrib["id"]
            length = float(lane.attrib.get("length", 100.0))
            shape_pts = lane.attrib.get("shape", "").strip().split()
            dx, dy = 0.0, 0.0
            if len(shape_pts) >= 2:
                p0 = [float(v) for v in shape_pts[0].split(",")]
                p1 = [float(v) for v in shape_pts[-1].split(",")]
                dx, dy = p1[0] - p0[0], p1[1] - p0[1]
            lane_meta[lid] = (length, is_galle, dx, dy)

    link_lanes = {}
    for conn in root.findall("connection"):
        tid = conn.attrib.get("tl")
        if tid in JUNCTION_LABELS:
            idx = int(conn.attrib["linkIndex"])
            lane_id = f"{conn.attrib['from']}_{conn.attrib['fromLane']}"
            link_lanes.setdefault(tid, {})[idx] = lane_id

    phase_green_lanes = {}
    phase_red_lanes = {}
    phase_full_lanes = {}
    filter_phases = {}

    for tl in root.findall("tlLogic"):
        tid = tl.attrib.get("id")
        if tid not in JUNCTION_LABELS:
            continue
        g_list, r_list, full_list = [], [], []
        f_set = set()
        act_idx = 0
        for p in tl.findall("phase"):
            state = p.attrib["state"]
            dur = float(p.attrib.get("duration", 30.0))
            if "y" in state.lower():
                continue

            g_lanes = set()
            r_lanes = set()
            for i, ch in enumerate(state):
                lid = link_lanes.get(tid, {}).get(i)
                if lid is None:
                    continue
                if ch in ("G", "g"):
                    g_lanes.add(lid)
                elif ch in ("r", "R"):
                    r_lanes.add(lid)

            g_list.append(g_lanes)
            r_list.append(r_lanes)
            full_list.append(g_lanes - r_lanes)

            if dur <= 10.0:
                f_set.add(act_idx)
            act_idx += 1

        phase_green_lanes[tid] = g_list
        phase_red_lanes[tid] = r_list
        phase_full_lanes[tid] = full_list
        filter_phases[tid] = f_set

    return phase_green_lanes, phase_red_lanes, phase_full_lanes, filter_phases, lane_meta


class GalleCorridorMARLEnv(MultiAgentEnv):
    """
    v5 Glass-Box Cooperative MARL Environment for the A2 Galle Road Corridor.
      - Zero silent action overrides (eliminates Action-Override Credit Inversion)
      - True physical mixed-fleet queue occupancy for hybrid 80% overload alerts
      - Non-choking bilateral Game-Theory spillback metering + uncapped log queue pressure
    """

    def __init__(self, config=None):
        super().__init__()
        config = config or {}

        base_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.abspath(os.path.join(base_dir, ".."))
        os.chdir(project_root)

        self.net_path = config.get("net_file", os.path.join(project_root, "envs", "galle_corridor.net.xml"))
        self.route_path = config.get("route_file", os.path.join(project_root, "envs", "galle_corridor.rou.xml"))
        self.out_csv_name = config.get("out_csv_name", None)
        self.use_gui = config.get("use_gui", False)
        self.num_seconds = config.get("num_seconds", 3600)
        self.delta_time = config.get("delta_time", 5)
        self.min_green = config.get("min_green", 15)
        self.yellow_time = config.get("yellow_time", 2)
        self.sumo_seed = config.get("sumo_seed", "random")
        self.overload_thresh = config.get("overload_thresh", OVERLOAD_THRESH)
        self.additional_sumo_cmd = config.get("additional_sumo_cmd", "--collision.action none")

        self.ambulance_ids = _parse_ambulance_ids(self.route_path)
        (
            self.phase_green_lanes,
            self.phase_red_lanes,
            self.phase_full_lanes,
            self.filter_phases,
            self.lane_meta,
        ) = _parse_network_topology(self.net_path)

        self.sumo_env = SumoEnvironment(
            net_file=self.net_path,
            route_file=self.route_path,
            out_csv_name=self.out_csv_name,
            use_gui=self.use_gui,
            num_seconds=self.num_seconds,
            delta_time=self.delta_time,
            min_green=self.min_green,
            yellow_time=self.yellow_time,
            single_agent=False,
            reward_fn="diff-waiting-time",
            sumo_seed=self.sumo_seed,
            additional_sumo_cmd=self.additional_sumo_cmd,
        )

        self.agents = list(CORRIDOR_ORDER)
        self.possible_agents = list(CORRIDOR_ORDER)

        self.action_spaces = {}
        self.observation_spaces = {}
        for tid in self.possible_agents:
            a_space = (
                self.sumo_env.action_spaces(tid)
                if callable(self.sumo_env.action_spaces)
                else self.sumo_env.action_spaces[tid]
            )
            o_space = (
                self.sumo_env.observation_spaces(tid)
                if callable(self.sumo_env.observation_spaces)
                else self.sumo_env.observation_spaces[tid]
            )
            self.action_spaces[tid] = a_space
            aug_dim = int(o_space.shape[0]) + 1 + 2 * int(a_space.n) + 8
            self.observation_spaces[tid] = gym.spaces.Box(
                low=0.0, high=10.0, shape=(aug_dim,), dtype=np.float32
            )

        self._cached_lane_to_jct = {}
        self._dir_lanes = {}
        self._current_phase = {tid: 0 for tid in self.possible_agents}
        self._green_hold_steps = {tid: 0 for tid in self.possible_agents}
        self._last_jct_emg = {}
        self._ep_wait_sum = 0.0
        self._ep_stop_sum = 0.0
        self._ep_speed_sum = 0.0
        self._ep_steps = 0
        self._init_glassbox_stats()

    def _init_glassbox_stats(self):
        self._ep_wait_sum = 0.0
        self._ep_stop_sum = 0.0
        self._ep_speed_sum = 0.0
        self._ep_steps = 0
        self.gb = {
            tid: {
                "phase_steps": np.zeros(self.action_spaces[tid].n, dtype=int),
                "switches": 0,
                "overtime_steps": 0,
                "plc_overrides": 0,
                "evp_overrides": 0,
                "overload_alerts_sent": 0,
                "spillback_flushes": 0,
                "emg_events": 0,
                "emg_served": 0,
                "r_local": 0.0,
                "r_starve": 0.0,
                "r_game": 0.0,
                "r_corridor": 0.0,
                "r_emg": 0.0,
            }
            for tid in self.possible_agents
        }

    def get_episode_kpis(self):
        steps = max(1, self._ep_steps)
        art_pcts = []
        tot_ovt = 0
        for tid in CORRIDOR_ORDER:
            g = self.gb[tid]
            t_steps = max(1, int(g["phase_steps"].sum()))
            art_p = ARTERIAL_GREEN_ACTION[tid]
            art_pcts.append(g["phase_steps"][art_p] / t_steps * 100.0)
            tot_ovt += int(g["overtime_steps"])
        return {
            "mean_wait": self._ep_wait_sum / steps,
            "mean_stopped": self._ep_stop_sum / steps,
            "mean_speed_kmh": (self._ep_speed_sum / steps) * 3.6,
            "min_art_pct": float(min(art_pcts)) if art_pcts else 0.0,
            "total_overtime": tot_ovt,
        }

    def _build_lane_lookups(self):
        self._cached_lane_to_jct = {}
        self._dir_lanes = {}
        for tid in self.possible_agents:
            ts = self.sumo_env.traffic_signals[tid]
            nb, sb, side = [], [], []
            for lid in ts.lanes:
                self._cached_lane_to_jct[lid] = tid
                _, is_galle, dx, dy = self.lane_meta.get(lid, (100.0, False, 0.0, 0.0))
                is_arterial = (abs(dy) > abs(dx)) if tid == "1533913602" else is_galle
                if is_arterial:
                    if dy >= 0:
                        nb.append(lid)
                    else:
                        sb.append(lid)
                else:
                    side.append(lid)
            self._dir_lanes[tid] = {"nb": nb, "sb": sb, "side": side}

    def _physical_saturation(self, lane_ids, lane_halted_m):
        """True physical queue fill ratio in [0, 1] using actual mixed-fleet lengths."""
        if not lane_ids:
            return 0.0
        ratios = []
        for lid in lane_ids:
            length = self.lane_meta.get(lid, (100.0, False, 0.0, 0.0))[0]
            eff_len = max(40.0, min(length, APPROACH_ZONE_M))
            ratios.append(min(1.0, lane_halted_m.get(lid, 0.0) / eff_len))
        return float(np.mean(ratios))

    def _collect_live_telemetry(self):
        sumo = self.sumo_env.sumo
        if sumo is None:
            return {}, {}, 0, []

        active_ids = set(sumo.vehicle.getIDList())
        n_active = len(active_ids)
        active_ambs = active_ids.intersection(self.ambulance_ids)

        amb_info = []
        for vid in active_ambs:
            amb_info.append((vid, sumo.vehicle.getLaneID(vid), sumo.vehicle.getSpeed(vid)))

        jct_state = {}
        for tid in self.possible_agents:
            ts = self.sumo_env.traffic_signals[tid]
            n_act = self.action_spaces[tid].n
            lane_halting = {}
            lane_halted_m = {}
            lane_max_wait = {}

            for lid in ts.lanes:
                h = int(sumo.lane.getLastStepHaltingNumber(lid))
                lane_halting[lid] = h
                max_w = 0.0
                q_meters = 0.0
                if h > 0:
                    for vid in sumo.lane.getLastStepVehicleIDs(lid):
                        if sumo.vehicle.getSpeed(vid) < 0.2:
                            q_meters += float(sumo.vehicle.getLength(vid)) + 1.5
                            w = float(sumo.vehicle.getWaitingTime(vid))
                            if w > max_w:
                                max_w = w
                lane_halted_m[lid] = q_meters
                lane_max_wait[lid] = max_w

            phase_max_wait = np.zeros(n_act, dtype=np.float32)
            phase_halting = np.zeros(n_act, dtype=np.float32)
            for p_idx in range(n_act):
                p_lanes = self.phase_full_lanes[tid][p_idx] or self.phase_green_lanes[tid][p_idx]
                if p_lanes:
                    phase_max_wait[p_idx] = max(lane_max_wait.get(l, 0.0) for l in p_lanes)
                    phase_halting[p_idx] = sum(lane_halting.get(l, 0) for l in p_lanes)

            nb_sat = self._physical_saturation(self._dir_lanes[tid]["nb"], lane_halted_m)
            sb_sat = self._physical_saturation(self._dir_lanes[tid]["sb"], lane_halted_m)
            side_halting = sum(lane_halting.get(l, 0) for l in self._dir_lanes[tid]["side"])

            total_queued = sum(lane_halting.values())
            art_green = 1.0 if ts.green_phase == ARTERIAL_GREEN_ACTION[tid] else 0.0

            red_lanes = self.phase_red_lanes[tid][ts.green_phase]
            unserved_waits = [lane_max_wait[l] for l in ts.lanes if l in red_lanes]
            unserved_halting = sum(lane_halting[l] for l in ts.lanes if l in red_lanes)
            unserved_max_wait = max(unserved_waits) if unserved_waits else 0.0

            jct_state[tid] = {
                "art_green": art_green,
                "total_queued": total_queued,
                "nb_sat": nb_sat,
                "sb_sat": sb_sat,
                "side_halting": side_halting,
                "nb_overload": 1.0 if nb_sat >= self.overload_thresh else 0.0,
                "sb_overload": 1.0 if sb_sat >= self.overload_thresh else 0.0,
                "phase_max_wait": phase_max_wait,
                "phase_halting": phase_halting,
                "unserved_max_wait": unserved_max_wait,
                "unserved_halting": unserved_halting,
            }

        jct_emg = {
            tid: {
                "alert": 0.0,
                "phase_flags": np.zeros(self.action_spaces[tid].n, dtype=np.float32),
                "green_moving": 0,
                "red_blocked": 0,
            }
            for tid in self.possible_agents
        }

        for _, lane_id, speed in amb_info:
            tid = self._cached_lane_to_jct.get(lane_id)
            if tid is None:
                continue
            jct_emg[tid]["alert"] = 1.0
            curr_p = self.sumo_env.traffic_signals[tid].green_phase
            is_red = lane_id in self.phase_red_lanes[tid][curr_p]

            if is_red and speed < EMG_SPEED_THRESH:
                jct_emg[tid]["red_blocked"] += 1
            elif (not is_red) and speed >= EMG_SPEED_THRESH:
                jct_emg[tid]["green_moving"] += 1

            matched_full = False
            for p_idx, full_l in enumerate(self.phase_full_lanes[tid]):
                if lane_id in full_l:
                    jct_emg[tid]["phase_flags"][p_idx] = 1.0
                    matched_full = True
            if not matched_full:
                for p_idx, g_l in enumerate(self.phase_green_lanes[tid]):
                    if lane_id in g_l:
                        jct_emg[tid]["phase_flags"][p_idx] = 1.0

        return jct_state, jct_emg, n_active, amb_info

    def _augment_observations(self, base_obs, jct_state, jct_emg):
        aug_obs = {}
        for tid in self.possible_agents:
            local_vec = np.asarray(base_obs[tid], dtype=np.float32)

            curr_p = self._current_phase[tid]
            cap_s = self._phase_max_green_s(tid, curr_p)
            elapsed_norm = np.array(
                [min(2.0, (self._green_hold_steps[tid] * self.delta_time) / float(cap_s))],
                dtype=np.float32,
            )

            phase_wait_norm = np.clip(jct_state[tid]["phase_max_wait"] / 120.0, 0.0, 2.0)
            emg_phase_vec = jct_emg[tid]["phase_flags"]

            # Hybrid Directional Neighbor Bus (4 South + 4 North)
            south_id, north_id = NEIGHBOR_MAP[tid]
            if south_id is not None:
                s_st = jct_state[south_id]
                s_feats = [
                    s_st["art_green"],
                    s_st["sb_sat"],
                    s_st["sb_overload"],
                    jct_emg[south_id]["alert"],
                ]
            else:
                s_feats = [0.0, 0.0, 0.0, 0.0]

            if north_id is not None:
                n_st = jct_state[north_id]
                n_feats = [
                    n_st["art_green"],
                    n_st["nb_sat"],
                    n_st["nb_overload"],
                    jct_emg[north_id]["alert"],
                ]
            else:
                n_feats = [0.0, 0.0, 0.0, 0.0]

            combined = np.concatenate([
                local_vec,
                elapsed_norm,
                phase_wait_norm,
                emg_phase_vec,
                np.asarray(s_feats + n_feats, dtype=np.float32),
            ])
            aug_obs[tid] = np.clip(combined, 0.0, 10.0)
        return aug_obs

    def reset(self, *, seed=None, options=None):
        reset_out = self.sumo_env.reset()
        base_obs = reset_out[0] if isinstance(reset_out, tuple) else reset_out
        self._build_lane_lookups()
        self._init_glassbox_stats()

        for tid in self.possible_agents:
            self._current_phase[tid] = int(self.sumo_env.traffic_signals[tid].green_phase)
            self._green_hold_steps[tid] = 0

        jct_state, jct_emg, _, _ = self._collect_live_telemetry()
        self._last_jct_emg = jct_emg
        obs = self._augment_observations(base_obs, jct_state, jct_emg)
        infos = {tid: {} for tid in self.possible_agents}
        return obs, infos

    def _phase_max_green_s(self, tid, phase_idx):
        if phase_idx in self.filter_phases[tid]:
            return FILTER_MAX_GREEN_S
        if phase_idx == ARTERIAL_GREEN_ACTION[tid]:
            return ARTERIAL_MAX_GREEN_S
        return SIDE_MAX_GREEN_S

    def apply_plc_guard(self, tid, chosen_action, enable_evp=True):
        """
        Deployment-only hardware PLC safety + Bounded V2I Emergency Preemption layer
        (NEVER called during training -> zero Action-Override Credit Inversion).
          1. Bounded V2I EVP (strictly subordinate to cap_s):
             - Holds green for an approaching ambulance ONLY while hold_s < cap_s.
             - Preempts red-blocked Galle Road ambulance after 15s (min_green), or
               side-street ambulance after 30s of arterial green.
          2. Asymmetric Max-Green Interlock (120s Art / 45s Side / 20s Filter):
             NEVER bypassed — prevents infinite freezes if an ambulance is blocked downstream.
        """
        curr_p = self._current_phase[tid]
        hold_s = self._green_hold_steps[tid] * self.delta_time
        cap_s = self._phase_max_green_s(tid, curr_p)

        # --- Layer 1: Bounded V2I EVP (only active while hold_s < cap_s) ---
        if enable_evp and tid in self._last_jct_emg and hold_s < cap_s:
            flags = self._last_jct_emg[tid]["phase_flags"]
            if float(np.sum(flags)) > 0.5:
                # Case A: Ambulance already on GREEN -> block early switch until cap_s
                if flags[curr_p] > 0.5:
                    if chosen_action != curr_p:
                        self.gb[tid]["evp_overrides"] += 1
                        return curr_p, True
                    return chosen_action, False

                # Case B: Ambulance on RED -> preempt cleanly without starving Galle Road
                art_p = ARTERIAL_GREEN_ACTION[tid]
                if flags[art_p] > 0.5:
                    target_p = art_p
                    min_preempt_s = self.min_green
                else:
                    non_filter = [
                        p for p in range(len(flags))
                        if flags[p] > 0.5 and p not in self.filter_phases[tid]
                    ]
                    target_p = non_filter[0] if non_filter else int(np.argmax(flags))
                    min_preempt_s = 30 if curr_p == art_p else self.min_green

                if hold_s >= min_preempt_s:
                    if target_p != chosen_action:
                        self.gb[tid]["evp_overrides"] += 1
                        return target_p, True
                    return chosen_action, False

        # --- Layer 2: Asymmetric Max-Green Hardware Interlock (NEVER bypassed) ---
        if chosen_action != curr_p or hold_s < cap_s:
            return chosen_action, False

        sumo = self.sumo_env.sumo
        curr_red = self.phase_red_lanes[tid][curr_p]
        best_p, best_score = None, (-1.0, -1)
        for p in range(self.action_spaces[tid].n):
            if p == curr_p:
                continue
            unblocked = curr_red - self.phase_red_lanes[tid][p]
            if not unblocked:
                continue
            q, max_w = 0, 0.0
            for lid in unblocked:
                h = int(sumo.lane.getLastStepHaltingNumber(lid))
                q += h
                if h > 0:
                    for vid in sumo.lane.getLastStepVehicleIDs(lid):
                        w = float(sumo.vehicle.getWaitingTime(vid))
                        if w > max_w:
                            max_w = w
            if q > 0 and (max_w, q) > best_score:
                best_score = (max_w, q)
                best_p = p

        if best_p is not None:
            self.gb[tid]["plc_overrides"] += 1
            return best_p, True
        return chosen_action, False

    def step(self, action_dict):
        # Execute PPO's EXACT chosen actions (zero silent overrides -> zero credit inversion)
        clean_actions = {tid: int(action_dict[tid]) for tid in self.possible_agents}
        step_out = self.sumo_env.step(clean_actions)

        if len(step_out) == 4:
            base_obs, base_rewards, dones, raw_info = step_out
            episode_done = bool(dones.get("__all__", False))
        else:
            base_obs, base_rewards, term, trunc, raw_info = step_out
            episode_done = bool(term.get("__all__", False) or trunc.get("__all__", False))

        if isinstance(raw_info, dict):
            self._ep_wait_sum += float(raw_info.get("system_total_waiting_time", 0.0))
            self._ep_stop_sum += float(raw_info.get("system_total_stopped", 0.0))
            self._ep_speed_sum += float(raw_info.get("system_mean_speed", 0.0))
            self._ep_steps += 1

        for tid in self.possible_agents:
            actual_p = int(self.sumo_env.traffic_signals[tid].green_phase)
            self.gb[tid]["phase_steps"][actual_p] += 1
            if actual_p == self._current_phase[tid]:
                self._green_hold_steps[tid] += 1
            else:
                self.gb[tid]["switches"] += 1
                self._current_phase[tid] = actual_p
                self._green_hold_steps[tid] = 1

        jct_state, jct_emg, n_active, _ = self._collect_live_telemetry()
        self._last_jct_emg = jct_emg    

        # Small Global Corridor Flow Bonus
        n_stopped = float(raw_info.get("system_total_stopped", 0.0)) if isinstance(raw_info, dict) else 0.0
        f_corr = max(0.0, 1.0 - (n_stopped / max(1.0, float(n_active))))
        r_corridor = LAMBDA_CORRIDOR * f_corr

        # 1. Pure Local Traffic Core (Uncapped log queue + Phase 1 diff-waiting-time)
        local_traffic = {}
        local_fairness = {}
        for tid in self.possible_agents:
            st = jct_state[tid]
            curr_p = self._current_phase[tid]
            hold_s = self._green_hold_steps[tid] * self.delta_time
            cap_s = self._phase_max_green_s(tid, curr_p)

            r_diff = W_DIFF_WAIT * float(np.clip(base_rewards[tid], -DIFF_WAIT_CLIP, DIFF_WAIT_CLIP))
            r_queue = -W_LOCAL_QUEUE * float(np.log1p(st["total_queued"] / 10.0))
            local_traffic[tid] = r_diff + r_queue

            # Voluntary Fairness & Max-Green Compliance Penalties (no silent overrides)
            r_fair = 0.0
            unserved_w = st["unserved_max_wait"]
            if unserved_w > STARVE_PENALTY_START_S:
                r_fair -= W_STARVE_SCALE * min(2.0, (unserved_w - STARVE_PENALTY_START_S) / 90.0)

            if hold_s > cap_s and st["unserved_halting"] > 0:
                self.gb[tid]["overtime_steps"] += 1
                r_fair += W_OVERTIME_BASE * min(2.0, 1.0 + (hold_s - cap_s) / 30.0)

            if curr_p in self.filter_phases[tid] and st["phase_halting"][curr_p] == 0:
                r_fair += W_EMPTY_FILTER

            local_fairness[tid] = r_fair

        # 2. Prosocial Game-Theoretic Utility + Non-Choking Spillback Guard
        rewards = {}
        meter_min_steps = METER_MIN_ART_GREEN_S // self.delta_time

        for tid in self.possible_agents:
            st = jct_state[tid]
            south_id, north_id = NEIGHBOR_MAP[tid]
            is_art_green = (st["art_green"] > 0.5)
            has_metered_slice = (self._green_hold_steps[tid] > meter_min_steps)

            if st["nb_overload"] > 0.5 or st["sb_overload"] > 0.5:
                self.gb[tid]["overload_alerts_sent"] += 1

            r_local = (1.0 - ALPHA_NEIGHBOR) * local_traffic[tid]
            r_starve = local_fairness[tid]

            neighbors = [nid for nid in (south_id, north_id) if nid is not None]
            r_game = ALPHA_NEIGHBOR * float(np.mean([local_traffic[nid] for nid in neighbors])) if neighbors else 0.0

            # Non-choking spillback guard: only triggers after >=30s arterial green AND side street has >=3 cars
            if is_art_green and has_metered_slice and st["side_halting"] >= 3:
                if north_id is not None and jct_state[north_id]["nb_overload"] > 0.5 and st["nb_sat"] > 0.15:
                    r_game += GT_SPILLBACK_PENALTY
                    self.gb[tid]["spillback_flushes"] += 1
                if south_id is not None and jct_state[south_id]["sb_overload"] > 0.5 and st["sb_sat"] > 0.15:
                    r_game += GT_SPILLBACK_PENALTY
                    self.gb[tid]["spillback_flushes"] += 1

            # Actionable Emergency Priority (local + immediate neighbor ahead)
            emg_st = jct_emg[tid]
            r_emg = (
                EMG_LOCAL_GREEN_MOVE * emg_st["green_moving"]
                + EMG_LOCAL_RED_BLOCK * emg_st["red_blocked"]
            )
            neighbor_emg = (
                (south_id is not None and jct_emg[south_id]["alert"] > 0.5)
                or (north_id is not None and jct_emg[north_id]["alert"] > 0.5)
            )
            if neighbor_emg and emg_st["alert"] < 0.5:
                r_emg += EMG_NEIGHBOR_PREEMPT if is_art_green else -EMG_NEIGHBOR_PREEMPT

            if emg_st["phase_flags"].sum() > 0:
                self.gb[tid]["emg_events"] += 1
                if emg_st["phase_flags"][self._current_phase[tid]] > 0.5:
                    self.gb[tid]["emg_served"] += 1

            self.gb[tid]["r_local"] += r_local
            self.gb[tid]["r_starve"] += r_starve
            self.gb[tid]["r_game"] += r_game
            self.gb[tid]["r_corridor"] += r_corridor
            self.gb[tid]["r_emg"] += r_emg

            rewards[tid] = float(r_local + r_starve + r_game + r_corridor + r_emg)

        obs = self._augment_observations(base_obs, jct_state, jct_emg)
        terminateds = {tid: episode_done for tid in self.possible_agents}
        terminateds["__all__"] = episode_done
        truncateds = {tid: False for tid in self.possible_agents}
        truncateds["__all__"] = False
        infos = {tid: {} for tid in self.possible_agents}

        return obs, rewards, terminateds, truncateds, infos

    def print_glassbox_report(self):
        print("\n" + "=" * 96)
        print("GLASS-BOX AGENT BEHAVIOR, GAME-THEORY & REWARD DECOMPOSITION REPORT (v5)")
        print("=" * 96)
        for tid in CORRIDOR_ORDER:
            g = self.gb[tid]
            tot = max(1, int(g["phase_steps"].sum()))
            splits = " | ".join(f"A{p}:{g['phase_steps'][p]/tot*100:4.1f}%" for p in range(len(g["phase_steps"])))
            emg_s = f"{g['emg_served']}/{g['emg_events']}" if g["emg_events"] > 0 else "0/0"
            print(
                f"  {JUNCTION_LABELS[tid]:10s} | {splits:32s} | Sw:{g['switches']:3d} "
                f"| Ovt:{g['overtime_steps']:3d} | OvlSent:{g['overload_alerts_sent']:3d} "
                f"| SpillFlush:{g['spillback_flushes']:3d} | Emg:{emg_s}"
            )
        print("-" * 96)
        print(f"  {'Junction':10s} | {'R_Local':>10s} | {'R_Starve':>10s} | {'R_GameThy':>10s} | {'R_Corridor':>10s} | {'R_Emerg':>10s} | {'Total':>10s}")
        print("-" * 96)
        for tid in CORRIDOR_ORDER:
            g = self.gb[tid]
            tot_r = g["r_local"] + g["r_starve"] + g["r_game"] + g["r_corridor"] + g["r_emg"]
            print(
                f"  {JUNCTION_LABELS[tid]:10s} | {g['r_local']:+10.1f} | {g['r_starve']:+10.1f} | "
                f"{g['r_game']:+10.1f} | {g['r_corridor']:+10.1f} | {g['r_emg']:+10.1f} | {tot_r:+10.1f}"
            )
        print("=" * 96)

    def save_csv(self, out_csv_name, episode):
        target = self.sumo_env.unwrapped if hasattr(self.sumo_env, "unwrapped") else self.sumo_env
        target.save_csv(out_csv_name, episode)

    def close(self):
        if self.sumo_env is not None:
            self.sumo_env.close()


if __name__ == "__main__":
    print("Running 5-step GalleCorridorMARLEnv (v5) sanity check...")
    env = GalleCorridorMARLEnv({"num_seconds": 100, "use_gui": False, "sumo_seed": 42})
    obs, _ = env.reset()
    for s in range(5):
        acts = {tid: env.action_spaces[tid].sample() for tid in CORRIDOR_ORDER}
        obs, rews, terms, _, _ = env.step(acts)
    print("KPIs:", env.get_episode_kpis())
    env.print_glassbox_report()
    env.close()
    print("v5 Sanity check PASSED!")