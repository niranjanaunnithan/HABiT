from __future__ import annotations
import networkx as nx
from mesa import Model, Agent
from mesa.time import StagedActivation,BaseScheduler
from mesa.datacollection import DataCollector
import random
from collections import deque
import solara
from matplotlib.figure import Figure
from mesa.space import NetworkGrid
from mesa.visualization import SolaraViz, make_space_matplotlib, make_plot_measure
import json
import numpy as np
import math
import io
import sys
import pandas as pd
from IPython.core.magic import register_line_magic
import gc
import matplotlib.pyplot as plt
from math import ceil
import contextlib
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning, module="mesa.time")
import contextlib, json, pathlib, sys
from copy import deepcopy
import inspect


from pathlib import Path
from typing import Any, Dict


# -----------------------------------------------------------------------------
# config_loader.py  –  centralised parameter loader for Trace_New_MESA_HFG
# -----------------------------------------------------------------------------
"""Load *all* tunable simulation parameters from a single JSON file and expose
   them as module‑level constants so the rest of the codebase can just
   `from config_loader import <NAME>` instead of touching the JSON directly.

   1.  Put your validated JSON next to the project root (default path below).
   2.  **Delete** any hard‑coded defaults in the notebook/script – import the
       constant from here instead (search‑and‑replace is your friend):

         ALLOCATION_METHOD → from config_loader import ALLOCATION_METHOD
         PRIORITY_RULE     → from config_loader import PRIORITY_RULE
         ALPHA / BETA      → … etc.

   3.  In *run_single()* or wherever you spin up NetworkModel, you can still
       override individual knobs on the fly by passing keyword arguments – the
       constants defined here are just *defaults*.

   This file is pure Python and has zero runtime dependencies other than the
   standard library.
"""


# -----------------------------------------------------------------------------
#locate & load the JSON ---------------------------------------------------
# -----------------------------------------------------------------------------
CONFIG_PATH = Path("data/simulations_params_gen_load_shed.json")  # change if you keep it elsewhere

if not CONFIG_PATH.exists():
    raise FileNotFoundError(
        f"Cannot find {CONFIG_PATH!s}. Make sure your JSON sits next to the code "
        "or update CONFIG_PATH in config_loader.py."
    )

with CONFIG_PATH.open() as fh:
    _CFG: Dict[str, Any] = json.load(fh)

# -----------------------------------------------------------------------------
# convenience helpers ------------------------------------------------------
# -----------------------------------------------------------------------------

def _require(section: str, key: str):
    try:
        return _CFG[section][key]
    except KeyError as exc:  # pragma: no cover – fail *loudly* on typos
        raise KeyError(f"Missing {_CFG=} entry for “{section}.{key}”") from exc

# -----------------------------------------------------------------------------
# flatten into module‑level constants (backwards compatibility) ------------
# -----------------------------------------------------------------------------
# ── general ───────────────────────────────────────────────────────────────────
MAX_TIME: int               = _require("general", "max_time")
HARD_LIMIT: int             = _require("general", "hard_limit")
SEED: int                   = _require("general", "seed")
NOISE: float                = _require("general", "noise")
STOCHASTIC_DEMAND: bool     = _require("general", "stochastic_demand")
SCENARIO: str               = _require("general", "SCENARIO")
N_RUNS: int                 = _require("general", "N_RUNS")

# ── power layer ──────────────────────────────────────────────────────────────
PRIORITY_RULE: str          = _require("power", "PRIORITY_RULE").lower()
ALPHA: float                = _require("power", "ALPHA")
BETA: float                 = _require("power", "BETA")

# ── water layer ──────────────────────────────────────────────────────────────
ALLOCATION_METHOD: str      = _require("water", "ALLOCATION_METHOD").lower()
PRIORITY_RULE_WATER: str    = _require("water", "PRIORITY_RULE_WATER").lower()
ALPHA_WATER: float          = _require("water", "ALPHA_WATER")
BETA_WATER: float           = _require("water", "BETA_WATER")

# ── vehicles ─────────────────────────────────────────────────────────────────
GLOBAL_VEHICLE_COUNT: int   = _require("vehicles", "global_vehicle_count")

# ── repair subsystem ─────────────────────────────────────────────────────────
REPAIR_LAMBDA: float        = _require("repair", "REPAIR_LAMBDA")
REPAIR_POLICY: str          = _require("repair", "policy")
REPAIR_CREW_COUNT: int      = _require("repair", "repair_crew_count")
ALPHA_SCORE: float          = _require("repair", "ALPHA_SCORE")
BETA_SCORE: float           = _require("repair", "BETA_SCORE")

# ── misc paths ───────────────────────────────────────────────────────────────
NETWORK_GRAPHML: Path       = Path(_require("paths", "network_graphml"))
FAILURE_SCENARIOS: Path     = Path(_require("paths", "failure_scenarios"))
LOG_DIR: Path              = Path(_require("paths", "log_dir"))
OUTDIR: Path              = Path(_require("paths", "OUTDIR"))

# Ensure directories exist ahead of time ------------------------------------------------
LOG_DIR.mkdir(parents=True, exist_ok=True)
OUTDIR.mkdir(parents=True, exist_ok=True)

# -----------------------------------------------------------------------------
# helper to inject overrides into NetworkModel (optional) ------------------
# -----------------------------------------------------------------------------

def apply_to_model_kwargs(**overrides) -> Dict[str, Any]:
    """Return a kwargs‑dict ready for `NetworkModel(**...)`.

    You *can* still pass explicit arguments later; this helper just centralises
    the mapping from CONFIG titles → constructor kwargs so you don’t forget one.
    """
    kw = dict(
        stochastic_demand=STOCHASTIC_DEMAND,
        noise=NOISE,
        priority_policy=REPAIR_POLICY,
        #global_vehicle_count=GLOBAL_VEHICLE_COUNT,
        #repair_crew_count    = REPAIR_CREW_COUNT,
    )
    kw.update(overrides)
    return kw

# -----------------------------------------------------------------------------
# 5 ▸ expose the raw dict in case advanced code needs it -----------------------
# -----------------------------------------------------------------------------
ALL_PARAMETERS: Dict[str, Any] = _CFG  # last resort access

# -----------------------------------------------------------------------------
# EOF -------------------------------------------------------------------------

import logging, sys
from functools import singledispatchmethod

# ---------- pretty logger -------------------------------------------------
logging.basicConfig(
    stream=sys.stdout,
    level=logging.INFO,
    format="%(message)s"
)
log = logging.getLogger("power")

# colour helpers (optional – ANSI works in Jupyter)
def _g(s): return f"\x1b[32m{s}\x1b[0m"   # green
def _r(s): return f"\x1b[31m{s}\x1b[0m"   # red
def _y(s): return f"\x1b[33m{s}\x1b[0m"   # yellow
# put this right under the import section ––––––––––––––––––––––
DEBUG_STAGE   = True   # log once in every stage method
DEBUG_SNAPSHOT = False  # log once at end-of-tick
# flip either flag when you want to zoom in / out
# --------------------------------------------------------------



def dbg(msg):                      # compact debug print
    print("[DEBUG]", msg)



# @register_line_magic
# def cleanup(line):
#     """Magic to clean up variables, clear garbage, and report memory status."""
#     vars_to_keep = {'In', 'Out', 'exit', 'quit', 'cleanup', 'get_ipython'}
#     user_vars = [var for var in globals() if var not in vars_to_keep and not var.startswith("__")]
#
#     for var in user_vars:
#         del globals()[var]
#
#     gc.collect()
#
#     print(" Cleaned up variables and triggered garbage collection.")

# # G = nx.read_graphml(network_file)

# G.is_directed()

# isolated_nodes = [node for node in G.nodes() if nx.is_isolate(G, node)]
# isolated_nodes

# list(G.nodes(data=True))

class PowerDebugMixin:
    _tickstamp = -1                  # end-of-tick snapshot marker

    # helper for neat fixed-width columns
    def _fmt(self, v):
        if isinstance(v, bool):  return "ON " if v else "OFF"
        if v is None:            return "–– "
        return f"{v:>4}"

    # return the first attribute that exists on self
    def _first(self, *names):
        for n in names:
            if hasattr(self, n):
                return getattr(self, n)
        return None

    def report(self):
        # pick the values once, then build the string
        p   = self._first('power_outflow', 'power_output', 'water_outflow')
        dem = self._first('power_demand',  'water_demand')
        cap = self._first('power_capacity','water_capacity')

        return (
            f"{self.custom_id:<46}"
            f"SW={self._fmt(getattr(self, 'switch', None))} "
            f"OP={self._fmt(getattr(self, 'operational', True))} "
            f"P={self._fmt(p)} "
            f"DEM={self._fmt(dem)} "
            f"CAP={self._fmt(cap)}"
        )

    # unchanged helpers
    def _auto_log(self):
        if DEBUG_STAGE:
            print(self.report())

    def _snapshot(self, tick):
        if DEBUG_SNAPSHOT and self._tickstamp != tick:
            self._tickstamp = tick
            print(self.report())

class Event:
    def __init__(self, time_step, action, description=""):
        self.time_step = time_step
        self.action = action
        self.description = description

    def trigger(self, model):
        print(f"Event Triggered at time step {self.time_step}: {self.description}")
        self.action(model)



class EventManager:
    def __init__(self, repair_probability=0):
        self.events = []
        self.repair_probability = repair_probability

    def add_event(self, event):
        self.events.append(event)

    def load_failure_events_from_config(self, config_file):
        """Load failure events from a configuration file."""
        with open(config_file, 'r') as f:
            config_data = json.load(f)




        for event in config_data["failure_events"]:
            time_step = event["time_step"]
            print("time_step",time_step)
            resources = event["agents"]
            print("resource_names",resources)
            #condition = event.get("condition", "manual")  # Default condition is "manual"
            # ── EventManager.load_failure_events_from_config ──────────────────────
            print(f"[DEBUG] scheduling failure of {resources} at t={time_step}")


            # Define the failure action based on the condition
            def failure_event_action(model, resource_ids= resources):
                """
                Trigger a failure for every resource-name in *resource_ids*
                (e.g. ["Transformer4", "Pump3", .]).

                • Sets the physical_status and operational flags on the real asset
                  (transformer, pump, etc.).
                • Opens the associated RepairTask and unblocks its spur road.
                • Registers that task with the RepairManager so a crew is dispatched.
                """
                for resource in resource_ids:

                    # ─── look up the two agents that share the same resource label ──
                    func_agent = model.assets_by_resource.get(resource)
                    task_agent = model.tasks_by_resource.get(resource)

                    if func_agent is None or task_agent is None:
                        print(f"[failure_event_action] Resource “{resource}” not found.")
                        continue

                    # ── 1 ·  mark the functionality node failed ────────────────────
                    func_agent.physical_status = "failed"
                    func_agent.operational     = False

                    print(f"[DEBUG]   {resource} set to FAILED, task {task_agent.custom_id} opened")


                    # shut off first-hop power / road links if this is a power or vehicle asset
                    model._close_downstream_links(func_agent)

                    # ── 2 ·  open the RepairTask (“red dot”) and unblock its spur ──
                    task_agent.operational = False                 # task turns red
                    model._unblock_task_spur(resource)             # road edge now drivable

                    # ── 3 ·  hand the job to the repair manager ────────────────────
                    model.repair_manager.register_failure(task_agent)

                    print(f"[failure_event_action] {resource} failed; "
                          f"{task_agent.custom_id} dispatched.")


            # Add the failure event to the events list
            self.add_event(Event(time_step, failure_event_action, f"Failure of {resources}"))

    def check_and_trigger_events(self, model, current_time_step):
        """Check and trigger events scheduled for the current time step."""
        for event in self.events:
            if event.time_step == current_time_step:
                event.trigger(model)



class FunctionalityAgent(Agent):
    def __init__(self, model, properties):
        super().__init__(model)
        self.custom_id = properties["node_id"]
        self.properties = properties
        self.resource = properties.get("resource", "")
        self.community_1 = properties.get("Community_1", 0)
        self.community_2 = properties.get("Community_2", 0)
        self.community_3 = properties.get("Community_3", 0)
        self.svs = properties.get("SVS", -99)
        self.criticality = properties.get("Criticality", 0)
        self.community = properties.get("community", "")
        self.infrastructure = properties.get("infrastructure", "")
        self.index = properties.get("index", 0)
        self.type = properties.get("type", "")
        # Failure and repair probabilities
        self.base_failure_prob = properties.get('base_failure_prob', 0.00)#0.01
        self.stress_failure_prob = properties.get('stress_failure_prob', 0.00) #0.05
        self.repair_prob = properties.get('repair_prob', 0.0)#0.1
        # Status properties
        self.physical_status = 'intact'  # 'intact' or 'failed'
        self.operational = True  # True if the component is operational
        self.outage_duration = 0  # Number of time steps the agent has been non-operational


    def check_failure(self):

        if self.physical_status == "intact":
            p_fail = self.base_failure_prob
            if self.is_under_stress():
                p_fail += self.stress_failure_prob

            if random.random() < p_fail:
                # …it breaks
                self.physical_status = "failed"
                self.operational     = False

                #self.outage_duration = +1
                # tell the repair manager and open the task
                self.model.repair_manager.register_failure(self)
                self.model._toggle_task_for_resource(self.resource,
                                                     open_task=True)
        elif self.physical_status == "failed":
            # chance of *self-healing* repair, if you still want that
            if random.random() < self.repair_prob:
                self.physical_status = "intact"
                self.operational     = True
                self.outage_duration = 0
                # (optional) close the task again
                self.model._toggle_task_for_resource(self.resource,
                                                     open_task=False)

    def is_under_stress(self): #TODO
        # Implement logic based on load, upstream failures, etc.
        return False


    def update(self):
        if self.physical_status == "failed":
            print(f" {self.custom_id} is failed.")
        self.operational = self.physical_status != "failed"

        # if not self.operational:
        #     self.outage_duration += 1
        #     print(f"{self.custom_id} outage status: {self.outage_duration}")
        # else:
        #     if self.outage_duration > 0:
        #         self.model.total_outage_times.append(self.outage_duration)
        #         self.outage_duration = 0



    def has_power_supply(self):
        # For Generators and WatertTreatmentPlant(for now), they are self-supplied
        if isinstance(self, GeneratePower):
            return True
        # Check if any upstream agents are operational
        upstream_agents = [self.model.all_agents[edge[0]] for edge in self.model.graph.in_edges(self.custom_id)]
        if not upstream_agents:
            # No upstream agents; for Consumers, they may not have upstream agents
            return False
        for agent in upstream_agents:
            if agent.operational:
                return True
        return False

    def check_dependency_keywords(self, keywords, direction="predecessors", visited=None):
        if visited is None:
            visited = set()
        if self.custom_id in visited:
            return False  # avoid cycles
        visited.add(self.custom_id)

        if direction == "predecessors":
            neighbors = self.model.graph.predecessors(self.custom_id)
        elif direction == "successors":
            neighbors = self.model.graph.successors(self.custom_id)
        else:
            raise ValueError("Direction must be 'predecessors' or 'successors'")

        for keyword in keywords:
            found = False
            for neighbor_id in neighbors:
                if keyword in neighbor_id.lower():
                    agent = self.model.all_agents.get(neighbor_id)
                    if agent and agent.operational:
                        found = True
                        break
            if not found:
                return False
        return True


    def repair(self):       pass
    def generate(self):     pass
    def distribute(self):   pass
    def transport(self):    pass
    def passpower(self):    pass
    def treat(self):        pass
    def passwater(self):    pass
    def pump(self):         pass
    def store(self):        pass
    def consume(self):      pass
    def service(self):      pass
    def direct(self):       pass

#REPAIR_LAMBDA = 0.1

class RepairCrew(Agent):
    def __init__(self, model, custom_id):
        super().__init__(model)
        self.custom_id      = custom_id
        self.state          = "idle"
        self.current_target = None

    # called by RepairManager when the job is assigned
    def assign_repair(self, task_agent, travel_ticks, repair_ticks):
        self.state          = "travel"          # start on the road
        self.current_target = task_agent
        self.travel_left    = travel_ticks
        self.repair_left    = repair_ticks
        print(f" {self.custom_id} → {task_agent.custom_id} "
              f"(travel={travel_ticks}, repair={repair_ticks})")

    # ------------------------------------------------------------------
    def complete_repair(self):
        """
        Crew has spent the required time at current_target → restore the asset and
        reopen any switches that were forced off by upstream failures.
        """
        print(f"[DEBUG]   REPAIRED {self.current_target.custom_id}  "
              f"at step {self.model.schedule.time}")
        task = self.current_target
        if task is None:
            return  # shouldn’t happen

        # Flip the real asset (generator/transformer/whatever) back to intact
        asset = self.model.assets_by_resource.get(task.resource)
        if asset:
            asset.physical_status = "intact"
            asset.operational = True

        # weighted‐outage bookkeeping (unchanged) ─────────────────────
        if asset:
            hrs = getattr(asset, "outage_duration", 0)
            if getattr(asset, "criticality", None) is not None:
                self.model.metrics["crit_weighted_outage"] += asset.criticality * hrs
            if getattr(asset, "svs", None) is not None:
                self.model.metrics["svs_weighted_outage"] += asset.svs * hrs
            asset.outage_duration = 0

        # Mark the RepairTask node “done” and close its spur‐road
        task.operational = True
        self.model._toggle_task_for_resource(task.resource, open_task=False)

        print(f"🔧 {self.custom_id} repaired {task.custom_id}")

        #  Remove bookkeeping from RepairManager
        self.model.repair_manager.failed_agents.discard(task)
        self.model.repair_manager.under_repair.pop(task.custom_id, None)

        # ── ④ NEW: reopen any switches that were forced off earlier ────
        #     We stored them all in model.temporarily_closed_switches.  Now flip them back ON.
        for switch_node in list(self.model.temporarily_closed_switches):
            switch_node.switch = True
            # (optional) if a TransportPower subclass needs to recalc, call ._auto_log() here:
            switch_node._auto_log()
            # remove from the global set so we don’t re‐open it again on the next repair
            self.model.temporarily_closed_switches.discard(switch_node)

        # ⑤ Finish resetting this crew
        self.state = "idle"
        self.current_target = None

        print(f"[step {self.model.schedule.time}] "
              f"{asset.custom_id if asset else task.resource} repaired")


    def repair(self):                    # Just added
        # --- run at most once per global tick --------------------------
        tick = self.model.schedule.time
        if getattr(self, "_last_tick", -1) == tick:
            return                       # already done this tick
        self._last_tick = tick

        # Only the first crew actually calls the manager to avoid duplicates
        if self.custom_id == self.model.repair_crews[0].custom_id:
            self.model.repair_manager.update_repairs()
            self.model.repair_manager.assign_repairs()

        # ── travel phase ────────────────────────────────────────────
        if self.state == "travel":
            self.travel_left -= 1
            # add 1 tick of travel for this crew
            self.model.metrics["crew_travel_ticks"] += 1

            print(f"{self.custom_id} travelling {self.travel_left} tick(s) left")
            if self.travel_left == 0:
                self.state = "repairing"
                print(f"{self.custom_id} arrived at {self.current_target.custom_id}")
            return                          # done for this tick

        # ── on-site repair phase ────────────────────────────────────
        if self.state == "repairing":
            self.repair_left -= 1
            print(f"{self.custom_id} repairing … {self.repair_left} tick(s) left")
            if self.repair_left == 0:
                self.complete_repair()      # flips back to idle


    def check_failure(self):
        pass

    def generate(self):     pass
    def distribute(self):   pass
    def transport(self):    pass
    def passpower(self):    pass
    def treat(self):        pass
    def passwater(self):    pass
    def pump(self):         pass
    def store(self):        pass
    def consume(self):      pass
    def service(self):      pass
    def direct(self):       pass
    def update(self):       pass

# ---- RepairManager Class ----
class RepairManager:
    def __init__(self, model,policy="S1"):
        self.model = model
        self.failed_agents = set()
        self.under_repair = {}  # agent_id -> crew
        self.repair_log = []
        self.policy = policy

    # ── RepairManager helpers ─────────────────────────────────────────────
    def _dependency_depth(self, agent):
        """
        Number of upstream hops to the nearest root.
        Returns the depth found so far if a cycle is encountered.
        """
        graph   = self.model.graph
        cur     = agent.custom_id
        visited = set()
        depth   = 0

        while True:
            if cur in visited:               # cycle detected
                return depth                 # bail out gracefully
            visited.add(cur)

            preds = list(graph.predecessors(cur))
            if not preds:                    # reached a generator / root
                return depth
            cur   = preds[0]                 # follow any predecessor
            depth += 1



    # ---------------- priority selector -----------------
    def _priority_key(self, agent):
        """
        Build the tuple Python’s default sort (ascending) will use.
        Smaller numbers → higher priority.
        """

        # ------------------------------------------------------------------
        # 1) Pull the raw attributes, substituting safe defaults if missing
        # ------------------------------------------------------------------
        svs   = getattr(agent, "svs",          0)              # 0 = no vulnerability
        crit  = getattr(agent, "criticality",  0)              # 0 = non-critical
        depth = self._dependency_depth(agent)  or float("inf") # deeper = worse
        dist  = self.closest_residential_distance(agent) or float("inf")
        print("Criticality:::",crit)

        #  NOTE on signs:
        #  • We return  *negative* SVS / Criticality when we want
        #    “high score ⇒ higher priority”, because Python sorts ascending.
        #  • Depth and distance we leave positive, because shallower / nearer
        #    really is a smaller number.

        # ------------------------------------------------------------------
        # 2) Assemble the key according to the chosen policy
        # ------------------------------------------------------------------
        if self.policy == "S1":                       # === SVS first =========
            # priority = (high SVS) ► (shallow depth) ► (short distance) ► (criticality)
            return (-svs, -crit, depth, dist)

        elif self.policy == "S2":                     # === Criticality first ==
            # priority = (high criticality) ► (high SVS) ► (shallow / near)
            return (-crit, -svs, depth, dist)

        elif self.policy == "S3":                     # === Weighted blend =====
            alpha = getattr(self, "ALPHA_SCORE", 0.6)    # fallback defaults
            beta  = getattr(self, "BETA_SCORE",  0.4)
            blended = alpha * svs + beta * crit          # higher = better
            return (-blended, depth, dist, -crit, -svs)

        # ------------------------------------------------------------------
        # 3) Anything else is a mis-configuration
        # ------------------------------------------------------------------
        raise ValueError(
            f"Unknown repair policy '{self.policy}'. "
            "Valid options are 'S1', 'S2', or 'S3'."
        )




    def register_failure(self, agent):
        self.failed_agents.add(agent)

    def update_repairs(self):
        """Only removes finished jobs from the bookkeeping tables."""
        finished = [
            crew.current_target
            for crew in self.model.repair_crews
            if crew.state == "idle" and crew.current_target is not None
        ]
        for task in finished:
            self.failed_agents.discard(task)
            self.under_repair.pop(task.custom_id, None)


    # ─── RepairManager (replace helper) ─────────────────────────────────────
    def _closest_depot(self, target_id: str) -> tuple[str | None, float]:
        best_d, best_dep = float("inf"), None
        for depot in self.model.depots:                          # residential buildings
            roads = self.model.build_repair_subgraph(target_id)  # <─ NEW
            try:
                d = nx.shortest_path_length(roads, depot, target_id, weight="length")
                if d < best_d:
                    best_d, best_dep = d, depot
            except nx.NetworkXNoPath:
                continue
        return best_dep, best_d


    def assign_repairs(self):
        dbg(f"idle crews={len([c for c in self.model.repair_crews if c.state=='idle'])}, "
        f"open tasks={len([a for a in self.failed_agents if a.custom_id not in self.under_repair])}")

        idle_crews = [c for c in self.model.repair_crews if c.state == "idle"]
        candidates = [a for a in self.failed_agents if a.custom_id not in self.under_repair]

        dbg(f"idle_crews   → {[c.custom_id for c in idle_crews]}")
        dbg(f"candidates   → {[t.custom_id for t in candidates]}")


        if not idle_crews or not candidates:
            dbg("early return — nothing to assign")
            return

        sorted_agents = sorted(candidates,key=self._priority_key,)#reverse=True



        for crew in idle_crews:
            if not sorted_agents:
                break
            target = sorted_agents.pop(0)
            # road_sub = self.model.crew_subgraph()
            # distance  = nx.shortest_path_length(road_sub, source=depot_id,target=target.custom_id,weight="length")
            depot_id, distance = self._closest_depot(target.custom_id)
            #road_sub = self.model.crew_subgraph()

            dbg(f"{crew.custom_id} → {target.custom_id}  (dist={distance:.0f} m)")

            #  add this ↓ so we know who goes where
            print(f"[DEBUG]   {crew.custom_id} → {target.custom_id} "f"(depot={depot_id}, dist={distance:.0f} m)")


            # draw     = np.random.exponential(scale = 1 / REPAIR_LAMBDA)  # real-valued
            # repair_time = max(1, math.ceil(draw))                           # ≥ 1 tick
            # crew.assign_repair(target, repair_time)

            #distance_edges = self._closest_depot(target.custom_id)[1]   # returns hop count
            path_edges = nx.shortest_path_length(self.model.graph, depot_id, target.custom_id)  # hop count

            EDGES_PER_TICK = 1
            travel_ticks   = max(1, ceil(path_edges / EDGES_PER_TICK))
            draw          = np.random.exponential(scale = 1 / REPAIR_LAMBDA)
            repair_ticks  = max(1, ceil(draw))
            crew.assign_repair(target, travel_ticks, repair_ticks)




            self.under_repair[target.custom_id] = crew
            self.repair_log.append({
                "time_assigned": self.model.schedule.time,
                "agent_id": target.custom_id,
                "crew_id": crew.custom_id,
                "travel_ticks": travel_ticks,
                "repair_ticks": repair_ticks,
                "priority_score": getattr(target, "svs", None)
                                   or getattr(target, "criticality", None),
                "distance_hops": path_edges
            })

    def closest_residential_distance(self, agent):
        agent_loc = agent.location
        min_dist = float("inf")
        for a in self.model.schedule.agents:
            if "ResidentialBuilding" in getattr(a, "resource", ""):
                dist = np.linalg.norm(np.array(agent_loc) - np.array(a.location))
                if dist < min_dist:
                    min_dist = dist
        return min_dist

class GeneratePower(PowerDebugMixin,FunctionalityAgent):
    def __init__(self, model, properties):
        super().__init__(model, properties)
        self.custom_id = properties["node_id"]
        self.power_capacity = 250 #properties.get("Power_Capacity", 200)#250
        self.power_output = 0
        # Set initial operational status based on properties
        self.operational = self.physical_status == 'intact'
        loc_str = properties.get("location", "0,0")
        self.location = tuple(map(float, loc_str.split(",")))
        self.repair_crew_assigned = False
        self.powered = False
        self.outage_duration = 0



    def is_under_stress(self):
        # Implement logic if the generator can be under stress
        return False  # Placeholder

    def generate(self):
        # ── A. machine is broken ────────────────────────────────────
        if not self.operational:
            self.power_output    = 0
            self.outage_duration += 1
            return               # nothing else to do this tick

        # ── B. machine is healthy ──────────────────────────────────
        #     (replace the next line with your real dispatch logic)
        self.power_output = self.power_capacity        # or ← maybe 0

        if self.power_output == 0:
            # physically intact BUT supplying nothing  → count as outage
            self.outage_duration += 1
        else:
            # delivering power normally  → reset clock
            self.outage_duration = 0

        self.powered = (self.power_output > 0)
        self._auto_log()

    def fail(self):
        """
        Called when this generator physically fails.
        Walks downstream, forcing each TransportPower/PassPower switch OFF,
        and collects them into model.temporarily_closed_switches.
        """
        self.operational = False

        stack = [self.custom_id]
        while stack:
            upstream_id = stack.pop()
            for _, child_id in self.model.graph.out_edges(upstream_id):
                child = self.model.all_agents[child_id]

                # Only look at TransportPower or PassPower objects:
                if isinstance(child, TransportPower):
                    if child.switch:
                        # Record it in the *single* global set on the model:
                        self.model.temporarily_closed_switches.add(child)
                        child.switch = False
                        # If child has a propagate_switch_off hook, call it:
                        if hasattr(child, "propagate_switch_off"):
                            child.propagate_switch_off(child.custom_id)

                # Irrespective of type, keep descending so that every downstream
                # TransportPower gets visited.  (If child is a different agent,
                # we still push child_id so we can keep recursing.)
                stack.append(child_id)

class DistributePower(PowerDebugMixin,FunctionalityAgent):
    def __init__(self, model, properties):
        super().__init__(model, properties)
        self.custom_id = properties["node_id"]
        self.power_output = 0  # Will be set based on upstream agent
        self.power_demand = 0
        self.switches = {}
        self.power_capacity = properties.get("Power_Capacity",0)
        loc_str = properties.get("location", "0,0")
        self.location = tuple(map(float, loc_str.split(",")))
        self.repair_crew_assigned = False
        self.powered = False
        self.switch = True
        self.outage_duration = 0


    #Get priorities
    def get_priority(self, downstream_ids, rule=None):
        """
        Returns downstream_ids ordered from highest- to lowest-priority
        according to the chosen rule.
        """
        if rule is None:
            rule = PRIORITY_RULE.lower()

        def score(ag):
            if rule == "svs":
                return getattr(ag, "svs", 0.0)
            elif rule == "criticality":
                return getattr(ag, "criticality", 0.0)
            else:                                 # "weighted"
                svs  = getattr(ag, "svs", 0.0)
                crit = getattr(ag, "criticality", 0.0)
                return ALPHA * svs + BETA * crit

        # build once, sort once
        downstream_objs = [self.model.all_agents[i] for i in downstream_ids]
        return [a.custom_id for a in sorted(downstream_objs, key=score, reverse=True)]


    def get_first_consumer_metrics(self, start_node, metrics):
        """
            This function retrieves the metrics from the first downstream consumer node
            for a given starting node in the graph.
        """
        queue = deque([start_node])
        while queue:
            current_node = queue.popleft()
            if self.model.graph.nodes[current_node]['type'] == 'Consumer':
                return {start_node: self.model.graph.nodes[current_node][metrics]}
            for _, neighbor in self.model.graph.out_edges(current_node):
                queue.append(neighbor)
        return {start_node: None}

    def collect_power_demand(self):
        total_demand = 0
        for _, dest in list(self.model.graph.out_edges(self.custom_id)):
            dest_agent = self.model.all_agents[dest]
            if dest_agent.operational:
                demand = dest_agent.collect_power_demand()
                total_demand += demand
        self.power_demand = total_demand
        #print(f"Transformer {self.custom_id} total power demand: {self.power_demand}")
        return self.power_demand



    def distribute(self):
        if not self.operational:
            print(f"{self.custom_id} is currently not operational.")
            self.power_output = 0
            self.power_outflow  = 0
            self.outage_duration += 1
            return


        # Get power from operational upstream agents
        upstream_agents = [self.model.all_agents[edge[0]] for edge in self.model.graph.in_edges(self.custom_id)]
        operational_upstream_agents = [agent for agent in upstream_agents if agent.operational]
        if not operational_upstream_agents:
            #print(f"{self.custom_id} has no operational upstream agents.")
            self.power_capacity = 0
            self.power_outflow  = 0
            self.powered        = False
            self.outage_duration += 1
            return

        else:
            self.power_capacity = sum(agent.power_outflow for agent in operational_upstream_agents)
        self.power_demand = self.collect_power_demand()

        # Get operational destination agents
        destination_agents = list(self.model.graph.out_edges(self.custom_id))
        powerlines = [dest[1] for dest in destination_agents]
        operational_powerlines = [pl for pl in powerlines if self.model.all_agents[pl].operational]

        # Distribute power
        if self.power_capacity >= self.power_demand:
            # There is enough power to satisfy all demands
            for dest in operational_powerlines:
                dest_agent = self.model.all_agents[dest]
                if isinstance(dest_agent, TransportPower):
                    dest_agent.power_capacity = dest_agent.power_demand  # Give each agent their full demand which will become capacity
        else:
            self.load_shedding(operational_powerlines)

        #self.power_outflow = self.power_capacity
        self.power_outflow = sum(self.model.all_agents[d].power_capacity for d in operational_powerlines)
        self.powered = (self.power_capacity > 0)
        # if self.power_outflow == 0:
        #     self.outage_duration += 1
        # else:
        #     self.outage_duration  = 0

        self._auto_log()


        # ── DistributePower ----------------------------------------------------------
    def load_shedding(self, downstream_agents, rule=PRIORITY_RULE):
        """
        Allocate self.power_capacity among *direct* downstream_agents.
        No recursion: each child will run its own load_shedding()
        later when the scheduler reaches it.
        """
        if not self.switch:                       # line open → nothing to shed
            for aid in downstream_agents:
                self.model.all_agents[aid].power_capacity = 0
            return

        # 1) pick priorities with your existing helper
        priorities         = self.get_priority(downstream_agents, rule)
        available_capacity = self.power_capacity
        print("Priorities:", priorities, "\n")    # -- keeps your debug line

        # 2) one pass over direct children
        for each in priorities:
            child = self.model.all_agents[each]

            if not child.operational:
                continue                                      # skip failed links

            if available_capacity <= 0:
                self.switches[each] = False
                child.power_capacity = 0
                continue

            give = min(child.power_demand, available_capacity)
            child.power_capacity   = give
            self.switches[each]    = give > 0
            available_capacity    -= give

        # 3) stop here  ←——  NO recursive call


    # in DistributePower (and TransportPower) -----------------
    # in DistributePower (and TransportPower) -----------------
    def propagate_switch_off(self, agent_id, visited=None):
        if visited is None:
            visited = set()
        if agent_id in visited:
            return
        visited.add(agent_id)

        agent = self.model.all_agents.get(agent_id)
        if not agent or not agent.operational:
            return

        #   NEW: check if at least one upstream supplier is still powered
        upstream = [
            self.model.all_agents[u]
            for u, _ in self.model.graph.in_edges(agent_id)
            if u in self.model.all_agents
        ]
        if any(hasattr(a, "powered") and a.powered for a in upstream):
            return            # abort: another path is still alive

        agent.switch = False
        agent.powered = False
        agent.power_capacity = 0
        #print(f"[SAFE POWER OFF] {agent_id} marked as unpowered")

        for _, dest in self.model.graph.out_edges(agent_id):
            self.propagate_switch_off(dest, visited)

class TransportPower(PowerDebugMixin,FunctionalityAgent):
    def __init__(self, model, properties):
        super().__init__(model, properties)
        self.custom_id = properties["node_id"]
        self.power_capacity = properties.get("Power_Capacity", 0)
        self.power_outflow = 0
        self.power_demand = 0
        loc_str = properties.get("location", "0,0")
        self.location = tuple(map(float, loc_str.split(",")))
        self.outage_duration = 0
        self.powered = False
        self.line_open = properties.get("line_open", False)  # planner flag
        self.switch    = not self.line_open             # run-time state




    #Get priorities
    def get_priority(self, downstream_ids, rule=None):
        """
        Returns downstream_ids ordered from highest- to lowest-priority
        according to the chosen rule.
        """
        if rule is None:
            rule = PRIORITY_RULE.lower()

        def score(ag):
            if rule == "svs":
                print("SVSSVS")
                return getattr(ag, "svs", 0.0)
            elif rule == "criticality":
                return getattr(ag, "criticality", 0.0)
            else:                                 # "weighted"
                svs  = getattr(ag, "svs", 0.0)
                crit = getattr(ag, "criticality", 0.0)
                return ALPHA * svs + BETA * crit

        # build once, sort once
        downstream_objs = [self.model.all_agents[i] for i in downstream_ids]
        print("DEBUG scores:",[(a.custom_id, getattr(a, "svs", None)) for a in downstream_objs])

        return [a.custom_id for a in sorted(downstream_objs, key=score, reverse=True)]


    def get_first_consumer_metrics(self, start_node, metrics):
        """
            This function retrieves the metrics from the first downstream consumer node
            for a given starting node in the graph.
        """
        queue = deque([start_node])
        while queue:
            current_node = queue.popleft()
            if self.model.graph.nodes[current_node]['type'] == 'Consumer':
                return {start_node: self.model.graph.nodes[current_node][metrics]}
            for _, neighbor in self.model.graph.out_edges(current_node):
                queue.append(neighbor)
        return {start_node: None}


    def is_under_stress(self):
        # Check if power flow exceeds capacity
        if self.operational and self.power_outflow > self.power_capacity:
            return True
        return False


    def transport(self):
        # ── per-tick guard ──────────────────────────────────────────────
        tick = self.model.schedule.time
        if getattr(self, "_last_tick", -1) == tick:
            return
        self._last_tick = tick
        # FIRST: obey the manual switch or a prior trip
        if not self.switch or not self.operational:
            #print(f"{self.custom_id} is switched OPEN or not operational.")
            self.power_outflow  = 0
            self.powered        = False
            #self.outage_duration += 1
            return


        # Get upstream agents
        upstream_edges = self.model.graph.in_edges(self.custom_id)
        upstream_agents = [self.model.all_agents[edge[0]] for edge in upstream_edges]

        # Filter operational upstream agents
        operational_upstream_agents = [agent for agent in upstream_agents if agent.operational]

        if not operational_upstream_agents:
            # No operational upstream agents
            self.power_outflow = 0
            #print(f"{self.custom_id} has no operational upstream agents
            self.powered       = False
            self.outage_duration += 1
            return


        valid_generators = [agent for agent in operational_upstream_agents if isinstance(agent, GeneratePower)]
        if valid_generators:
            supply = sum(agent.power_output for agent in valid_generators if agent.operational)
        else:
            #self.power_outflow = sum(agent.power_capacity for agent in upstream_agents if agent.operational)
            supply = sum(getattr(a, "power_outflow", 0)
                                      for a in operational_upstream_agents)

        self.power_demand = self.collect_power_demand()
        cap = self.power_capacity
        if cap in (None, math.inf):                             # 0 or None ⇒ unlimited
            self.power_outflow = min(supply, self.power_demand)
        else:
            self.power_outflow = min(supply, cap, self.power_demand)

        # if self.power_outflow == 0:
        #     self.switch = False


        #self.power_outflow = min(self.power_outflow, self.power_capacity)
        # Set power_outflow, ensuring it does not exceed the powerline's capacity
        #self.power_outflow = min(total_upstream_power, self.power_capacity)
        #print(f"{self.custom_id} power outflow: {self.power_outflow}")

        self.powered = (self.power_outflow > 0)
        # ── outage clock ──────────────────────────────────────────────
        # if self.power_outflow > 0:
        #     self.outage_duration = 0                   # service OK
        # else:
        #     self.outage_duration += 1                  # no power delivered

        self._auto_log()




    def collect_power_demand(self):
        total_demand = 0
        for _, dest in list(self.model.graph.out_edges(self.custom_id)):
            dest_agent = self.model.all_agents[dest]
            if dest_agent.operational:
                demand = dest_agent.collect_power_demand()
                total_demand += demand
        self.power_demand = total_demand
        #print(f"Powerline {self.custom_id} total power demand: {self.power_demand}")
        return self.power_demand

    # ── TransportPower -----------------------------------------------------------
    def load_shedding(self, downstream_agents, rule=PRIORITY_RULE):
        """
        Same idea as above: allocate once to each direct child,
        let them shed in their own tick.
        """
        if not self.switch:
            for aid in downstream_agents:
                self.model.all_agents[aid].power_capacity = 0
            return

        available_capacity = self.power_capacity
        if available_capacity <= 0 or not self.operational:
            self.switch = False
            self.power_capacity = 0
            return

        # filter + sort
        operational = [a for a in downstream_agents
                       if self.model.all_agents[a].operational]
        if not operational:
            return

        priorities = self.get_priority(operational, rule)
        print("PrioritiesT:", priorities, "\n")
        print([(i, getattr(self.model.all_agents[i], "svs", 0)) for i in priorities])


        for aid in priorities:
            dest = self.model.all_agents[aid]

            if available_capacity <= 0:
                dest.switch        = False
                dest.power_capacity = 0
                continue

            give = min(dest.power_demand, available_capacity)
            dest.power_capacity = give
            dest.switch         = give > 0
            available_capacity -= give

            # ⬆ no recursive dest.load_shedding() call


        # def propagate_switch_off(self, agent_id):
        #     # Recursively turn off agent and all downstream agents
        #     self.model.all_agents[agent_id].switch = False
        #     self.model.all_agents[agent_id].power_capacity = 0
        #     for _, dest in self.model.graph.out_edges(agent_id):
        #         self.propagate_switch_off(dest)

    # in DistributePower (and TransportPower) -----------------
    def propagate_switch_off(self, agent_id, visited=None):
        if visited is None:
            visited = set()
        if agent_id in visited:
            return
        visited.add(agent_id)

        agent = self.model.all_agents.get(agent_id)
        if not agent or not agent.operational:
            return

        #   NEW: check if at least one upstream supplier is still powered
        upstream = [
            self.model.all_agents[u]
            for u, _ in self.model.graph.in_edges(agent_id)
            if u in self.model.all_agents
        ]
        if any(hasattr(a, "powered") and a.powered for a in upstream):
            return            # abort: another path is still alive

        agent.switch = False
        agent.powered = False
        agent.power_capacity = 0
        #print(f"[SAFE POWER OFF] {agent_id} marked as unpowered")

        for _, dest in self.model.graph.out_edges(agent_id):
            self.propagate_switch_off(dest, visited)

# ─────────────────────────────────────────────────────────────
#  PASS-THROUGH NODES
#      • PassPower: passes power
#      • PassWater : passes water
# ─────────────────────────────────────────────────────────────
class PassPower(TransportPower):
    """
    A purely passive switch – whatever power arrives upstream is
    forwarded unchanged downstream.  No internal capacity limit.
    """
    def __init__(self, model, properties):
        super().__init__(model, properties)
        self.custom_id = properties["node_id"]
        self.power_capacity = math.inf      # no internal limit
        self.switch         = True
        loc = properties.get("location", "0,0")
        self.location = tuple(map(float, loc.split(",")))


    def passpower(self):               # called each scheduler tick
        if not self.operational:
            self.power_outflow = 0
            self.powered       = False
            return

        # ── 1) How much power arrived from upstream? ────────────────
        upstream = [
            self.model.all_agents[u]
            for u, _ in self.model.graph.in_edges(self.custom_id)
        ]
        self.power_outflow = sum(
            getattr(a, "power_outflow", 0)
            for a in upstream if a.operational
        )
        self.powered        = (self.power_outflow > 0)

        # **Set this switch’s “capacity” to be exactly what came in.**
        self.power_capacity = self.power_outflow

        # ── 2) What do the children need? ───────────────────────────
        downstream_ids = [
            d for _, d in self.model.graph.out_edges(self.custom_id)
            if self.model.all_agents[d].operational
        ]
        total_demand = sum(
            self.model.all_agents[d].collect_power_demand()
            for d in downstream_ids
        )

        # ── 3) Allocate ───────────────────────────────────────────────
        if total_demand <= self.power_capacity:
            # Enough to satisfy all demands—give each child exactly its demand:
            for d in downstream_ids:
                child = self.model.all_agents[d]
                child.power_capacity = child.power_demand
                child.switch = (child.power_demand > 0)
        else:
            # Shortage—let the normal load‐shedding logic (TransportPower) apply:
            super().load_shedding(downstream_ids, PRIORITY_RULE)

        self._auto_log()

    # Remove or comment out your old override.  No need for a second definition here.
    # def load_shedding(self, downstream_agents, rule=PRIORITY_RULE):
    #     ...

    # def load_shedding(self, downstream_agents, rule=PRIORITY_RULE):
    #     """
    #     Override so that a pass-through switch never gets forced OFF by load-shedding.
    #     We simply allocate “infinite” capacity to everything downstream, since
    #     a switch intersection does not itself constrain capacity.
    #     """
    #     # If this switch is physically OPEN, no need to shed anything.
    #     if not self.switch:
    #         for aid in downstream_agents:
    #             self.model.all_agents[aid].power_capacity = 0
    #         return

    #     # A pass-through does not impose its own capacity limit; it passes
    #     # whatever it receives. So just give every child its demand.
    #     for d in downstream_agents:
    #         child = self.model.all_agents[d]
    #         # “child.power_demand” was already computed by TransportPower or DistributePower upstream
    #         child.power_capacity = child.power_demand
    #         child.switch = (child.power_demand > 0)

    #     # NOTE: we do NOT change self.switch or self.power_capacity here,
    #     # because a PassPower is not a limiting element.

"""Note

In the Watertreatment class, I started with the treatment plant begins with full storage of treated water.
Then distributes water to consumers, reducing its storage level.
Then produces treated water to replenish storage, respecting production and storage capacities.
Power availability is considered before water distribution occurs.

TODO - I still need to ensure that the distribution to the waterpipes are done realistically??
"""

class TreatWater(PowerDebugMixin,FunctionalityAgent):
    def __init__(self, model, properties):
        super().__init__(model, properties)
        self.custom_id = properties["node_id"]
        self.production_capacity = 2500 #properties.get("Production_Capacity", 4000)  # Adjust
        self.storage_capacity =1000 # properties.get("Storage_Capacity", 1000)
        self.water_level = 500 # Start with partial storage of treated water
        loc_str = properties.get("location", "0,0")
        self.location = tuple(map(float, loc_str.split(",")))
        self.repair_crew_assigned = False
        self.outage_duration = 0


    def provide_water(self, amount):
        if not self.operational:
            return 0
        actual_amount = min(amount, self.water_level)
        self.water_level -= actual_amount
        return actual_amount

    def is_under_stress(self):
        # Implement logic if the plant can be under stress
        return False  # Placeholder

    def treat(self):
        """
        One-tick routine:
          • pulls power,
          • pushes treated water downstream,
          • refills its own storage,
          • updates self.outage_duration (+1 if no water delivered).
        """
        delivered_any = False               # ← NEW flag

        # ── physical fault ──────────────────────────────────────────
        if not self.operational:
            self.available_power = 0
            print(f"{self.custom_id} is not operational.")
            # Clear any leftover in downstream TransportWater buffers:
            for _, pipe_id in self.model.graph.out_edges(self.custom_id):
                p = self.model.all_agents[pipe_id]
                if isinstance(p, TransportWater):
                    p.incoming_water = 0.0
            self.outage_duration += 1
            return

        if self.water_level == 0:
            print(f"{self.custom_id} has no water to distribute.")
            for _, pipe_id in self.model.graph.out_edges(self.custom_id):
                p = self.model.all_agents[pipe_id]
                if isinstance(p, TransportWater):
                    p.incoming_water = 0.0
            self.outage_duration += 1
            return



        # ── pull power from upstream ConsumePower agents ────────────
        upstream_edges = self.model.graph.in_edges(self.custom_id)
        upstream_pwr   = [self.model.all_agents[e[0]]
                          for e in upstream_edges
                          if isinstance(self.model.all_agents[e[0]], ConsumePower)]
        self.available_power = sum(ag.available_power
                                   for ag in upstream_pwr if ag.operational)

        if self.available_power == 0:
            print(f"{self.custom_id} has no power and cannot operate.")
            self.outage_duration += 1        # ← outage tick
            return

        # ── find operational pipelines with demand > 0 ──────────────
        downstream_edges  = self.model.graph.out_edges(self.custom_id)
        downstream_pipes  = [self.model.all_agents[e[1]]
                             for e in downstream_edges
                             if isinstance(self.model.all_agents[e[1]], TransportWater)]

        operational_pipes = [p for p in downstream_pipes
                             if (p.operational and getattr(p, "valve_open", True)
                                 and p.water_demand > 0)]

        if not operational_pipes or self.available_power == 0:
            print(f"{self.custom_id} has no operational downstream pipelines.")
            water_to_distribute = 0
        else:
            demand               = sum(p.water_demand for p in operational_pipes)
            water_to_distribute  = min(self.water_level, demand)

            for p in operational_pipes:
                need   = p.water_demand
                share  = 0 if demand == 0 else water_to_distribute * need / demand
                if share > 0:
                    delivered_any = True     # ← flip flag
                p.receive_water(share)
                print(f"{self.custom_id} allocated {share} units to '{p.custom_id}'.")
                self.water_level -= share

        print(f"{self.custom_id} distributed {water_to_distribute} units of water. "
              f"Remaining water level: {self.water_level}")

        # ── refill storage (production) ─────────────────────────────
        space              = self.storage_capacity - self.water_level
        produced           = min(self.production_capacity, space)
        self.water_level  += produced
        print(f"{self.custom_id} produced {produced} units of treated water. "
              f"New water level: {self.water_level}")

        # ── outage-duration update  (ONE place only) ────────────────
        if delivered_any:
            self.outage_duration = 0
        else:
            self.outage_duration += 1

        # ── housekeeping ────────────────────────────────────────────
        self.available_power = 0
        self._auto_log()

class TransportWater(PowerDebugMixin,FunctionalityAgent):
    def __init__(self, model, properties):
        super().__init__(model, properties)
        self.custom_id = properties["node_id"]
        # design-time capacity
        self.capacity = properties.get("Pipeline_Capacity", 200)

        # design-time valve flag  ("closed" => start shut)
        self.pipeline_closed = properties.get("pipeline_status", "open") == "closed"

        # run-time valve state (True = water can flow)
        self.valve_open = not self.pipeline_closed          # ← NEW


        self.incoming_water = 0           # buffer for this timestep

        loc_str = properties.get("location", "0,0")
        self.location = tuple(map(float, loc_str.split(",")))
        self.repair_crew_assigned = False
        self.water_demand = self.capacity
        self._last_seen_tick = -1
        if not self.valve_open:
            self.water_demand = 0
        self.outage_duration = 0
        self._last_transport_tick = -1



    # --------------------------------------------------------------
    # helper to toggle the valve at run-time (operator / repair crew)
    # --------------------------------------------------------------
    def toggle_valve(self, open_it: bool = True):
        self.valve_open = open_it
        # if we just closed the valve, zero out demand
        if not open_it:
            self.water_demand = 0


    # --------------------------------------------------------------
    def receive_water(self, amount):
        # valve shut or pipe failed ⇒ no water enters
        if not self.operational or not self.valve_open:
            self.incoming_water = 0
            return 0
        self.incoming_water = min(amount, self.capacity)
        return self.incoming_water



    # ──────────────────────────────────────────────────────────────────────────
    #  TransportWater.transport_w   (full method, outages included)
    # ──────────────────────────────────────────────────────────────────────────
    def transport_w(self):
        """
        One-tick water‐movement routine.
        • Delivers self.incoming_water to downstream agents
          according to ALLOCATION_METHOD.
        • Updates self.outage_duration:
            +1  → no water delivered this tick
            0   → reset whenever at least one downstream agent received water
        """
        # ── guard 0: has this pipe already run in the current tick? ─────
        tick = self.model.schedule.time
        if self._last_transport_tick == tick:        # ← already did the work
            return
        self._last_transport_tick = tick
        # ── initialise helper flag ─────────────────────────────────────
        delivered_any = False            # flips to True once something is delivered

        # ── guard A: pipe failed or valve closed ───────────────────────
        if not self.operational or not self.valve_open:
            state = "CLOSED" if self.valve_open is False else "not operational"
            print(f"Pipeline '{self.custom_id}' is {state}.")
            self.incoming_water  = 0
            self.outage_duration += 1
            return

        # ── guard B: nothing to send ───────────────────────────────────
        if self.incoming_water == 0:
            print(f"Pipeline '{self.custom_id}' has no water to distribute.")
            self.outage_duration += 1
            return

        # ── build list of healthy downstream agents ────────────────────
        downstream_edges   = self.model.graph.out_edges(self.custom_id)
        downstream_agents  = [
            self.model.all_agents[e[1]]
            for e in downstream_edges
            if self.model.all_agents[e[1]].operational
        ]
        if not downstream_agents:
            print(f"Pipeline '{self.custom_id}' has no operational downstream agents.")
            self.incoming_water = 0
            self.outage_duration += 1
            return

        # ── demand picture ─────────────────────────────────────────────
        total_demand  = sum(getattr(a, "water_demand", 0) for a in downstream_agents)
        buffer        = self.incoming_water           # local copy

        # ── case 1: enough to satisfy everyone ─────────────────────────
        if buffer >= total_demand:
            for a in downstream_agents:
                need       = getattr(a, "water_demand", 0)
                delivered  = a.receive_water(need)
                buffer    -= delivered
                delivered_any = delivered_any or delivered > 0
                print(f"Pipeline '{self.custom_id}' delivered {delivered} (full) to '{a.custom_id}'.")
            # excess (if any) stays in pipe
            self.incoming_water  = buffer

        # ── case 2: shortage – choose allocation strategy ──────────────
        else:
            if ALLOCATION_METHOD == "proportional":
                for a in downstream_agents:
                    need       = getattr(a, "water_demand", 0)
                    share      = buffer * need / total_demand if total_demand else 0
                    delivered  = a.receive_water(share)
                    delivered_any = delivered_any or delivered > 0
                    print(f"Pipeline '{self.custom_id}' delivered {delivered} (proportional) to '{a.custom_id}'.")

            elif ALLOCATION_METHOD == "greedy":
                for a in downstream_agents:
                    need       = getattr(a, "water_demand", 0)
                    take       = min(need, buffer)
                    delivered  = a.receive_water(take)
                    buffer    -= delivered
                    delivered_any = delivered_any or delivered > 0
                    print(f"Pipeline '{self.custom_id}' delivered {delivered} (greedy) to '{a.custom_id}'.")
                    if buffer <= 0:
                        break

            elif ALLOCATION_METHOD == "priority":
                ranked = sorted(
                    downstream_agents,
                    key=lambda a: priority_score(
                        a,
                        rule  = PRIORITY_RULE_WATER,
                        alpha = ALPHA_WATER,
                        beta  = BETA_WATER
                    ),
                    reverse=True
                )
                for a in ranked:
                    need       = getattr(a, "water_demand", 0)
                    take       = min(need, buffer)
                    delivered  = a.receive_water(take)
                    buffer    -= delivered
                    delivered_any = delivered_any or delivered > 0
                    print(f"Pipeline '{self.custom_id}' delivered {delivered} (priority) to '{a.custom_id}'.")
                    if buffer <= 0:
                        break
            else:
                raise ValueError(
                    "ALLOCATION_METHOD must be 'proportional', 'greedy', or 'priority'"
                )

            self.incoming_water = buffer      # could be zero or remainder

        # ── outage-duration update (exactly ONE place) ─────────────────
        if delivered_any:
            self.outage_duration = 0
        else:
            self.outage_duration += 1

        self.incoming_water = max(0, self.incoming_water)

        # ── bookkeeping / debug printout ───────────────────────────────
        self._auto_log()






    def aggregate_demand(self) -> float:
        """
        Bottom-up demand propagation.
        Called once per tick *after* every leaf executed set_own_demand().
        Returns the total downstream demand that is *reachable through
        an open / healthy path*.

        – closed valves or failed pipes report 0 demand upstream
        – result is memoised per-tick via _last_seen_tick
        """
        tick = self.model.schedule.time
        if self._last_seen_tick == tick:           # already done this tick
            return self.water_demand
        self._last_seen_tick = tick

        # ── if THIS pipe can’t pass water → demand is zero
        if (not self.operational) or (not self.valve_open):
            self.water_demand = 0
            return 0

        # ── collect every *reachable* child -----------------------------
        reachable = []
        for _, v in self.model.graph.out_edges(self.custom_id):
            child = self.model.all_agents[v]

            # skip failed devices
            if not child.operational:
                continue
            # skip closed valves further downstream
            if isinstance(child, TransportWater) and (not child.valve_open):
                continue

            reachable.append(child)

        # ── recurse -----------------------------------------------------
        if reachable:                               # interior pipe / pump
            self.water_demand = sum(
                (getattr(c, "aggregate_demand", lambda: getattr(c, "water_demand", 0))())
                for c in reachable
            )
        else:                                       # dangling pipe
            # keep whatever demand we already carry (often 0)
            self.water_demand = getattr(self, "water_demand", 0)

        return self.water_demand



class PassWater(TransportWater):
    """
    Unlimited-capacity pipe / valve: it simply passes everything downstream.
    """

    def __init__(self, model, properties):
        super().__init__(model, dict(properties))

        self.custom_id = properties["node_id"]
        # location for debugging / repair crews
        loc = properties.get("location", "0,0")
        self.location      = tuple(map(float, loc.split(",")))

        # capacity is just a very large number
        self.capacity      =  10000000


        # valves start open by default
        self.valve_open    = True

        # downstream pipes need a **positive** demand so that upstream
        # TransportWater objects will actually send water
        self.water_demand  = 0 #self.capacity          # Undo
        #print("Pipeline_Capacity",self.water_demand)

    # ------------------------------------------------------------------ fixed
    def receive_water(self, amount):
        """
        Buffer the incoming flow so the inherited transport_w() can forward it.
        """
        if not self.operational or not self.valve_open:
            return 0

        accepted = min(amount, self.capacity)
        #print("ACCEPTED", accepted)
        self.incoming_water += accepted          # <-- critical line
        return accepted
    # ------------------------------------------------------------------------

    # keep the old hook; just log, do NOT call transport_w() a 2nd time
    # def passwater(self):
    #     self._auto_log()

class PumpWater( PowerDebugMixin,FunctionalityAgent,):
    def __init__(self, model, properties):
        super().__init__(model, properties)
        self.custom_id = properties["node_id"]
        self.capacity = 60 #properties.get("Capacity", 60)#800
        self.water_input = 0
        self.available_power = 0
        loc_str = properties.get("location", "0,0")
        self.location = tuple(map(float, loc_str.split(",")))
        self.repair_crew_assigned = False
        self.water_demand = 150 #can change #should be tween 0 and 60
        self.outage_duration  = 0


    def receive_power(self, amount):
        if not self.operational:
            self.available_power = 0
            return
        self.available_power += amount

    def receive_water(self, amount):
        if not self.operational:
            self.water_input = 0
            return 0
        # self.water_input = min(self.water_input + amount, self.capacity)#remove self.water_input +
        # return self.water_input
        room      = self.capacity - self.water_input
        accepted  = max(0, min(amount, room))     # how much can fit right now
        self.water_input += accepted       # raise the internal level by that amount
        return accepted

    def pump(self):
        tick = self.model.schedule.time
        if getattr(self, "_last_tick", -1) == tick:
            return
        self._last_tick = tick
        # if not self.operational:
        #     print(f"Pump '{self.custom_id}' is not operational.")
        #     self.water_input = 0
        #     self.available_power = 0
        #     # Clear ANY water buffered in downstream pipelines:
        #     for e in self.model.graph.out_edges(self.custom_id):
        #         pipe = self.model.all_agents[e[1]]
        #         if isinstance(pipe, TransportWater):
        #             pipe.incoming_water = 0.0

        #     self.outage_duration += 1
        #     return
        if not self.operational:
            print(f"Pump '{self.custom_id}' is not operational.")
            self.water_input       = 0
            self.available_power   = 0
            # ── Clear any leftover water in downstream TransportWater buffers:
            for _, pipe_id in self.model.graph.out_edges(self.custom_id):
                pipe = self.model.all_agents[pipe_id]
                if isinstance(pipe, TransportWater):
                    pipe.incoming_water = 0.0
            self.outage_duration += 1
            return



        upstream_power = [
            self.model.all_agents[edge[0]] for edge in self.model.graph.in_edges(self.custom_id)
            if isinstance(self.model.all_agents[edge[0]], ConsumePower)
        ]
        self.available_power = sum(agent.available_power for agent in upstream_power if agent.operational)

        if self.available_power == 0 or self.water_input == 0:
            if self.available_power == 0:
                print(f"Pump '{self.custom_id}' has no power.")
            if self.water_input == 0:
                print(f"Pump '{self.custom_id}' has no water.")

            downstream_edges = self.model.graph.out_edges(self.custom_id)
            for e in downstream_edges:
                pipe = self.model.all_agents[e[1]]
                if isinstance(pipe, TransportWater):
                    pipe.incoming_water = 0.0


            self.available_power  = 0
            self.water_input      = 0
            self.outage_duration += 1          # ← outage tick
            return
        else:
            self.outage_duration  = 0          # service OK


        # Push water to downstream pipelines
        self.distribute_water_to_pipelines(self.water_input)
        print(f"Pump '{self.custom_id}' pumped {self.water_input} units of water.")

        self.available_power = 0
        self.water_input = 0
        self._auto_log()

    def distribute_water_to_pipelines(self, amount):
        downstream_edges = self.model.graph.out_edges(self.custom_id)
        downstream_pipelines = [
            self.model.all_agents[edge[1]] for edge in downstream_edges
            if isinstance(self.model.all_agents[edge[1]], TransportWater) and self.model.all_agents[edge[1]].operational
        ]

        if not downstream_pipelines:
            print(f"Pump '{self.custom_id}' has no operational pipelines.")
            return

        total_capacity = sum(p.capacity for p in downstream_pipelines)
        for p in downstream_pipelines:
            share = (p.capacity / total_capacity) * amount if total_capacity > 0 else 0
            p.receive_water(share)
            print(f"Pump '{self.custom_id}' pumped {share} units of water to Pipeline '{p.custom_id}'.")



    def aggregate_demand(self):
        children = [self.model.all_agents[e[1]]
                    for e in self.model.graph.out_edges(self.custom_id)
                    if self.model.all_agents[e[1]].operational]

        self.water_demand = sum(getattr(ch, "water_demand", 0)
                                for ch in children)
        return self.water_demand

class StoreWater( PowerDebugMixin,FunctionalityAgent):
    def __init__(self, model, properties):
        super().__init__(model, properties)
        self.custom_id = properties["node_id"]
        self.capacity = 450 #properties.get("Storage_Capacity", 250)
        self.water_level = 250 #properties.get("Initial_Water_Level", 100)
        #self.water_level = 0
        loc_str = properties.get("location", "0,0")
        self.location = tuple(map(float, loc_str.split(",")))
        self.repair_crew_assigned = False
        self.water_demand = self.capacity
        self.outage_duration = 0



    def receive_water(self, amount):
        if not self.operational:
            return 0

        if amount <= 0:
            return 0
        inflow = min(max(0,self.capacity - self.water_level), amount)
        self.water_level += inflow
        self.water_demand  = self.capacity - self.water_level   # ← NEW

        print(f"{self.custom_id} received {inflow} units of water. Current level: {self.water_level}")
        return inflow


    # called every tick *before* aggregate_demand runs upstream
    def set_own_demand(self):
        # “I would like to be completely full”
        self.water_demand = self.capacity - self.water_level
        return self.water_demand



    def provide_water(self, amount):
        if not self.operational:
            return 0
        outflow = min(self.water_level, amount)
        self.water_level -= outflow
        self.water_demand  = self.capacity - self.water_level   # ← NEW

        return outflow



    def store(self):
        tick = self.model.schedule.time
        if getattr(self, "_last_tick", -1) == tick:
            return
        self._last_tick = tick
        if not self.operational:
            print(f"{self.custom_id} is not operational.")
            return
        if self.water_level == 0:
            print(f"{self.custom_id} has no water to distribute.")
            for _, pipe_id in self.model.graph.out_edges(self.custom_id):
                p = self.model.all_agents[pipe_id]
                if isinstance(p, TransportWater):
                    p.incoming_water = 0
            return


        downstream_edges = self.model.graph.out_edges(self.custom_id)
        downstream_agents = [self.model.all_agents[edge[1]] for edge in downstream_edges]

        for agent in downstream_agents:
            if agent.operational and hasattr(agent, 'receive_water'):
                demand = getattr(agent, 'water_demand', 10)
                delivered = self.provide_water(demand)
                agent.receive_water(delivered)
                print(f"{self.custom_id} provided {delivered} units of water to {agent.custom_id}.")
                if self.water_level <= 0:
                    break

        served = delivered > 0         #self.water_level > 0

        if served:
            self.outage_duration = 0           # reset when tank not empty
        else:
            self.outage_duration += 1

        self._auto_log()

class StochasticDemand:

    def _draw_demand(self, base):
        if not self.model.stochastic_demand:        # flag OFF
            return base
        sigma = self.model.noise * base
        return max(0, random.gauss(base, sigma))

class ConsumePower(StochasticDemand,PowerDebugMixin,FunctionalityAgent):
    """
    Consumes power if power is available and ConsumeVehicle has enough vehicles.
    Power demand is met from upstream transport power agents (e.g., powerlines).
    """
    def __init__(self, model, properties):
        super().__init__(model, properties)
        self.custom_id           = properties["node_id"]
        self.power_nominal_load   = properties.get("Power_Total_Load", 10)
        self.power_demand        = self.power_nominal_load
        self.power_demand_received = 0
        self.available_power     = 0
        self.efficiency          = 0
        self.operational         = True
        self.resource            = properties.get("resource", "")
        loc_str                  = properties.get("location", "0,0")
        self.location            = tuple(map(float, loc_str.split(",")))
        self.repair_crew_assigned = False
        self.powered             = False
        self.power_outage = 0
        self.outage_duration = 0



    def collect_power_demand(self):
        self.power_demand = self._draw_demand(self.power_nominal_load)
        # print(f"{self.custom_id} demands {self.power_demand:.1f}")
        return self.power_demand

    def check_vehicle_availability(self):
        """
        Check if there are enough vehicles available (via ConsumeVehicle)
        """
        vehicle_available = False
        predecessors = list(self.model.graph.predecessors(self.custom_id))
        for pred_id in predecessors:
            agent = self.model.all_agents.get(pred_id)
            if isinstance(agent, ConsumeVehicle):
                if agent.received_vehicles >= 0:
                    vehicle_available = True
                    break
        return vehicle_available

    def consume(self):
        super().update()
        # 1) Skip vehicle availability check if resource name contains "WaterTreatmentPlant" or "Pump"
        if "WaterTreatmentPlant" in self.resource or "Pump" in self.resource:
            print("Yes oh")
            print(f"{self.custom_id} skipping vehicle availability check due to resource type.")
            self.operational = True  # Assume operational since no vehicle dependency for these resources
        else:
            # 2) Check if ConsumeVehicle has enough vehicles (i.e., dependency check)
            vehicle_available = self.check_vehicle_availability()

            if not vehicle_available:
                print(f"{self.custom_id} cannot operate, as ConsumeVehicle does not have enough vehicles.")
                self.power_demand_received = 0
                self.efficiency = 0
                self.operational = False
                return  # Skip the rest of the update if no vehicles are available

            # 3) Proceed if ConsumeVehicle has enough vehicles
            self.operational = True  # Operational if both vehicle and pipeline conditions are met

        # 4) Process power infrastructure
        upstream_agents = [self.model.all_agents[edge[0]] for edge in self.model.graph.in_edges(self.custom_id)]

        # Reset power demand received each timestep
        self.power_demand_received = 0

        # Process power infrastructure
        power_received = sum(
            agent.power_outflow for agent in upstream_agents
            if agent.operational and isinstance(agent, TransportPower)
        )

        # Assign received power, ensuring no accumulation over time
        self.power_demand_received = min(self.power_demand, power_received)
        self.available_power = self.power_demand_received

        # Require power for operation unless explicitly bypassed
        if self.available_power <= 0:
            self.operational = False
            print(f"{self.custom_id} is not operational due to no power.")
        else:
            self.operational = True


        if self.available_power > 0:
            self.power_outage = 0
        else:
            self.power_outage += 1

        self.efficiency = self.available_power / self.power_demand if self.power_demand > 0 else 0

        print(f"{self.custom_id} received power: {self.power_demand_received}")
        print(f"{self.custom_id} received power: {self.power_demand_received},Power Demand :{self.power_demand},operational={self.operational}")

        self.powered = (self.available_power > 0)
        served = self.available_power >= self.power_demand
        self.outage_duration = 0 if served else self.outage_duration + 1
        self._auto_log()

class ConsumeWater(StochasticDemand,PowerDebugMixin,FunctionalityAgent):
    """
    Consumes water if water is available and ConsumeVehicle has enough vehicles.
    Water demand is met from upstream transport water agents (e.g., waterlines).
    """
    def __init__(self, model, properties):
        super().__init__(model, properties)
        self.custom_id = properties["node_id"]
        self.water_nominal_load = properties.get("Water_Total_Load", 10)
        self.water_demand = self.water_nominal_load
        self.water_received = 0
        self.available_water = 0
        self.efficiency = 0  # Scaling factor based on available water
        self.operational = True  # Initially not operational
        loc_str = properties.get("location", "0,0")
        self.location = tuple(map(float, loc_str.split(",")))
        self.repair_crew_assigned = False
        self.water_outage = 0
        self.outage_duration = 0



    def set_own_demand(self):
        # called once per tick in your pipeline logic
        self.water_demand = self._draw_demand(self.water_nominal_load)
        return self.water_demand

    def receive_water(self, amount):
        if not self.operational:
            self.water_received = 0
            return 0
        self.water_received = min(amount, self.water_demand)
        #self.efficiency = self.available_water / self.water_demand if self.water_demand > 0 else 0
        #print(f"{self.custom_id} received {self.water_received} units of water.")
        return self.water_received


    def check_vehicle_availability(self):
        """
        Check if there are enough vehicles available (via ConsumeVehicle)
        """
        vehicle_available = False
        predecessors = list(self.model.graph.predecessors(self.custom_id))
        for pred_id in predecessors:
            agent = self.model.all_agents.get(pred_id)
            if isinstance(agent, ConsumeVehicle):
                # If ConsumeVehicle has enough vehicles, return True
                if agent.received_vehicles >= 0: #Check/ TODO agent.received_vehicles > 0
                    vehicle_available = True
                    break
        return vehicle_available

    def consume_w(self):
        self.water_demand = self._draw_demand(self.water_nominal_load)
        super().update()
        # 1) Check if ConsumeVehicle has enough vehicles (i.e., dependency check)
        vehicle_available = self.check_vehicle_availability()
        print("Vehicle_Available", vehicle_available)

        if not vehicle_available:
            print(f"{self.custom_id} cannot operate, as ConsumeVehicle does not have enough vehicles.")
            self.water_received = 0
            self.efficiency = 0
            self.operational = False
            self._auto_log()
            return  # Skip the rest of the update if no vehicles are available

        # 2) Proceed if ConsumeVehicle has enough vehicles, and check if upstream pipelines are functional
        self.operational = True  # Operational if both vehicle and pipeline conditions are met

        # Proceed to receive water from upstream transport agents
        self.available_water = self.water_received #self.available_water += self.water_received
        print(f"{self.custom_id} received water: {self.water_received}")

        # ─── OUTAGE COUNTER ───────────────────
        if self.available_water > 0:
            self.water_outage = 0              # service restored
        else:
            # either pipeline empty or demand not met
            self.water_outage = getattr(self, "water_outage", 0) + 1
        #

        served = self.available_water >= self.water_demand
        self.outage_duration = 0 if served else self.outage_duration + 1

        print(f"{self.custom_id} received water: {self.water_received},Water Demand :{self.water_demand},operational={self.operational}")
        self.efficiency = (self.water_received / self.water_demand) if self.water_demand > 0 else 0 #if self.water_demand else 0
        self.water_received = 0
        self._auto_log()

# |-----Transportation Infrastructure -----|
class EnableService(FunctionalityAgent):
    """
    Checks for power and water availability from upstream nodes,
    and sets self.enabled, self.service_quality, and self.service_score based on thresholds.
    """
    def __init__(self, model, properties):
        super().__init__(model, properties)
        self.custom_id = properties["node_id"]
        self.enabled = False
        self.service_quality = "none"  # can be 'none', 'low', 'medium', 'high'
        self.service_score = 0.0       # numerical score for QoS/QoL tracking

        # Thresholds from graph/properties
        self.activation_low = float(properties.get("activation_low", 0.3))
        self.activation_medium = float(properties.get("activation_medium", 0.6))
        self.activation_high = float(properties.get("activation_high", 0.9))

        loc_str = properties.get("location", "0,0")
        self.location = tuple(map(float, loc_str.split(",")))
        self.repair_crew_assigned = False
        self.outage_duration = 0





    def service(self):

        # Get efficiencies from upstream power and water agents
        power_efficiencies = []
        water_efficiencies = []

        for pred_id in self.model.graph.predecessors(self.custom_id):
            agent = self.model.all_agents.get(pred_id)
            if isinstance(agent, ConsumePower):
                power_efficiencies.append(agent.efficiency)
            elif isinstance(agent, ConsumeWater):
                water_efficiencies.append(agent.efficiency)

        # Default to 0 if no upstream of that type
        power_eff = min(power_efficiencies) if power_efficiencies else 0
        water_eff = min(water_efficiencies) if water_efficiencies else 0

        print(f"\n [EnableService {self.custom_id}] Checking thresholds:")
        print(f"   ↳ Power Efficiency: {power_eff}, Water Efficiency: {water_eff}")

        # Evaluate thresholds (both must meet the same level)
        if power_eff >= self.activation_high and water_eff >= self.activation_high:
            self.service_quality = "high"
            self.service_score = 1.0
        elif power_eff >= self.activation_medium and water_eff >= self.activation_medium:
            self.service_quality = "medium"
            self.service_score = 0.66
        elif power_eff >= self.activation_low and water_eff >= self.activation_low:
            self.service_quality = "low"
            self.service_score = 0.33
        else:
            self.service_quality = "none"
            self.service_score = 0.0

        self.enabled = self.service_quality != "none"
        self.operational = self.enabled

        print(f"   Quality Level: {self.service_quality}, Score: {self.service_score}, Enabled: {self.enabled}")


        was_enabled = self.enabled      # remember previous state
        # threshold logic … sets self.enabled
        if self.enabled:
            self.outage_duration = 0
        else:
            self.outage_duration += 1


class ConsumeVehicle(FunctionalityAgent):
    def __init__(self, model, properties):
        super().__init__(model, properties)
        self.custom_id = properties["node_id"]
        self.max_intake_per_step = float(properties.get("vehicle_demand", 5))
        self.received_vehicles = 0
        #self.available_vehicles = 0  # Initialize available vehicles
        self.resource = properties.get("resource", None)
        self.operational = True
        loc_str = properties.get("location", "0,0")
        self.location = tuple(map(float, loc_str.split(",")))
        self.repair_crew_assigned = False
        self.generator_id = next(node_id
        for node_id, data in model.graph.nodes(data=True)
        if data.get("Functionality") == "GenerateVehicle"
           and data.get("resource") == self.resource)

    @property
    def available_vehicles(self):
        return self.model.node_vehicle_queues[self.generator_id]

    @available_vehicles.setter
    def available_vehicles(self, value):
        self.model.node_vehicle_queues[self.generator_id] = value





    def consume_t(self):
        tick = self.model.schedule.time
        if getattr(self, "_last_tick", -1) == tick:
            return
        self._last_tick = tick
        print(f"\n[ConsumeVehicle {self.custom_id}] look for cars (gen stock={self.available_vehicles})")
        self.received_vehicles = 0            # reset per tick
        q = self.model.node_vehicle_queues    # short-hand

        # --- pull from every upstream road once ------------------------
        for pred_id in self.model.graph.predecessors(self.custom_id):
            pred = self.model.all_agents.get(pred_id)
            if not isinstance(pred, TransportVehicle):
                continue

            take = min(
                pred.vehicle_output,
                self.max_intake_per_step - self.received_vehicles
            )
            if take == 0:
                continue

            # 1️⃣ remove from the road segment
            pred.vehicle_output   -= take
            pred.current_vehicles -= take
            q[pred_id]            = q.get(pred_id, 0) - take   # debit once

            # 2️⃣ remember how many we took this tick
            self.received_vehicles += take
            print(f"   pulled {take} from TV {pred_id}")

            if self.received_vehicles >= self.max_intake_per_step:
                break
        # ---------------------------------------------------------------

        # --- credit the generator exactly once -------------------------
        if self.received_vehicles:
            q[self.generator_id] = q.get(self.generator_id, 0) + self.received_vehicles
            print(f"   returned {self.received_vehicles} to generator {self.generator_id}")
        # ---------------------------------------------------------------

        self.operational = True   # consumer never “fails” on its own
        print(f"[ConsumeVehicle {self.custom_id}] done (received={self.received_vehicles})")





    def get_key_from_value(self,d, value):
        return [key for key, val in d.items() if val == value]


class GenerateVehicle(FunctionalityAgent):
    def __init__(self, model, properties):
        super().__init__(model, properties)
        self.custom_id = properties["node_id"]
        self.resource = properties.get("resource", None)
        self.vehicle_output = 0  # How many vehicles we release this step
        self.available_vehicles = self.model.node_vehicle_queues.get(self.custom_id, 0)
        loc_str = properties.get("location", "0,0")
        self.location = tuple(map(float, loc_str.split(",")))
        self.repair_crew_assigned = False


        # # Link to all consumers of the same resource
        # self.linked_consume_vehicles = [
        #     agent for agent in self.model.schedule.agents
        #     if isinstance(agent, ConsumeVehicle) and agent.resource == self.resource
        # ]
        # print("self.linked_consume_vehicles",self.linked_consume_vehicles)

        # # Sync initial queue
        # for cagent in self.linked_consume_vehicles:
        #     print("AGENTS-Generate",cagent.custom_id)
        #     self.model.node_vehicle_queues[cagent.custom_id] = self.available_vehicles
        #     cagent.available_vehicles = self.available_vehicles  # Sync with ConsumeVehicle

    def generate_t(self):
        tick = self.model.schedule.time
        if getattr(self, "_last_tick", -1) == tick:
            return
        self._last_tick = tick

        if self.custom_id not in self.model.node_vehicle_queues:
            self.model.node_vehicle_queues[self.custom_id] = 0

        available = self.model.node_vehicle_queues[self.custom_id]
        transport_capacity = float(self.properties.get("Transport_Capacity", 5))

        # Check if water or power is operational upstream
        power_ok = any(
            isinstance(self.model.all_agents[edge[0]], ConsumePower) and
            self.model.all_agents[edge[0]].operational
            for edge in self.model.graph.in_edges(self.custom_id)
        )
        water_ok = any(
            isinstance(self.model.all_agents[edge[0]], ConsumeWater) and
            self.model.all_agents[edge[0]].operational
            for edge in self.model.graph.in_edges(self.custom_id)
        )

        # If either is available, release up to transport_capacity (but not > available)
        if power_ok or water_ok:
            #if available > transport_capacity:
            self.vehicle_output = min(transport_capacity, available)
        else:
            self.vehicle_output = 0

        self.available_vehicles = available


    def get_key_from_value(self,d, value):
        return [key for key, val in d.items() if val == value]


class TransportVehicle(FunctionalityAgent):
    """
    Holds vehicles and can push vehicles to downstream ConsumeVehicle (if it is the next agent).
    TransportVehicle only pushes to ConsumeVehicle if there is a demand.
    """
    def __init__(self,model, properties):
        super().__init__(model, properties)
        self.custom_id = properties["node_id"]
        self.capacity = float(properties.get("Transport_Capacity", 10))
        self.current_vehicles = 0
        self.vehicle_output = 0  # Vehicles available to push downstream
        loc_str = properties.get("location", "0,0")
        self.location = tuple(map(float, loc_str.split(",")))
        self.repair_crew_assigned = False
        self.model.node_vehicle_queues[self.custom_id] = 0



    def transport_t(self):
        """
        Update the state of TransportVehicle:
        Push vehicles to downstream ConsumeVehicle if its demand is not met.
        If the demand is met, vehicles remain in the TransportVehicle's queue.
        """
        tick = self.model.schedule.time

        # first visit this tick → only expose what we already hold
        if getattr(self, "_last_tick", -1) != tick:
            self._last_tick = tick
            self.vehicle_output = self.current_vehicles
            return

        self.vehicle_output = 0 #Todo:consider removing, might leave for bidirectional flow
        print(f"\n [TransportVehicle {self.custom_id}] Updating. current={self.current_vehicles}/{self.capacity}")
        incoming_vehicles = 0

        # Pull vehicles from upstream agents
        preds = list(self.model.graph.predecessors(self.custom_id))
        for pid in preds:

            # ✨ NEW – skip restricted or blocked roads
            edge_data = self.model.graph.edges[pid, self.custom_id]
            if not self.model.edge_is_driveable_by_public(edge_data):
                continue


            agent = self.model.all_agents.get(pid)
            if agent is None:
                continue
            can_take = self.capacity - self.current_vehicles
            if can_take <= 0:
                continue  # no room left

            if isinstance(agent, GenerateVehicle):
                available = agent.vehicle_output
                moved = min(available, can_take)
                self.current_vehicles += moved
                agent.vehicle_output -= moved
                incoming_vehicles += moved

                # ─── keep the global vehicle total balanced ───
                q = self.model.node_vehicle_queues
                q[agent.custom_id] = q.get(agent.custom_id, 0) - moved   # take from source
                q[self.custom_id]  = q.get(self.custom_id, 0) + moved    # give to self



                if moved > 0:
                    print(f"   Pulled {moved} from [GenerateVehicle {pid}], now {self.current_vehicles}/{self.capacity}")

            # elif isinstance(agent, DirectTraffic):
            #     available = agent.number_in_queue
            #     moved = min(available, can_take)
            #     self.current_vehicles += moved
            #     agent.number_in_queue -= moved
            #     incoming_vehicles += moved
            #     if moved > 0:
            #         print(f"   Pulled {moved} from [DirectTraffic {pid}], now {self.current_vehicles}/{self.capacity}")

            elif isinstance(agent, TransportVehicle):
                available = agent.vehicle_output
                moved = min(available, can_take)
                self.current_vehicles += moved
                agent.vehicle_output -= moved
                incoming_vehicles += moved

                q = self.model.node_vehicle_queues
                q[agent.custom_id] = q.get(agent.custom_id, 0) - moved   # take from source
                q[self.custom_id]  = q.get(self.custom_id, 0) + moved    # give to self


                if moved > 0:
                    print(f"   Pulled {moved} from [TransportVehicle {pid}], now {self.current_vehicles}/{self.capacity}")

        # Set the output to everything we currently have
        self.vehicle_output = self.current_vehicles

        # # Optional: Update system-wide queue tracker
        # self.model.node_vehicle_queues[self.custom_id] = self.current_vehicles

        print(f" [TransportVehicle {self.custom_id}] Ready to output: {self.vehicle_output}")


class DirectTraffic(FunctionalityAgent):
    """
    Routes vehicles from upstream TransportVehicle to downstream TransportVehicle.
    """
    def __init__(self, model, properties):
        super().__init__(model, properties)
        self.custom_id = properties["node_id"]
        self.vehicle_queue_capacity = float(properties.get("Transport_Capacity", 10.0))  # Max number of vehicles the queue can hold
        self.routing_capacity = float(properties.get("routing_capacity", 5.0))  # Max number of vehicles to route per step
        self.number_in_queue = 0  # Actual number of vehicles currently in the queue
        loc_str = properties.get("location", "0,0")
        self.location = tuple(map(float, loc_str.split(",")))
        self.repair_crew_assigned = False
        self.model.node_vehicle_queues[self.custom_id] = 0
        self.operational = True
        self.outage_duration = 0



    # ────────────────────────────────────────────────────────────────
    # HELPER FUNCTION – does one thing: fill `self.number_in_queue`
    # ----------------------------------------------------------------
    def _pull_from_upstream(self):
        """
        Move vehicles from every upstream TransportVehicle into this
        intersection’s local queue, up to `vehicle_queue_capacity`.
        """
        for pred_id in self.model.graph.predecessors(self.custom_id):

            edge_data = self.model.graph.edges[pred_id, self.custom_id]
            if not self.model.edge_is_driveable_by_public(edge_data):
                continue

            pred_agent = self.model.all_agents.get(pred_id)
            if not isinstance(pred_agent, TransportVehicle):
                continue

            free_space = self.vehicle_queue_capacity - self.number_in_queue
            if free_space <= 0:
                break                     # queue is already full

            pull = min(pred_agent.vehicle_output, free_space)

            if pull > 0:
                self.number_in_queue       += pull
                pred_agent.vehicle_output  -= pull
                pred_agent.current_vehicles -= pull

                q = self.model.node_vehicle_queues
                q[pred_id]      = q.get(pred_id, 0) - pull
                q[self.custom_id] = q.get(self.custom_id, 0) + pull

    def direct(self):
        tick = self.model.schedule.time

        # ── pull from upstream once per tick ──────────────────────────────
        if getattr(self, "_last_tick", -1) != tick:
            self._last_tick = tick
            self._pull_from_upstream()        # <─ moved into its own helper
                                             #     so we can reuse later
        if self.number_in_queue == 0:
            return

        # ── build candidate list (no U-turn) ─────────────────────────────
        edges        = list(self.model.graph.out_edges(self.custom_id))
        last_edge_in = getattr(self, "_last_edge_in", None)

        candidates, capacity_left = [], []
        for e in edges:
            if e == last_edge_in:                           # block U-turn
                continue
            edge_data = self.model.graph.edges[e]
            if not self.model.edge_is_driveable_by_public(edge_data):
                continue

            dst = e[1]
            dst_ag = self.model.all_agents.get(dst)
            if not isinstance(dst_ag, TransportVehicle):
                continue

            free = max(dst_ag.capacity - dst_ag.current_vehicles, 0)
            if free == 0:
                continue
            candidates.append(e)
            capacity_left.append(free)

        if not candidates:
            return

        # ── multinomial fan-out respecting routing_capacity ──────────────
        send_total = int(min(self.number_in_queue, int(self.routing_capacity)))
        weights    = np.array(capacity_left) / sum(capacity_left)
        split      = np.random.multinomial(send_total, weights)

        alloc = {}
        q = self.model.node_vehicle_queues
        for e, qty in zip(candidates, split):
            if qty == 0:
                continue
            dst_id = e[1]
            dst_ag = self.model.all_agents[dst_id]
            dst_ag.current_vehicles += qty
            self.number_in_queue    -= qty

            q[self.custom_id] -= qty
            q[dst_id]         = q.get(dst_id, 0) + qty

            edge_key = (self.custom_id, dst_id)
            self.model.edge_traffic_count[edge_key] = (
                self.model.edge_traffic_count.get(edge_key, 0) + qty
            )
            alloc[e] = qty

        # remember where the **largest** incoming batch came from
        if alloc:
            self._last_edge_in = max(
                alloc, key=lambda e: alloc[e]
            )

        self.operational = (self.number_in_queue > 0)
        print(f"[DirectTraffic {self.custom_id}] Routed {alloc} | "
              f"left={self.number_in_queue}")
        can_route = any(self.model.edge_is_driveable_by_public(self.model.graph.edges[u, v])
                    for u, v in self.model.graph.out_edges(self.custom_id))

        self.outage_duration = 0 if can_route else self.outage_duration + 1

        # end direct()


class TransportRepairVehicle(TransportVehicle):
    """Placeholder for a repair-only road segment.

    It satisfies GraphDrivenScheduler’s look-ups but never moves
    civilian vehicles, so it cannot change node_vehicle_queues.
    """
    # def __init__(self, model, properties):
    #     # call parent so custom_id, queue entry, etc. are created
    #     super().__init__(model, properties)

    # override edge phase with a no-op
    def transport_t(self):
        pass



class RepairTask(FunctionalityAgent):
    """Passive node that turns red when a linked asset fails
       and green when the crew finishes."""
    def __init__(self, model, properties):
        super().__init__(model, properties)
        self.custom_id = properties["node_id"]
        loc_str = properties.get("location", "0,0")
        self.location = tuple(map(float, loc_str.split(",")))

    def service(self):        # stage name in your StagedActivation list
        self.update()         # keep outage timer logic

#TODO:Failure occurs on the roads, ie damages. Roads physial status is damaged and it becomes unoperational

# -------- graph_scheduler.py ---------------------------------------------


def _is_edge(agent):
    """Only agents whose id starts with 'transports ' are edges."""
    uid = getattr(agent, "custom_id", "")
    return uid.startswith("transports ")

_METHOD_ORDER = [
    "check_failure", "repair","set_own_demand","aggregate_demand",
    "generate",
    "transport", "passpower",
    "distribute","consume","pump",
      "transport_w", "treat",
     "store","passwater",
    "consume_w","generate_t",
     "direct", "transport_t","consume_t","service",
    "update"
]

def _run(agent):
    for m in _METHOD_ORDER:
        fn = getattr(agent, m, None)
        if callable(fn):
            fn()

class GraphDrivenScheduler(BaseScheduler):
    """Edges → Nodes → Edges inside every SCC; DAG order between SCCs."""
    def __init__(self, model):
        super().__init__(model)

    def step(self):
        G = self.model.graph
        condense = nx.algorithms.components.condensation

        # -------- 1 ▸ SCC condensation (version-agnostic) -----------------
        sig = inspect.signature(condense)
        if "return_mapping" in sig.parameters:            # NetworkX ≥ 3.0
            C, cmap = condense(G, return_mapping=True)
        elif "mapping" in sig.parameters:                 # NetworkX 2.6-2.8
            C, cmap = condense(G, mapping=True)
        else:                                             # NetworkX ≤ 2.5
            sccs = list(nx.strongly_connected_components(G))
            C    = condense(G, sccs)
            cmap = {v: i for i, comp in enumerate(sccs) for v in comp}

        # -------- 2 ▸ topological sweep over SCCs -------------------------
        for comp in nx.topological_sort(C):
            members = [uid for uid, cid in cmap.items() if cid == comp]
            edges   = [uid for uid in members if _is_edge(self.model.all_agents[uid])]
            nodes   = [uid for uid in members if uid not in edges]

            # ---- phase 1: edges move pre-existing flow
            for uid in edges:
                _run(self.model.all_agents[uid])

            # ---- phase 2: nodes generate / transform / aggregate
            for uid in nodes:
                _run(self.model.all_agents[uid])

            # ---- phase 3: edges move the new flow
            for uid in edges:
                _run(self.model.all_agents[uid])

            for ag in list(self.agents):
                if getattr(ag, "custom_id", None) not in self.model.graph:
                    _run(ag)

        self.steps += 1
        self.time  += 1

# ─── central lookup:   resource-type → list of fields to flip on failure
SHUTDOWN = {
    "power":   ["switch", "line_open"],    # PowerLine / PassPower
    "water":   ["valve_open", "pipe_open"],# WaterPipeline / PassWater
    "vehicle": ["road_open", "blocked"],   # RoadLink / PassVehicle
}

#from mesa.time import StagedActivation
#from graph_scheduler import GraphDrivenScheduler
class NetworkModel(Model):
    def __init__(self, network_file, stochastic_demand:bool=STOCHASTIC_DEMAND, noise: float=NOISE,priority_policy=REPAIR_POLICY):
        super().__init__()
        self.stochastic_demand = stochastic_demand
        self.noise          = noise
        self.global_vehicle_count =  GLOBAL_VEHICLE_COUNT #1200  # Example user-defined vehicle count
        self.node_vehicle_queues = {}  # Dictionary to store vehicle counts per node
        self.vehicle_pipeline = {}
        self.vehicles_initialized = False  # Flag to prevent re-initialization
        self.edge_traffic_count={}
        self.total_outage_times = []
        # ---- custom metric accumulators --------------------------
        self.metrics = {
            "crew_travel_ticks"     : 0,    # total over the whole run
            "crit_weighted_outage"  : 0.0,
            "svs_weighted_outage"   : 0.0,
        }
        self.schedule = GraphDrivenScheduler(self)
        self.graph = nx.read_graphml(network_file)
        self.assets_by_resource = {}   # functionality nodes (transformer, pump…)
        self.tasks_by_resource  = {}   # RepairTask nodes only

        self.all_agents = {}
        self.resources ={}
        self.create_agents()
        self.initialize_global_vehicles()
        self.priority_policy = priority_policy
        self.temporarily_closed_switches = set()


        # After reading the network file into self.graph:



        # ❶ identify every ResidentialBuilding node in the graph
        self.depots = [
            n for n, data in self.graph.nodes(data=True)
            if data.get("Functionality") == "GenerateVehicle"   # or other tag you use
               and "ResidentialBuilding" in data.get("resource", "")
        ]
        if not self.depots:
            raise ValueError("No residential depots found in graph.")


        # # Load repair config
        # with open("failure_events_config.json", "r") as f:
        #     config = json.load(f)

        self.repair_crew_count = REPAIR_CREW_COUNT
        self.repair_crews = []
        self.repair_manager = RepairManager(self, policy=priority_policy)

        for i in range(self.repair_crew_count):
            crew = RepairCrew(custom_id=f"RepairCrew_{i}", model=self)
            self.schedule.add(crew)
            self.repair_crews.append(crew)

        # DEBUG: confirm the crews are inside the scheduler
        dbg(f"CREWS IN SCHEDULE → {[a.custom_id for a in self.schedule.agents if isinstance(a, RepairCrew)]}")


                # ── helpers used by several metrics ───────────────────────────────────────────
        def _all(a_cls):
            return (ag for ag in self.schedule.agents if isinstance(ag, a_cls))

        def _safe_ratio(num, den):
            return 0 if den == 0 else num / den



        self.datacollector = DataCollector(
        model_reporters = {
            # -------------- your original ----------------
            "FailedComponents"        : self.get_failed_components_count,
            "UnservedPowerDemand"     : self.calculate_unserved_power_demand,
            "TotalPowerDemand"        : self.calculate_total_power_demand,
            "UnservedWaterDemand"     : self.calculate_unserved_water_demand,
            "TotalWaterDemand"        : self.calculate_total_water_demand,
            "AvgServiceScore"         : lambda m: np.mean([
                                          ag.service_score for ag in _all(EnableService)
                                      ]),
            "EnabledServiceRatio"     : lambda m: np.mean([
                                          ag.enabled for ag in _all(EnableService)
                                      ]),
            "QoL_ResidentialScore"    : lambda m: np.mean([
                                          ag.service_score
                                          for ag in _all(EnableService)
                                          if "Residential" in getattr(ag, "resource", "")
                                      ]),
            "AvgResidentialOutage"    : lambda m: np.mean([
                                          getattr(ag, "outage_duration", 0)
                                          for ag in _all(EnableService)
                                          if "Residential" in getattr(ag, "resource", "")
                                      ]),

            # -------------- NEW demand↔supply health ----------------
            "TotalPowerServed"        : lambda m: sum(
                                          ag.available_power for ag in _all(ConsumePower)),
            "UnservedPowerPct"        : lambda m: _safe_ratio(
                                          m.calculate_unserved_power_demand(),
                                          m.calculate_total_power_demand()),
            "TotalWaterServed"        : lambda m: sum(
                                          ag.available_water for ag in _all(ConsumeWater)),
            "UnservedWaterPct"        : lambda m: _safe_ratio(
                                          m.calculate_unserved_water_demand(),
                                          m.calculate_total_water_demand()),

            # -------------- NEW repair-crew workload ----------------
            "OpenRepairTasks"         : lambda m: len(m.repair_manager.failed_agents),
            "CrewIdleRatio"           : lambda m: _safe_ratio(
                                          sum(c.state == "idle" for c in m.repair_crews),
                                          len(m.repair_crews)),

            # -------------- NEW vehicle flow sanity ----------------
            "VehiclesOnEdges": lambda m: sum(ag.current_vehicles for ag in m.schedule.agents if isinstance(ag, TransportVehicle)   # adjust class names
                                    ),


            # -------------- NEW functionality impact ----------------
            "NonOperationalAssets"    : lambda m: sum(
                                          not ag.operational for ag in _all(FunctionalityAgent)),

            # -------------- NEW outage by consumer type -------------

            # average outage duration *for each label* you care about
            "AvgOutage_Residential"   : lambda m: np.mean([
                                          getattr(ag, "outage_duration", 0)
                                          for ag in _all(EnableService)
                                          if "Residential" in getattr(ag, "resource", "")
                                      ]),
            "AvgOutage_Commercial"    : lambda m: np.mean([
                                          getattr(ag, "outage_duration", 0)
                                          for ag in _all(EnableService)
                                          if "Commercial" in getattr(ag, "resource", "")
                                      ]),

            "AvgServiceOutage" : lambda m: np.mean([
                        ag.outage_duration for ag in _all(EnableService)
                    ]),
            "AvgPowerOutage"   : lambda m: np.mean([
                                    ag.power_outage for ag in _all(ConsumePower)
                                ]),
            "AvgWaterOutage"   : lambda m: np.mean([
                                    ag.water_outage for ag in _all(ConsumeWater)
                                ]),
            "CrewTravelTicks"       : lambda m: m.metrics["crew_travel_ticks"],
            "CritWeightedOutage"    : lambda m: m.metrics["crit_weighted_outage"],
            "SVSWeightedOutage"     : lambda m: m.metrics["svs_weighted_outage"],
        },

        # -------------------------------------------------------------------------
        agent_reporters = {
            # keep the ones you already had
            "AgentName"        : lambda a: a.custom_id,
            "PhysicalStatus"      : lambda a: getattr(a, "physical_status", None)
                                  if isinstance(a, FunctionalityAgent) else None,
            "Operational"         : lambda a: getattr(a, "operational", None)
                                  if isinstance(a, FunctionalityAgent) else None,
            "OutageDuration"      : lambda a: getattr(a, "outage_duration", None)
                                  if isinstance(a, FunctionalityAgent) else None,

            # ---------- NEW per-consumer received volumes ------------
            "PowerDemand"  : lambda a: a.power_demand if isinstance(a, ConsumePower) else None,
            "WaterDemand"  : lambda a: a.water_demand if isinstance(a, ConsumeWater) else None,
            "PowerReceived"       : lambda a: a.available_power
                                  if isinstance(a, ConsumePower) else None,
            "WaterReceived"       : lambda a: a.available_water
                                  if isinstance(a, ConsumeWater) else None,

            # service-level outage
            "ServiceOutage" : lambda a: getattr(a, "outage_duration", None)
                              if isinstance(a, EnableService) else None,
            # resource-level
            "PowerOutage"   : lambda a: getattr(a, "power_outage", None)
                              if isinstance(a, ConsumePower)  else None,
            "WaterOutage"   : lambda a: getattr(a, "water_outage", None)
                              if isinstance(a, ConsumeWater)  else None,



        }
    )



    # def create_agents(self):
    #     sorted_nodes = sorted(self.graph.nodes(data=True), key=lambda x: x[1].get('index', float('inf')))
    #     for node, attrs in sorted_nodes:
    #         print("NODE",node)
    #         agent_type = attrs.get('type', 'Unknown')
    #         # Map GraphML types to class names
    #         class_name = agent_type.replace(' ', '').replace('_', '')
    #         agent_class = globals().get(class_name, ResourceAgent)
    #         if agent_class is None:
    #             print(f"WARNING: Class '{class_name}' not found. Defaulting to ResourceAgent.")
    #             agent_class = ResourceAgent  # Default to ResourceAgent if class not found
    #         agent = agent_class(node, self, attrs)
    #         self.schedule.add(agent)
    #         self.all_agents[node] = agent

    def is_repair_only(self, node_id):
        nd = self.graph.nodes[node_id]
        return bool(nd.get("repair_only", False) or
                nd.get("restricted",   False))

    def edge_is_driveable_by_public(self, edge_data) -> bool:
        """Public traffic may drive on this edge?"""
        if edge_data.get("blocked", False):
            return False        # physically damaged
        if edge_data.get("repair_only", False) or edge_data.get("restricted", False):
            return False        # reserved for repair crews
        return True

    def crew_subgraph(self):
        """Return a graph of every *open* road; blocked edges are removed."""
        keep = []
        for u, v, d in self.graph.edges(data=True):
            if d.get("blocked", False):                # washed-out etc.
                continue
            # ensure length in metres
            if "length" not in d:
                x1, y1 = map(float, self.graph.nodes[u]["location"].split(","))
                x2, y2 = map(float, self.graph.nodes[v]["location"].split(","))
                d["length"] = ((x1-x2)**2 + (y1-y2)**2) ** 0.5
            keep.append((u, v))
        return nx.edge_subgraph(self.graph, keep).copy()




    def create_agents(self):
        """
        • builds every agent once, in topological order
        • any node whose Functionality == "TransportRepairVehicle"
          (or whose attr repair_only == True) becomes a **dummy spur**:
            ▸ it is registered in self.all_agents
            ▸ it is *not* added to the scheduler, so it never runs
        """

        try:
            #   break cycles → strongly-connected components
            sccs = list(nx.strongly_connected_components(self.graph))
            C    = nx.condensation(self.graph, sccs)          # SCC → DAG
            order = list(nx.topological_sort(C))              # safe order
        except nx.NetworkXUnfeasible:
            raise RuntimeError("Graph contains unavoidable cycles")

        #  build agents, SCC by SCC in topo-order
        for comp_idx in order:
            for node in sccs[comp_idx]:

                raw_attr = self.graph.nodes[node]
                props    = dict(raw_attr)         # never mutate the original
                props["node_id"] = node

                func_name = props.get("Functionality", "None")

                # ──  repair-only *spurs* become dummy edges ──────────────
                if (
                    props.get("repair_only", False)
                    or func_name == "TransportRepairVehicle"
                ):
                    dummy = TransportRepairVehicle(self, props)
                    self.all_agents[node] = dummy      # lookup works
                    continue                           # no scheduler.add()

                # ──  normal assets / roads / buildings  ──────────────────
                agent_cls = globals().get(func_name, FunctionalityAgent)
                if agent_cls is FunctionalityAgent and func_name != "None":
                    print(f"⚠︎ Functionality “{func_name}” not found – "
                          f"defaulting to FunctionalityAgent")

                agent = agent_cls(self, props)
                self.schedule.add(agent)
                self.all_agents[node] = agent

                # track by resource (optional bookkeeping used elsewhere)
                res_name = props.get("resource")
                if res_name:
                    if isinstance(agent, RepairTask):
                        self.tasks_by_resource[res_name]  = agent
                    else:
                        self.assets_by_resource[res_name] = agent





    def step(self):
        #self.schedule.step()          # runs every stage once

        tick = self.schedule.time
        # for ag in self.all_agents.values():
        #     if isinstance(ag, FunctionalityAgent):
        #         if not ag.operational:              # still broken
        #             ag.outage_duration = getattr(ag, "outage_duration", 0) + 1

        for ag in self.all_agents.values():
            if isinstance(ag, PowerDebugMixin): ag._snapshot(tick)

        # (optional debug prints & datacollector calls here)
        # print("\n **DEBUGGING VEHICLE TRANSFERS**")
        for agent in self.all_agents.values():
            if isinstance(agent, TransportVehicle):
                print(f" TransportVehicle {agent.custom_id}: Available={agent.vehicle_output}, Current Vehicles={agent.current_vehicles}")
            elif isinstance(agent, ConsumeVehicle):
                print(f" ConsumeVehicle {agent.custom_id}:, Received={agent.received_vehicles}")

        # ──-- debugging helper ──--
        before_dict = dict(self.node_vehicle_queues)          # shallow copy
        before_total = sum(before_dict.values())

        self.schedule.step()                                  # ← runs all agents

        # 2) IMMEDIATELY after everything has run, clear any leftover water in all TransportWater agents:
        for agent in self.schedule.agents:
            if isinstance(agent, TransportWater):
                agent.incoming_water = 0.0

        # If you also have TransportPower / TransportVehicle buffers to clear,
        # just add similar loops:
        # for agent in self.schedule.agents:
        #     if isinstance(agent, TransportPower):
        #         agent.incoming_power = 0
        # for agent in self.schedule.agents:
        #     if isinstance(agent, TransportVehicle):
        #         agent.incoming_vehicles = 0

        after_total  = self._vehicle_total()

        if after_total != self.global_vehicle_count:
            import difflib, pprint, sys
            print(f"\n Drift in tick {self.schedule.time}: "
                  f"{before_total} → {after_total}", file=sys.stderr)

            diff = difflib.unified_diff(
                pprint.pformat(before_dict, width=120).splitlines(),
                pprint.pformat(self.node_vehicle_queues, width=120).splitlines(),
                fromfile="before", tofile="after", lineterm=""
            )
            print("\n".join(diff), file=sys.stderr)
            raise AssertionError("Vehicle count drifted!")

        assert self._vehicle_total() == self.global_vehicle_count, "Vehicle count drifted!"

        self.datacollector.collect(self)

    def _vehicle_total(self):
        # every pool is now stored once: at generators, TransportVehicle and DirectTraffic
        return sum(self.node_vehicle_queues.values())





    def log_traffic_state(self):
        print("\n Traffic Flow Report:")
        for edge, count in self.edge_traffic_count.items():
            print(f"  {edge[0]} → {edge[1]}: {count} vehicle(s)")
        self.edge_traffic_count.clear()


    def get_failed_components_count(self):
        return sum(1 for a in self.all_agents.values()if getattr(a, "physical_status", "") in {"failed", "under_repair"})

    def calculate_unserved_power_demand(self):
        power_resource = set()
        total_demand  = 0
        total_served = 0
        for agent in self.all_agents.values():
            if isinstance(agent, ConsumePower) and agent.power_demand > 0:
                if agent.resource not in power_resource:
                    power_resource.add(agent.resource)
                    total_demand += agent.power_demand
                    total_served += agent.available_power


        return max(0, total_demand - total_served)


    def calculate_total_power_demand(self):
        power_resource = set()
        total_demand  = 0

        for agent in self.all_agents.values():
            if isinstance(agent, ConsumePower) and agent.power_demand > 0:
                if agent.resource not in power_resource:
                    power_resource.add(agent.resource)
                    total_demand += agent.power_demand
        return total_demand

    def calculate_unserved_water_demand(self) -> float:
        """Today’s demand minus what the consumer actually received."""
        total_demand  = 0.0
        total_served  = 0.0
        for a in self.all_agents.values():
            if isinstance(a, ConsumeWater):
                total_demand += a.water_demand
                total_served += a.available_water     # water actually delivered
        return max(0.0, total_demand - total_served)

    def calculate_total_water_demand(self) -> float:
        """Sum today’s *actual* demand of every water consumer."""
        return sum(
            a.water_demand
            for a in self.all_agents.values()
            if isinstance(a, ConsumeWater)
        )


    def initialize_global_vehicles(self):
        if not hasattr(self, "global_vehicle_count"):
            raise ValueError("Global vehicle count must be set before initialization.")

        if not self.vehicles_initialized:
            # Identify all GenerateVehicle agents
            agent_list = [agent for agent in self.schedule.agents if isinstance(agent, GenerateVehicle)]
            if len(agent_list) == 0:
                raise ValueError("No GenerateVehicle agents found.")

            # Distribute vehicles using a multinomial distribution
            vehicle_distribution = np.random.multinomial(self.global_vehicle_count, np.ones(len(agent_list)) / len(agent_list))
            print("vehicle_distribution",vehicle_distribution)
            for agent, count in zip(agent_list, vehicle_distribution):
                self.node_vehicle_queues[agent.custom_id] = count
                # Assign the available vehicles to each GenerateVehicle agent
                agent.available_vehicles = count  # Set available vehicles for GenerateVehicle


            # Print the available vehicles for all ConsumeVehicle and GenerateVehicle agents
            for agent in self.schedule.agents:
                if isinstance(agent, ConsumeVehicle) or isinstance(agent, GenerateVehicle):
                    print(f"Agent {agent.custom_id} ({type(agent).__name__}): Available Vehicles = {agent.available_vehicles}")

            count = 0
            for agent in self.schedule.agents:
                if isinstance(agent, DirectTraffic) or isinstance(agent, TransportVehicle):
                    count += 1
                    print(f"OtherAgent {agent.custom_id} ({type(agent).__name__}):")
            print("count", count)

            dup_keys = [k for k in self.node_vehicle_queues
            if isinstance(self.all_agents[k], ConsumeVehicle)]
            assert not dup_keys, f"Still found consumer IDs in node_vehicle_queues: {dup_keys}"

            self.vehicles_initialized = True  # Flag that vehicle initialization is complete

    def _toggle_task_for_resource(self, resource: str, open_task: bool) -> None:
        """
        Find the RepairTask agent whose .resource matches `resource`
        and flip its .operational flag.
          open_task = True   → task becomes red  (operational = False)
          open_task = False  → task becomes green (operational = True)
        """
        for agent in self.all_agents.values():
            if isinstance(agent, RepairTask) and agent.resource == resource:
                agent.operational = not open_task
                break

    # ─── NetworkModel (add / replace) ───────────────────────────────────────
    def build_repair_subgraph(self, target_id: str) -> nx.DiGraph:
        """
        Return the drivable-for-this-job sub-graph.

        • edges with d['restricted'] == True are always skipped
        • edges with d['repair_only'] == True are kept **only** when the
          edge touches the asset being repaired (target_id)
        • every retained edge has a 'length' attribute (Euclidean metres)
        """
        keep = []
        for u, v, d in self.graph.edges(data=True):
            if d.get("restricted", False):
                continue                     # permanently off-limits
            if d.get("repair_only", False) and target_id not in (u, v):
                continue                     # open only for its own asset
            if "length" not in d:            # lazy distance if missing
                x1, y1 = map(float, self.graph.nodes[u]["location"].split(","))
                x2, y2 = map(float, self.graph.nodes[v]["location"].split(","))
                d["length"] = ((x1-x2)**2 + (y1-y2)**2) ** 0.5
            keep.append((u, v))
        return nx.edge_subgraph(self.graph, keep).copy()

    def _unblock_task_spur(self, resource_id: str) -> None:
        """Let crews drive on the repair-only road that reaches this task."""
        # find the task
        task_id = next(
            n for n, ag in self.all_agents.items()
            if isinstance(ag, RepairTask) and ag.resource == resource_id
        )
        # clear the 'blocked' flag on every incident road edge
        for u, v, data in self.graph.edges(task_id, data=True):
            if data.get("repair_only", False):
                data["restricted"] = False

    def _close_downstream_links(self, failed_agent) -> None:
        """
        One-shot helper that is called *immediately after* `failed_agent`
        changes its physical_status to 'failed'.

        ▸ For **power**  : set .switch / .line_open = False on every directly
                           downstream line or transformer.
        ▸ For **vehicle**: set .road_open / .blocked  = False on every directly
                           downstream road element.
        ▸ For **water**  : do nothing – water pipes/valves already stop flowing
                           on their own when the upstream path breaks.

        Only the *first hop* is touched.  Deeper cascades are left to the
        propagate_* helpers implemented by the edge-agents themselves.
        """

        # What layer does this asset belong to?
        res_type = getattr(failed_agent, "resource", None)
        if res_type is None:
            return  # unknown resource – nothing we can do

        # Water layer: let the valve logic deal with it
        if res_type == "water":
            return

        # Central lookup: resource → list of flow-control attributes to switch off
        # SHUTDOWN = {
        #     "power":   ["switch", "line_open"],   # PowerLine, Transformer, Switch …
        #     "vehicle": ["road_open", "blocked"],  # RoadLink, Intersection …
        #     # add further layers here if you need them later
        # }
        attrs = SHUTDOWN.get(res_type, [])
        if not attrs:
            return

        # Visit every *outgoing* edge of the failed asset
        for _, succ in self.graph.out_edges(failed_agent.custom_id):
            edge_agent = self.all_agents.get(succ)
            if edge_agent is None:
                continue

            # 1) simple flag flip
            for attr in attrs:
                if hasattr(edge_agent, attr):
                    setattr(edge_agent, attr, False)

            # 2) let the edge-agent propagate the outage further if it knows how
            if hasattr(edge_agent, "propagate_switch_off"):
                edge_agent.propagate_switch_off(edge_agent.custom_id)
            if hasattr(edge_agent, "propagate_valve_close") and res_type == "water":
                # kept for completeness even though we early-returned for water
                edge_agent.propagate_valve_close(edge_agent.custom_id)

# # ── CONFIG ─────────────────────────────────────────────────────────
# ALLOCATION_METHOD = "proportional"     # "proportional" | "greedy" | "priority"

# # Only used when ALLOCATION_METHOD == "priority"
# PRIORITY_RULE = "weighted"             # "svs" | "criticality" | "weighted"
# ALPHA, BETA   = 0.6, 0.4               # weights for the weighted rule

def priority_score(agent, rule=None, alpha=None, beta=None):
    """Return a scalar score used to rank downstream water agents."""
    rule  = rule  or PRIORITY_RULE_WATER
    alpha = alpha if alpha is not None else ALPHA_WATER
    beta  = beta  if beta is not None else BETA_WATER

    svs  = getattr(agent, "SVS", 0.0)
    crit = getattr(agent, "criticality", 0.0)

    if rule == "svs":          return svs
    if rule == "criticality":  return crit
    if rule == "weighted":     return alpha * svs + beta * crit
    raise ValueError(
        "PRIORITY_RULE_WATER must be 'svs', 'criticality', or 'weighted'"
    )


def run_single(
    seed: SEED,
    scenario_id: SCENARIO,
    policy: str = REPAIR_POLICY,
    noise: float = NOISE,
    stochastic_demand: bool = STOCHASTIC_DEMAND,
    failure_file: pathlib.Path = pathlib.Path(FAILURE_SCENARIOS),
    log_dir: pathlib.Path = pathlib.Path(LOG_DIR),
    max_time: int = MAX_TIME,
    hard_limit: int = HARD_LIMIT,
) -> Dict:
    """Execute one simulation run and return a dict with run‑level metrics.

    All default values are now sourced from *simulation_params.json* via
    ``config_loader``. Passing an argument explicitly overrides the global
    constant for that particular run.
    """

    # ------------------------------------------------------------------
    # 0. RNG reproducibility ✨
    # ------------------------------------------------------------------
    random.seed(seed)
    np.random.seed(seed)

    log_dir.mkdir(parents=True, exist_ok=True)
    log_file_path = log_dir / f"{scenario_id}.txt"

    with open(log_file_path, "w") as log_file, contextlib.redirect_stdout(log_file):
        # ------------------------------------------------------------------
        # 1.  Build & run the model
        # ------------------------------------------------------------------
        model = NetworkModel(
            NETWORK_GRAPHML,
            **apply_to_model_kwargs()
        )

        event_manager = EventManager()
        event_manager.load_failure_events_from_config(failure_file)

        while model.schedule.time < hard_limit and (
            model.schedule.time < max_time
            or model.repair_manager.failed_agents
            or any(crew.state == "repairing" for crew in model.repair_crews)
        ):
            print(f"\n--- 🕒 Time Step {model.schedule.time} ---")
            event_manager.check_and_trigger_events(model, model.schedule.time)
            model.step()

            # quick console metrics (kept for transparency)
            failed_components      = model.get_failed_components_count()
            unserved_power_demand  = model.calculate_unserved_power_demand()
            total_power_demand     = model.calculate_total_power_demand()
            unserved_water_demand  = model.calculate_unserved_water_demand()
            total_water_demand     = model.calculate_total_water_demand()

            print(
                f"Failed Components: {failed_components}\n"
                f"Unserved Power Demand: {unserved_power_demand:.1f} "
                f"({unserved_power_demand / total_power_demand:6.2%})\n"
                f"Unserved Water Demand: {unserved_water_demand:.1f} "
                f"({unserved_water_demand / total_water_demand:6.2%})"
            )

        avg_outage = (
            sum(model.total_outage_times) / len(model.total_outage_times)
            if model.total_outage_times else 0
        )
        print(f"\nAverage Outage Time: {avg_outage}")

        # ------------------------------------------------------------------
        # 2.  Persist run‑level data
        # ------------------------------------------------------------------
        results_dir = pathlib.Path("results/model/")
        results_dir.mkdir(parents=True, exist_ok=True)

        model_path = results_dir / f"results_{scenario_id}_model.csv"
        agent_path = results_dir / f"results_{scenario_id}_agents.csv"

        model_df = model.datacollector.get_model_vars_dataframe()
        agent_df = model.datacollector.get_agent_vars_dataframe()

        model_df.to_csv(model_path, index_label="tick")
        agent_df.to_csv(agent_path, index_label="tick")

    # ------------------------------------------------------------------
    # 3.  Return aggregate metrics (for after‑the‑fact summarisation)
    # ------------------------------------------------------------------
    last = model_df.tail(1).squeeze()
    return {
        "scenario": scenario_id.split("__", 1)[0],
        #"run": seed,
        "seed": seed,
        "time_to_recovery": model.schedule.time,
        "AvgServiceScore": last["AvgServiceScore"],
        "UnservedPowerPct": last["UnservedPowerPct"],
        "UnservedWaterPct": last["UnservedWaterPct"],
        "CritWeightedOutage": last["CritWeightedOutage"],
        "CrewIdleRatio": last.get("CrewIdleRatio", float("nan")),
    }

if __name__ == "__main__":
    OUTDIR = pathlib.Path(OUTDIR)               # ensure Path object
    OUTDIR.mkdir(parents=True, exist_ok=True)

    rows = []
    for r in range(N_RUNS):
        seed        = r + SEED
        scenario_id = f"{SCENARIO}__{r:03d}"

        row = run_single(
            seed        = seed,
            scenario_id = scenario_id,
            policy      = REPAIR_POLICY,
            noise       = NOISE,
            max_time    = MAX_TIME,             # ← JSON-driven now
            hard_limit  = HARD_LIMIT,
            log_dir     = LOG_DIR
        )
        rows.append(row)

    # ---------- aggregate the runs ----------------------------------------
    df = pd.DataFrame(rows)
    csv_path = OUTDIR / f"{SCENARIO}_summary.csv"
    df.to_csv(csv_path, index=False)
    print("✓ Monte-Carlo finished →", csv_path)

