"""Trace_New_MESA_HFG – multi-infrastructure network simulation.

All tunable parameters are loaded from a single JSON config file
supplied via load_config() or --config on the CLI.  Import the
module-level constants instead of hard-coding values:

    from habit import ALLOCATION_METHOD, PRIORITY_RULE, ALPHA, BETA, ...

In run_single() you can still override individual knobs by passing
keyword arguments; the constants below are just defaults.

NOTE: if you're reading this and the model is broken, check the graphml first.
spent 3 days on a bug that was just a missing node attribute lol
"""

from __future__ import annotations

# standard library
import contextlib
import difflib
import gc
import inspect
import io
import json
import logging
import math
import pathlib
import pprint
import random
import sys
import warnings
from collections import deque
from copy import deepcopy
from functools import singledispatchmethod
from math import ceil
from pathlib import Path
from typing import Any, Dict

# third-party
import networkx as nx
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

# MESA
import solara
from mesa import Agent, Model
from mesa.datacollection import DataCollector
from mesa.space import NetworkGrid
from mesa.time import BaseScheduler, StagedActivation
from mesa.visualization import SolaraViz, make_plot_measure, make_space_matplotlib

# optional Jupyter magic (only available in IPython environments)
try:
    from IPython.core.magic import register_line_magic
except ImportError:
    pass

warnings.filterwarnings("ignore", category=DeprecationWarning, module="mesa.time")



# =============================================================================
# CONFIG LOADER – load all tunable parameters from a single JSON file
# =============================================================================

# Module-level cache; populated by load_config().
_CFG: Dict[str, Any] = {}

# module-level constants set by load_config() — rest of module uses these
# keeping them here so we dont have to pass cfg around everywhere (learned this the hard way)
# defaults below are just placeholders, dont actually run with these
MAX_TIME: int            = 0
HARD_LIMIT: int          = 0
SEED: int                = 0
NOISE: float             = 0.0
STOCHASTIC_DEMAND: bool  = False
GENERATOR_NOISE: float   = 0.0
STOCHASTIC_SUPPLY: bool  = False
SCENARIO: str            = ""
N_RUNS: int              = 1
PRIORITY_RULE: str       = "weighted"
ALPHA: float             = 0.6
BETA: float              = 0.4
ALLOCATION_METHOD: str   = "proportional"
PRIORITY_RULE_WATER: str = "weighted"
ALPHA_WATER: float       = 0.6
BETA_WATER: float        = 0.4
GLOBAL_VEHICLE_COUNT: int = 0
REPAIR_LAMBDA: float     = 0.1
REPAIR_POLICY: str       = "S1"
REPAIR_CREW_COUNT: int   = 1
ALPHA_SCORE: float       = 0.6
BETA_SCORE: float        = 0.4
NETWORK_GRAPHML: Path    = Path("network.graphml")
FAILURE_SCENARIOS: Path  = Path("failure_events.json")
RESULTS_ROOT: Path       = Path("results")
ALL_PARAMETERS: Dict[str, Any] = {}


#----
# Validation schema: (section, key, expected_type, validator_fn | None)
#----
_SCHEMA: list = [
    ("general",  "max_time",            int,   lambda v: v > 0),
    ("general",  "hard_limit",          int,   lambda v: v > 0),
    ("general",  "seed",                int,   None),
    ("general",  "noise",               float, lambda v: 0.0 <= v <= 1.0),
    ("general",  "stochastic_demand",   bool,  None),
    ("general",  "stochastic_supply",   bool,  None),
    ("general",  "generator_noise",     float, lambda v: 0.0 <= v <= 1.0),
    ("general",  "SCENARIO",            str,   lambda v: len(v) > 0),
    ("general",  "N_RUNS",              int,   lambda v: v >= 1),
    ("power",    "PRIORITY_RULE",       str,   lambda v: v.lower() in {"svs", "criticality", "weighted"}),
    ("power",    "ALPHA",               float, lambda v: 0.0 <= v <= 1.0),
    ("power",    "BETA",                float, lambda v: 0.0 <= v <= 1.0),
    ("water",    "ALLOCATION_METHOD",   str,   lambda v: v.lower() in {"proportional", "greedy", "priority"}),
    ("water",    "PRIORITY_RULE_WATER", str,   lambda v: v.lower() in {"svs", "criticality", "weighted"}),
    ("water",    "ALPHA_WATER",         float, lambda v: 0.0 <= v <= 1.0),
    ("water",    "BETA_WATER",          float, lambda v: 0.0 <= v <= 1.0),
    ("vehicles", "global_vehicle_count",int,   lambda v: v >= 0),
    ("repair",   "REPAIR_LAMBDA",       float, lambda v: v > 0),
    ("repair",   "policy",              str,   lambda v: v in {"S1", "S2", "S3"}),
    ("repair",   "repair_crew_count",   int,   lambda v: v >= 1),
    ("repair",   "ALPHA_SCORE",         float, lambda v: 0.0 <= v <= 1.0),
    ("repair",   "BETA_SCORE",          float, lambda v: 0.0 <= v <= 1.0),
    ("paths",    "network_graphml",     str,   None),
    ("paths",    "failure_scenarios",   str,   None),
    ("paths",    "results_root",         str,   None),
]


def _validate_config(cfg: Dict[str, Any]) -> list:
    """Validate every required field in *cfg* against ``_SCHEMA``.

    Returns a list of human-readable error strings; empty list = all good.
    """
    errors = []
    for section, key, expected_type, validator in _SCHEMA:
        if section not in cfg:
            errors.append(f"Missing section '{section}'")
            continue
        if key not in cfg[section]:
            errors.append(f"Missing key '{section}.{key}'")
            continue

        value = cfg[section][key]

        # JSON has no int/float distinction — coerce unambiguous floats.
        if expected_type is int and isinstance(value, float) and value == int(value):
            value = int(value)
        if not isinstance(value, expected_type):
            errors.append(
                f"'{section}.{key}' must be {expected_type.__name__}, "
                f"got {type(value).__name__} ({value!r})"
            )
            continue

        if validator is not None:
            try:
                ok = validator(value)
            except Exception:
                ok = False
            if not ok:
                errors.append(f"'{section}.{key}' has invalid value {value!r}")

    # Existence checks for input file paths.
    for path_key in ("network_graphml", "failure_scenarios"):
        if "paths" in cfg and path_key in cfg["paths"]:
            p = Path(cfg["paths"][path_key])
            if not p.exists():
                errors.append(f"paths.{path_key} does not exist: {p}")

    return errors


def load_config(
    config_path: str | Path,
    overrides: Dict[str, Any] | None = None,
    strict: bool = True,
) -> Dict[str, Any]:
    """Load (or reload) all simulation parameters from *config_path*.

    Parameters
    ----
    config_path : str | Path
        Path to the JSON config file.  Must be supplied explicitly—
        no hardcoded default.
    overrides : dict | None
        Flat dict of ``"section.key": value`` pairs that shadow JSON values.
        Example: ``{"general.N_RUNS": 5, "repair.policy": "S2"}``
    strict : bool
        If ``True`` (default), raise ``ValueError`` on any validation error.
        set to False if you want to keep running even with bad config (risky)

    Returns
    -
    dict
        The validated config dict (also stored as the global ``_CFG``).
    """
    global _CFG
    global MAX_TIME, HARD_LIMIT, SEED, NOISE, STOCHASTIC_DEMAND, GENERATOR_NOISE, STOCHASTIC_SUPPLY, SCENARIO, N_RUNS
    global PRIORITY_RULE, ALPHA, BETA
    global ALLOCATION_METHOD, PRIORITY_RULE_WATER, ALPHA_WATER, BETA_WATER
    global GLOBAL_VEHICLE_COUNT
    global REPAIR_LAMBDA, REPAIR_POLICY, REPAIR_CREW_COUNT, ALPHA_SCORE, BETA_SCORE
    global NETWORK_GRAPHML, FAILURE_SCENARIOS, RESULTS_ROOT
    global ALL_PARAMETERS

    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Config file not found: {path.resolve()}\n"
            "Pass the path with --config (CLI) or load_config(config_path=...) in code."
        )

    with path.open() as fh:
        cfg: Dict[str, Any] = json.load(fh)

    # Apply CLI / programmatic overrides.
    if overrides:
        for dotted_key, value in overrides.items():
            parts = dotted_key.split(".", 1)
            if len(parts) != 2:
                raise ValueError(
                    f"Override key '{dotted_key}' must be in 'section.key' format"
                )
            section, key = parts
            cfg.setdefault(section, {})[key] = value

    errors = _validate_config(cfg)
    if errors:
        msg = "Config validation failed:\n" + "\n".join(f"  * {e}" for e in errors)
        if strict:
            raise ValueError(msg)
        for e in errors:
            warnings.warn(f"[config] {e}", stacklevel=2)

    # Populate module-level constants.
    _CFG = cfg

    MAX_TIME          = int(_CFG["general"]["max_time"])
    HARD_LIMIT        = int(_CFG["general"]["hard_limit"])
    SEED              = int(_CFG["general"]["seed"])
    NOISE             = float(_CFG["general"]["noise"])
    STOCHASTIC_DEMAND = bool(_CFG["general"]["stochastic_demand"])
    STOCHASTIC_SUPPLY = bool(_CFG["general"].get("stochastic_supply", False))
    GENERATOR_NOISE   = float(_CFG["general"].get("generator_noise",   0.0))
    SCENARIO          = str(_CFG["general"]["SCENARIO"])
    N_RUNS            = int(_CFG["general"]["N_RUNS"])

    PRIORITY_RULE     = str(_CFG["power"]["PRIORITY_RULE"]).lower()
    ALPHA             = float(_CFG["power"]["ALPHA"])
    BETA              = float(_CFG["power"]["BETA"])

    ALLOCATION_METHOD   = str(_CFG["water"]["ALLOCATION_METHOD"]).lower()
    PRIORITY_RULE_WATER = str(_CFG["water"]["PRIORITY_RULE_WATER"]).lower()
    ALPHA_WATER         = float(_CFG["water"]["ALPHA_WATER"])
    BETA_WATER          = float(_CFG["water"]["BETA_WATER"])

    GLOBAL_VEHICLE_COUNT = int(_CFG["vehicles"]["global_vehicle_count"])

    REPAIR_LAMBDA     = float(_CFG["repair"]["REPAIR_LAMBDA"])
    REPAIR_POLICY     = str(_CFG["repair"]["policy"])
    REPAIR_CREW_COUNT = int(_CFG["repair"]["repair_crew_count"])
    ALPHA_SCORE       = float(_CFG["repair"]["ALPHA_SCORE"])
    BETA_SCORE        = float(_CFG["repair"]["BETA_SCORE"])

    NETWORK_GRAPHML   = Path(_CFG["paths"]["network_graphml"])
    FAILURE_SCENARIOS = Path(_CFG["paths"]["failure_scenarios"])
    RESULTS_ROOT      = Path(_CFG["paths"]["results_root"])

    ALL_PARAMETERS    = _CFG

    # Base results root is created here; scenario subfolders are created in run_single().
    # (exist_ok=True so rerunning doesnt crash if the folder already exists)
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)

    return _CFG


def apply_to_model_kwargs(**overrides) -> Dict[str, Any]:
    """Return a kwargs-dict ready for ``NetworkModel(**...)``.

    Centralises the mapping from config constants to constructor kwargs.
    Any keyword argument passed here overrides the corresponding global.
    """
    kw = dict(
        stochastic_demand=STOCHASTIC_DEMAND,
        noise=NOISE,
        stochastic_supply=STOCHASTIC_SUPPLY,
        generator_noise=GENERATOR_NOISE,
        priority_policy=REPAIR_POLICY,
    )
    kw.update(overrides)
    return kw


# ---- pretty logger -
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
# flags for debug output:
DEBUG_STAGE   = True   # log once in every stage method
DEBUG_SNAPSHOT = False  # log once at end-of-tick
# flip either flag when you want to zoom in / out
# set both to False before submitting runs (slows things down a lot)
#---



def dbg(msg):                      # compact debug print
    print("[DEBUG]", msg)




class InfraDebug:
    _tickstamp = -1                  # end-of-tick snapshot marker

    # helper for neat fixed-width columns
    def _fmt(self, v):
        if isinstance(v, bool):  return "ON " if v else "OFF"
        if v is None:            return "--- "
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
        """Load failure and capacity-change events from a configuration file.

        Supported event types
        ---
        ``"failure"`` (default)
            Mark the listed agents as physically failed and dispatch repair crews.

        ``"capacity_reduction"``
            Reduce a generator's output capacity to ``reduced_capacity`` without
            marking it as failed.  The generator stays operational — it just
            produces less power.  No repair crew is dispatched.

        ``"capacity_restore"``
            Restore a generator's capacity.  If ``restore_capacity`` is given,
            that value is used; otherwise the generator's original
            ``nominal_capacity`` (read from the GraphML) is restored.
        """
        with open(config_file, 'r') as f:
            config_data = json.load(f)

        for event in config_data["failure_events"]:
            time_step  = event["time_step"]
            resources  = event["agents"]
            event_type = event.get("type", "failure")

            print(f"[DEBUG] scheduling '{event_type}' for {resources} at t={time_step}")

            # FAILURE
            if event_type == "failure":

                def failure_event_action(model, resource_ids=resources):
                    for resource in resource_ids:
                        func_agent = model.assets_by_resource.get(resource)
                        task_agent = model.tasks_by_resource.get(resource)
                        if func_agent is None or task_agent is None:
                            print(f"[failure_event_action] Resource '{resource}' not found.")
                            continue
                        func_agent.physical_status = "failed"
                        func_agent.operational     = False
                        print(f"[DEBUG]   {resource} set to FAILED, task {task_agent.custom_id} opened")
                        model._close_downstream_links(func_agent)
                        task_agent.operational = False
                        model._unblock_task_spur(resource)
                        model.repair_manager.register_failure(task_agent)
                        print(f"[failure_event_action] {resource} failed; "
                              f"{task_agent.custom_id} dispatched.")

                self.add_event(Event(time_step, failure_event_action,
                                     f"Failure of {resources}"))

            # CAPACITY REDUCTION
            elif event_type == "capacity_reduction":
                reduced_capacity = event.get("reduced_capacity")
                if reduced_capacity is None:
                    raise ValueError(
                        f"Event at t={time_step} is type 'capacity_reduction' "
                        "but is missing the 'reduced_capacity' field."
                    )

                def capacity_reduction_action(
                    model,
                    resource_ids=resources,
                    new_cap=float(reduced_capacity),
                ):
                    for resource in resource_ids:
                        agent = model.assets_by_resource.get(resource)
                        if agent is None:
                            print(f"[capacity_reduction] Resource '{resource}' not found.")
                            continue
                        if not isinstance(agent, GeneratePower):
                            print(f"[capacity_reduction] '{resource}' is not a "
                                  "GeneratePower agent — skipping.")
                            continue
                        agent.power_capacity = new_cap
                        print(f"[capacity_reduction] {resource} capacity reduced "
                              f"to {new_cap} (was {agent.nominal_capacity})")

                self.add_event(Event(time_step, capacity_reduction_action,
                                     f"Capacity reduction of {resources} to {reduced_capacity}"))

            # CAPACITY RESTORE
            elif event_type == "capacity_restore":
                restore_capacity = event.get("restore_capacity")

                def capacity_restore_action(
                    model,
                    resource_ids=resources,
                    override_cap=float(restore_capacity) if restore_capacity is not None else None,
                ):
                    for resource in resource_ids:
                        agent = model.assets_by_resource.get(resource)
                        if agent is None:
                            print(f"[capacity_restore] Resource '{resource}' not found.")
                            continue
                        if not isinstance(agent, GeneratePower):
                            print(f"[capacity_restore] '{resource}' is not a "
                                  "GeneratePower agent — skipping.")
                            continue
                        target = override_cap if override_cap is not None else agent.nominal_capacity
                        agent.power_capacity = target
                        print(f"[capacity_restore] {resource} capacity restored to {target}")

                self.add_event(Event(time_step, capacity_restore_action,
                                     f"Capacity restore of {resources}"))

            else:
                raise ValueError(
                    f"Unknown event type '{event_type}' at t={time_step}. "
                    "Valid types: 'failure', 'capacity_reduction', 'capacity_restore'."
                )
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
                # ...it breaks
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

    def is_under_stress(self): #TODO - never got around to implementing this properly
        # placeholder - would check load level, upstream failures, etc.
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
        # ^ keeping this for now, might bring it back for outage tracking



    def has_power_supply(self):
        # generators and WaterTreatmentPlant are self-supplied (no upstream needed)
        # note: typo "WatertTreatmentPlant" in original graphml attr name, kept for consistency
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

#REPAIR_LAMBDA = 0.1  # moved to config, keeping this here just in case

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
        print(f" {self.custom_id} -> {task_agent.custom_id} "
              f"(travel={travel_ticks}, repair={repair_ticks})")

    #-
    def complete_repair(self):
        """
        Crew has spent the required time at current_target -> restore the asset and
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

        # weighted-outage bookkeeping (unchanged)
        if asset:
            hrs = getattr(asset, "outage_duration", 0)
            if getattr(asset, "criticality", None) is not None:
                self.model.metrics["crit_weighted_outage"] += asset.criticality * hrs
            if getattr(asset, "svs", None) is not None:
                self.model.metrics["svs_weighted_outage"] += asset.svs * hrs
            asset.outage_duration = 0

        # Mark the RepairTask node “done” and close its spur-road
        task.operational = True
        self.model._toggle_task_for_resource(task.resource, open_task=False)

        print(f"[done] {self.custom_id} repaired {task.custom_id}")

        #  Remove bookkeeping from RepairManager
        self.model.repair_manager.failed_agents.discard(task)
        self.model.repair_manager.under_repair.pop(task.custom_id, None)

        # reopen any switches that were forced off earlier
        #     We stored them all in model.temporarily_closed_switches.  Now flip them back ON.
        for switch_node in list(self.model.temporarily_closed_switches):
            switch_node.switch = True
            # (optional) if a TransportPower subclass needs to recalc, call ._auto_log() here:
            switch_node._auto_log()
            # remove from the global set so we don’t re-open it again on the next repair
            self.model.temporarily_closed_switches.discard(switch_node)

        # Finish resetting this crew
        self.state = "idle"
        self.current_target = None

        print(f"[step {self.model.schedule.time}] "
              f"{asset.custom_id if asset else task.resource} repaired")


    def repair(self):                    # Just added
        # --- run at most once per global tick --
        # (had a bug where crews were being called multiple times per step, this fixes it)
        tick = self.model.schedule.time
        if getattr(self, "_last_tick", -1) == tick:
            return                       # already done this tick
        self._last_tick = tick

        # Only the first crew actually calls the manager to avoid duplicates
        if self.custom_id == self.model.repair_crews[0].custom_id:
            self.model.repair_manager.update_repairs()
            self.model.repair_manager.assign_repairs()

        # travel phase
        if self.state == "travel":
            self.travel_left -= 1
            # add 1 tick of travel for this crew
            self.model.metrics["crew_travel_ticks"] += 1

            print(f"{self.custom_id} travelling {self.travel_left} tick(s) left")
            if self.travel_left == 0:
                self.state = "repairing"
                print(f"{self.custom_id} arrived at {self.current_target.custom_id}")
            return                          # done for this tick

        # on-site repair phase
        if self.state == "repairing":
            self.repair_left -= 1
            print(f"{self.custom_id} repairing ... {self.repair_left} tick(s) left")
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

    # RepairManager helpers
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



    # --- priority selector 
    def _priority_key(self, agent):
        """
        Build the tuple Python’s default sort (ascending) will use.
        Smaller numbers -> higher priority.

        note: took a while to get the sign conventions right here—
        negating svs/crit so ascending sort gives highest priority first
        """

        #-
        # 1) Pull the raw attributes, substituting safe defaults if missing
        #-
        svs   = getattr(agent, "svs",          0)              # 0 = no vulnerability
        crit  = getattr(agent, "criticality",  0)              # 0 = non-critical
        depth = self._dependency_depth(agent)  or float("inf") # deeper = worse
        dist  = self.closest_residential_distance(agent) or float("inf")
        print(f"[REPAIR KEY] {agent.custom_id[:50]:<50}  "
              f"SVS={svs}  Crit={crit}  policy={self.policy}")

        #  NOTE on signs:
        #  • We return  *negative* SVS / Criticality when we want
        #    “high score => higher priority”, because Python sorts ascending.
        #  • Depth and distance we leave positive, because shallower / nearer
        #    really is a smaller number.

        #-
        # 2) Assemble the key according to the chosen policy
        #-
        if self.policy == "S1":                       # === SVS first =========
            # priority = (high SVS) -> (shallow depth) -> (short distance) -> (criticality)
            return (-svs, -crit, depth, dist)

        elif self.policy == "S2":                     # === Criticality first ==
            # priority = (high criticality) -> (high SVS) -> (shallow / near)
            return (-crit, -svs, depth, dist)

        elif self.policy == "S3":                     # === Weighted blend =====
            alpha = getattr(self, "ALPHA_SCORE", 0.6)    # fallback defaults
            beta  = getattr(self, "BETA_SCORE",  0.4)
            blended = alpha * svs + beta * crit          # higher = better
            return (-blended, depth, dist, -crit, -svs)

        #-
        # 3) Anything else is a mis-configuration
        #-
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


    # RepairManager (replace helper)
    def _closest_depot(self, target_id: str) -> tuple[str | None, float]:
        best_d, best_dep = float("inf"), None
        for depot in self.model.depots:                          # residential buildings
            roads = self.model.build_repair_subgraph(target_id)  # new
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

        dbg(f"idle_crews   -> {[c.custom_id for c in idle_crews]}")
        dbg(f"candidates   -> {[t.custom_id for t in candidates]}")


        if not idle_crews or not candidates:
            dbg("early return — nothing to assign")
            return

        sorted_agents = sorted(candidates,key=self._priority_key,)#reverse=True -- dont uncomment, signs are flipped in key



        for crew in idle_crews:
            if not sorted_agents:
                break
            target = sorted_agents.pop(0)
            # road_sub = self.model.crew_subgraph()
            # distance  = nx.shortest_path_length(road_sub, source=depot_id,target=target.custom_id,weight="length")
            # _closest_depot already uses build_repair_subgraph, which:
            #   • excludes blocked/restricted edges
            #   • only opens repair_only spur roads for the specific target asset
            #   • uses Euclidean length weighting (not raw hop count)
            # So distance is the correct weighted travel distance — no recomputation needed.
            depot_id, distance = self._closest_depot(target.custom_id)

            if depot_id is None:
                # No reachable path exists (all routes blocked) — skip this target
                dbg(f"No path to {target.custom_id} — skipping")
                continue

            dbg(f"{crew.custom_id} -> {target.custom_id}  (dist={distance:.1f} m)")
            print(f"[DEBUG]   {crew.custom_id} -> {target.custom_id} "
                  f"(depot={depot_id}, dist={distance:.1f} m)")

            # Convert Euclidean distance to travel ticks using the repair subgraph
            # EDGES_PER_TICK controls crew speed (1 = one graph edge per tick)
            EDGES_PER_TICK = 1
            road_sub     = self.model.build_repair_subgraph(target.custom_id)
            try:
                hop_count = nx.shortest_path_length(road_sub, depot_id, target.custom_id)
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                hop_count = max(1, int(distance))   # fallback: use distance if hops unavailable
            travel_ticks  = max(1, ceil(hop_count / EDGES_PER_TICK))

            draw         = np.random.exponential(scale=1 / REPAIR_LAMBDA)
            repair_ticks = max(1, ceil(draw))
            crew.assign_repair(target, travel_ticks, repair_ticks)

            self.under_repair[target.custom_id] = crew
            self.repair_log.append({
                "time_assigned"  : self.model.schedule.time,
                "agent_id"       : target.custom_id,
                "crew_id"        : crew.custom_id,
                "travel_ticks"   : travel_ticks,
                "repair_ticks"   : repair_ticks,
                "priority_score" : getattr(target, "svs", None)
                                   or getattr(target, "criticality", None),
                "distance_m"     : round(distance, 1),   # renamed: was hop count, now metres
                "hop_count"      : hop_count,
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

class GeneratePower(InfraDebug,FunctionalityAgent):
    def __init__(self, model, properties):
        super().__init__(model, properties)
        self.custom_id = properties["node_id"]
        # Read full capacity from the GraphML node attribute.
        # Raise clearly if the attribute is missing so misconfigured networks
        # are caught at startup rather than silently producing zero output.
        raw_cap = properties.get("Power_Capacity")
        if raw_cap is None:
            # this error bit us early on -- make sure your graphml has Power_Capacity on every generator node
            raise ValueError(
                f"GeneratePower node '{self.custom_id}' is missing the "
                "'Power_Capacity' attribute in the GraphML file."
            )
        self.power_capacity      = float(raw_cap)
        self.nominal_capacity    = self.power_capacity   # remember the original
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
        # A. machine is broken
        if not self.operational:
            self.power_output    = 0
            self.outage_duration += 1
            return               # nothing else to do this tick

        # B. machine is healthy
        if self.model.stochastic_supply and self.model.generator_noise > 0:
            sigma = self.model.generator_noise * self.power_capacity
            self.power_output = max(0.0, random.gauss(self.power_capacity, sigma))
        else:
            self.power_output = self.power_capacity

        if self.power_output == 0:
            # physically intact BUT supplying nothing  -> count as outage
            self.outage_duration += 1
        else:
            # delivering power normally  -> reset clock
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

class DistributePower(InfraDebug,FunctionalityAgent):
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
    _POWER_FUNCS = {
        'GeneratePower', 'DistributePower', 'TransportPower', 'PassPower', 'ConsumePower'
    }

    def get_max_consumer_metrics(self, start_node, metrics):
        """
        Walks downstream from start_node (BFS), following ONLY power
        infrastructure edges, and returns the MAXIMUM metric value found
        across ALL reachable Consumer nodes.  Returns None if none found.
        Restricting to power edges prevents the BFS from crossing into
        vehicle/road/water links that connect buildings across communities.
        """
        queue = deque([start_node])
        visited = set()
        best = None
        while queue:
            current_node = queue.popleft()
            if current_node in visited:
                continue
            visited.add(current_node)
            if self.model.graph.nodes[current_node].get('type') == 'Consumer':
                val = self.model.graph.nodes[current_node].get(metrics)
                if val is not None:
                    val = float(val)
                    best = val if best is None else max(best, val)
                # do NOT return — continue BFS to find all consumers
            for _, neighbor in self.model.graph.out_edges(current_node):
                if self.model.graph.nodes[neighbor].get('Functionality') in self._POWER_FUNCS:
                    queue.append(neighbor)
        return best

    def get_priority(self, downstream_ids, rule=None):
        """
        Returns downstream_ids ordered from highest- to lowest-priority.
        Scores are taken from the MAXIMUM metric value across all downstream
        Consumer nodes reachable via power edges, so that intermediate
        powerlines/switches inherit the highest SVS/Criticality of any
        community they serve.
        """
        if rule is None:
            rule = PRIORITY_RULE.lower()

        def score(ag):
            # Aggregate max across all reachable consumers
            svs  = self.get_max_consumer_metrics(ag.custom_id, "SVS")  or 0.0
            crit = self.get_max_consumer_metrics(ag.custom_id, "Criticality") or 0.0
            if rule == "svs":
                return (svs, crit)          # tie-break: equal SVS -> higher crit first
            elif rule == "criticality":
                return (crit, svs)          # tie-break: equal criticality -> higher SVS first
            else:                           # "weighted"
                return (ALPHA * svs + BETA * crit, svs)   # tie-break on raw SVS

        downstream_objs = [self.model.all_agents[i] for i in downstream_ids]
        return [a.custom_id for a in sorted(downstream_objs, key=score, reverse=True)]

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


        # -- DistributePower
    def load_shedding(self, downstream_agents, rule=None):
        """
        Allocate self.power_capacity among *direct* downstream_agents.
        No recursion: each child will run its own load_shedding()
        later when the scheduler reaches it.
        """
        if rule is None:
            rule = PRIORITY_RULE
        if not self.switch:                       # line open -> nothing to shed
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

        # 3) stop here = NO recursive call


    def propagate_switch_off(self, agent_id, visited=None):
        if visited is None:
            visited = set()
        if agent_id in visited:
            return
        visited.add(agent_id)

        agent = self.model.all_agents.get(agent_id)
        if not agent or not agent.operational:
            return

        #  check if at least one upstream supplier is still powered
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

class TransportPower(InfraDebug,FunctionalityAgent):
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
        Returns downstream_ids ordered from highest- to lowest-priority.
        Scores are taken from the MAXIMUM metric value across all downstream
        Consumer nodes reachable via power edges, so that intermediate
        powerlines/switches inherit the highest SVS/Criticality of any
        community they serve.
        """
        if rule is None:
            rule = PRIORITY_RULE.lower()

        def score(ag):
            svs  = self.get_max_consumer_metrics(ag.custom_id, "SVS") or 0.0
            crit = self.get_max_consumer_metrics(ag.custom_id, "Criticality") or 0.0
            if rule == "svs":
                return (svs, crit)          # tie-break: equal SVS -> higher crit first
            elif rule == "criticality":
                return (crit, svs)          # tie-break: equal criticality -> higher SVS first
            else:                           # "weighted"
                return (ALPHA * svs + BETA * crit, svs)   # tie-break on raw SVS

        downstream_objs = [self.model.all_agents[i] for i in downstream_ids]
        return [a.custom_id for a in sorted(downstream_objs, key=score, reverse=True)]


    _POWER_FUNCS = {
        'GeneratePower', 'DistributePower', 'TransportPower', 'PassPower', 'ConsumePower'
    }

    def get_max_consumer_metrics(self, start_node, metrics):
        """
        Walks downstream from start_node (BFS), following ONLY power
        infrastructure edges, and returns the MAXIMUM metric value found
        across ALL reachable Consumer nodes.  Returns None if none found.
        """
        queue = deque([start_node])
        visited = set()
        best = None
        while queue:
            current_node = queue.popleft()
            if current_node in visited:
                continue
            visited.add(current_node)
            if self.model.graph.nodes[current_node].get('type') == 'Consumer':
                val = self.model.graph.nodes[current_node].get(metrics)
                if val is not None:
                    val = float(val)
                    best = val if best is None else max(best, val)
                # do NOT return — continue BFS to find all consumers
            for _, neighbor in self.model.graph.out_edges(current_node):
                if self.model.graph.nodes[neighbor].get('Functionality') in self._POWER_FUNCS:
                    queue.append(neighbor)
        return best


    def is_under_stress(self):
        # Check if power flow exceeds capacity
        if self.operational and self.power_outflow > self.power_capacity:
            return True
        return False


    def transport(self):
        # per-tick guard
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
        if cap in (None, math.inf):                             # 0 or None => unlimited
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
        # outage clock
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

    # -- TransportPower
    def load_shedding(self, downstream_agents, rule=None):
        """
        Same idea as above: allocate once to each direct child,
        let them shed in their own tick.
        """
        if rule is None:
            rule = PRIORITY_RULE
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

            #  no recursive dest.load_shedding() call


        # def propagate_switch_off(self, agent_id):
        #     # Recursively turn off agent and all downstream agents
        #     self.model.all_agents[agent_id].switch = False
        #     self.model.all_agents[agent_id].power_capacity = 0
        #     for _, dest in self.model.graph.out_edges(agent_id):
        #         self.propagate_switch_off(dest)

    def propagate_switch_off(self, agent_id, visited=None):
        if visited is None:
            visited = set()
        if agent_id in visited:
            return
        visited.add(agent_id)

        agent = self.model.all_agents.get(agent_id)
        if not agent or not agent.operational:
            return

        #  check if at least one upstream supplier is still powered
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

# ---
#  PASS-THROUGH NODES
#      • PassPower: passes power
#      • PassWater : passes water
# ---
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

        # 1) How much power arrived from upstream?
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

        # 2) What do the children need?
        downstream_ids = [
            d for _, d in self.model.graph.out_edges(self.custom_id)
            if self.model.all_agents[d].operational
        ]
        total_demand = sum(
            self.model.all_agents[d].collect_power_demand()
            for d in downstream_ids
        )

        # 3) Allocate
        if total_demand <= self.power_capacity:
            # Enough to satisfy all demands—give each child exactly its demand:
            for d in downstream_ids:
                child = self.model.all_agents[d]
                child.power_capacity = child.power_demand
                child.switch = (child.power_demand > 0)
        else:
            # Shortage—let the normal load-shedding logic (TransportPower) apply:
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

class TreatWater(InfraDebug,FunctionalityAgent):
    def __init__(self, model, properties):
        super().__init__(model, properties)
        self.custom_id = properties["node_id"]
        # production_capacity and storage_capacity intentionally kept at 2500/1000
        # (below GraphML values of 4000/2000) to match paper scenario sizing
        self.production_capacity = 2500
        self.storage_capacity    = 1000
        # Initial fill = 50% of storage so startup level scales with storage size
        self.water_level = 0.5 * self.storage_capacity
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
        delivered_any = False              

        # physical fault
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



        # pull power from upstream ConsumePower agents
        upstream_edges = self.model.graph.in_edges(self.custom_id)
        upstream_pwr   = [self.model.all_agents[e[0]]
                          for e in upstream_edges
                          if isinstance(self.model.all_agents[e[0]], ConsumePower)]
        self.available_power = sum(ag.available_power
                                   for ag in upstream_pwr if ag.operational)

        if self.available_power == 0:
            print(f"{self.custom_id} has no power and cannot operate.")
            self.outage_duration += 1        #  outage tick
            return

        # find operational pipelines with demand > 0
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
                    delivered_any = True     #  flip flag
                p.receive_water(share)
                print(f"{self.custom_id} allocated {share} units to '{p.custom_id}'.")
                self.water_level -= share

        print(f"{self.custom_id} distributed {water_to_distribute} units of water. "
              f"Remaining water level: {self.water_level}")

        # refill storage (production)
        space              = self.storage_capacity - self.water_level
        produced           = min(self.production_capacity, space)
        self.water_level  += produced
        print(f"{self.custom_id} produced {produced} units of treated water. "
              f"New water level: {self.water_level}")

        # outage-duration update  (ONE place only)
        if delivered_any:
            self.outage_duration = 0
        else:
            self.outage_duration += 1

        # housekeeping
        self.available_power = 0
        self._auto_log()

class TransportWater(InfraDebug,FunctionalityAgent):
    def __init__(self, model, properties):
        super().__init__(model, properties)
        self.custom_id = properties["node_id"]
        # design-time capacity
        self.capacity = properties.get("Pipeline_Capacity", 200)

        # design-time valve flag  ("closed" => start shut)
        self.pipeline_closed = properties.get("pipeline_status", "open") == "closed"

        # run-time valve state (True = water can flow)
        self.valve_open = not self.pipeline_closed         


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



    #---
    # helper to toggle the valve at run-time (operator / repair crew)
    #---
    def toggle_valve(self, open_it: bool = True):
        self.valve_open = open_it
        # if we just closed the valve, zero out demand
        if not open_it:
            self.water_demand = 0


    #---
    def receive_water(self, amount):
        # valve shut or pipe failed => no water enters
        if not self.operational or not self.valve_open:
            self.incoming_water = 0
            return 0
        self.incoming_water = min(amount, self.capacity)
        return self.incoming_water



    # ---
    #  TransportWater.transport_w   (full method, outages included)
    # ---
    def transport_w(self):
        """
        One-tick water-movement routine.
        • Delivers self.incoming_water to downstream agents
          according to ALLOCATION_METHOD.
        • Updates self.outage_duration:
            +1  -> no water delivered this tick
            0   -> reset whenever at least one downstream agent received water
        """
        # guard 0: has this pipe already run in the current tick?
        tick = self.model.schedule.time
        if self._last_transport_tick == tick:        #  already did the work
            return
        self._last_transport_tick = tick
        # initialise helper flag
        delivered_any = False            # flips to True once something is delivered

        # guard A: pipe failed or valve closed
        if not self.operational or not self.valve_open:
            state = "CLOSED" if self.valve_open is False else "not operational"
            print(f"Pipeline '{self.custom_id}' is {state}.")
            self.incoming_water  = 0
            self.outage_duration += 1
            return

        # guard B: nothing to send
        if self.incoming_water == 0:
            print(f"Pipeline '{self.custom_id}' has no water to distribute.")
            self.outage_duration += 1
            return

        # build list of healthy downstream agents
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

        # demand picture
        total_demand  = sum(getattr(a, "water_demand", 0) for a in downstream_agents)
        buffer        = self.incoming_water           # local copy

        # case 1: enough to satisfy everyone
        if buffer >= total_demand:
            for a in downstream_agents:
                need       = getattr(a, "water_demand", 0)
                delivered  = a.receive_water(need)
                buffer    -= delivered
                delivered_any = delivered_any or delivered > 0
                print(f"Pipeline '{self.custom_id}' delivered {delivered} (full) to '{a.custom_id}'.")
            # excess (if any) stays in pipe
            self.incoming_water  = buffer

        # case 2: shortage – choose allocation strategy
        else:
            if ALLOCATION_METHOD == "proportional":
                for a in downstream_agents:
                    need       = getattr(a, "water_demand", 0)
                    share      = buffer * need / total_demand if total_demand else 0
                    delivered  = a.receive_water(share)
                    delivered_any = delivered_any or delivered > 0
                    print(f"Pipeline '{self.custom_id}' delivered {delivered} (proportional) to '{a.custom_id}'.")

            elif ALLOCATION_METHOD == "greedy":
                for a in sorted(downstream_agents,
                                key=lambda a: getattr(a, "water_demand", 0),
                                reverse=True):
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

        # outage-duration update (exactly ONE place)
        if delivered_any:
            self.outage_duration = 0
        else:
            self.outage_duration += 1

        self.incoming_water = max(0, self.incoming_water)

        # bookkeeping / debug printout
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

        # -- if THIS pipe can’t pass water -> demand is zero
        if (not self.operational) or (not self.valve_open):
            self.water_demand = 0
            return 0

        # -- collect every *reachable* child 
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

        # -- recurse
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

    #- fixed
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
    #-

    # keep the old hook; just log, do NOT call transport_w() a 2nd time
    # def passwater(self):
    #     self._auto_log()

class PumpWater( InfraDebug,FunctionalityAgent,):
    def __init__(self, model, properties):
        super().__init__(model, properties)
        self.custom_id = properties["node_id"]
        # Read pump throughput capacity from GraphML (Pipeline_Capacity=60 for all pumps)
        self.capacity     = float(properties.get("Pipeline_Capacity", 60))
        self.water_input  = 0
        self.available_power = 0
        loc_str = properties.get("location", "0,0")
        self.location = tuple(map(float, loc_str.split(",")))
        self.repair_crew_assigned = False
        # Initial water_demand matches pump capacity — aggregate_demand() will
        # overwrite this with the real downstream demand after the first tick
        self.water_demand = self.capacity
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
            # -- Clear any leftover water in downstream TransportWater buffers:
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
            self.outage_duration += 1          #  outage tick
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

class StoreWater( InfraDebug,FunctionalityAgent):
    def __init__(self, model, properties):
        super().__init__(model, properties)
        self.custom_id = properties["node_id"]
        # Read tank capacity from GraphML — each tank is different
        # (WaterStorageTank1=1000, WaterStorageTank2=1000, WaterStorageTank3=750)
        self.capacity    = float(properties.get("Storage_Capacity", 1000))
        # Start every tank at 50% full so initial level scales with tank size
        # rather than being a flat number that means different things per tank
        self.water_level = 0.5 * self.capacity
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
        self.water_demand  = self.capacity - self.water_level   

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
        self.water_demand  = self.capacity - self.water_level   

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

        delivered = 0  # track last delivery; 0 if no agents received water
        for agent in downstream_agents:
            if agent.operational and hasattr(agent, 'receive_water'):
                demand = getattr(agent, 'water_demand', 10)
                delivered = self.provide_water(demand)
                agent.receive_water(delivered)
                print(f"{self.custom_id} provided {delivered} units of water to {agent.custom_id}.")
                if self.water_level <= 0:
                    break

        served = delivered > 0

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

class ConsumePower(StochasticDemand,InfraDebug,FunctionalityAgent):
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
        # Guard: only draw a new random demand once per tick.
        # If called multiple times in the same tick (e.g. by DistributePower
        # then PassPower), return the cached value so all upstream nodes see
        # the same demand figure.
        current_tick = self.model.schedule.time
        if not hasattr(self, "_demand_tick") or self._demand_tick != current_tick:
            self.power_demand = self._draw_demand(self.power_nominal_load)
            self._demand_tick = current_tick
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
            #print("Yes--wtm or pump")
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

class ConsumeWater(StochasticDemand,InfraDebug,FunctionalityAgent):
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
        #print("Vehicle_Available", vehicle_available)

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

        # OUTAGE COUNTER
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

# |Transportation Infrastructure |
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
        print(f"Power Efficiency: {power_eff}, Water Efficiency: {water_eff}")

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
        # threshold logic ... sets self.enabled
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

        # --- pull from every upstream road once 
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

            # 1) remove from the road segment
            pred.vehicle_output   -= take
            pred.current_vehicles -= take
            q[pred_id]            = q.get(pred_id, 0) - take   # debit once

            # 2) remember how many we took this tick
            self.received_vehicles += take
            #print(f"pulled {take} from TV {pred_id}")

            if self.received_vehicles >= self.max_intake_per_step:
                break
        

        # --- credit the generator exactly once -
        if self.received_vehicles:
            q[self.generator_id] = q.get(self.generator_id, 0) + self.received_vehicles
            #print(f"   returned {self.received_vehicles} to generator {self.generator_id}")
        #---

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

        # first visit this tick -> only expose what we already hold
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

            #   skip restricted or blocked roads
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

                # keep the global vehicle total balanced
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



    # ---
    # HELPER FUNCTION – does one thing: fill `self.number_in_queue`
    #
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

        # pull from upstream once per tick
        if getattr(self, "_last_tick", -1) != tick:
            self._last_tick = tick
            self._pull_from_upstream()        # <─ moved into its own helper
                                             #     so we can reuse later
        if self.number_in_queue == 0:
            return

        # build candidate list (no U-turn)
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

        # multinomial fan-out respecting routing_capacity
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

# -- graph_scheduler.py ---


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
    """Edges -> Nodes -> Edges inside every SCC; DAG order between SCCs."""
    def __init__(self, model):
        super().__init__(model)

    def step(self):
        G = self.model.graph
        condense = nx.algorithms.components.condensation

        # -- 1  SCC condensation (version-agnostic) 
        sig = inspect.signature(condense)
        if "return_mapping" in sig.parameters:            # NetworkX ≥ 3.0
            C, cmap = condense(G, return_mapping=True)
        elif "mapping" in sig.parameters:                 # NetworkX 2.6-2.8
            C, cmap = condense(G, mapping=True)
        else:                                             # NetworkX ≤ 2.5
            sccs = list(nx.strongly_connected_components(G))
            C    = condense(G, sccs)
            cmap = {v: i for i, comp in enumerate(sccs) for v in comp}

        # -- 2  topological sweep over SCCs -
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



# -- central lookup:   resource-type -> list of fields to flip on failure
SHUTDOWN = {
    "power":   ["switch", "line_open"],    # PowerLine / PassPower
    "water":   ["valve_open", "pipe_open"],# WaterPipeline / PassWater
    "vehicle": ["road_open", "blocked"],   # RoadLink / PassVehicle
}

class NetworkModel(Model):
    def __init__(self, network_file, stochastic_demand:bool=STOCHASTIC_DEMAND, noise: float=NOISE, stochastic_supply:bool=STOCHASTIC_SUPPLY, generator_noise:float=GENERATOR_NOISE, priority_policy=REPAIR_POLICY):
        super().__init__()
        self.stochastic_demand = stochastic_demand
        self.noise             = noise
        self.stochastic_supply = stochastic_supply
        self.generator_noise   = generator_noise
        self.global_vehicle_count =  GLOBAL_VEHICLE_COUNT #1200  # Example user-defined vehicle count
        self.node_vehicle_queues = {}  # Dictionary to store vehicle counts per node
        self.vehicle_pipeline = {}
        self.vehicles_initialized = False  # Flag to prevent re-initialization
        self.edge_traffic_count={}
        self.total_outage_times = []
        # ---- custom metric accumulators --
        self.metrics = {
            "crew_travel_ticks"     : 0,    # total over the whole run
            "crit_weighted_outage"  : 0.0,
            "svs_weighted_outage"   : 0.0,
        }
        self.schedule = GraphDrivenScheduler(self)
        self.graph = nx.read_graphml(network_file)
        self.assets_by_resource = {}   # functionality nodes (transformer, pump...)
        self.tasks_by_resource  = {}   # RepairTask nodes only

        self.all_agents = {}
        self.resources ={}
        self.create_agents()


        # Propagate SVS and Criticality to RepairTask nodes
        #
        # RepairTask nodes carry SVS=0.0 in the GraphML.  Without this block
        # the RepairManager sees SVS=0 for every task and falls back to pure
        # distance ordering, making S1/S2/S3 produce identical results.
        #
        # Three-step process generalised for ANY resource type:
        #
        # Step 1 — Build a community reference map {community_id: (svs, crit)}
        # from type="Consumer" nodes (buildings: hospitals, schools, residential,
        # commercial).  These carry true, unmodified community SVS values.
        # Infrastructure nodes (Pump, Transformer, etc.) are excluded because
        # their SVS reflects downstream power-flow propagation, not community
        # social vulnerability.
        #
        # Step 2 — Community-flag path: if any associated agent has a
        # Community_1/2/3 flag, map directly to Step 1's reference values.
        # This handles community-tagged components (pumps, etc.) correctly.
        #
        # Step 3 — BFS path: for components with no community flag (transformers,
        # storage tanks, generator, WTP ...), walk downstream through the
        # hetero-functional graph to find which Consumer nodes are reachable.
        # The max SVS/Criticality across those community consumers is assigned
        # to the repair task.  Community-specific transformers naturally get
        # their one community's values; shared backbone components (SubStation,
        # Generator) get the highest value among all communities they serve.
        #
        # This ensures that, for example:
        #   Transformer1 (serves C1 only)  -> SVS=0.2, Crit=1.0
        #   Transformer2 (serves C2 only)  -> SVS=0.3, Crit=0.46
        #   Transformer3 (serves C3 only)  -> SVS=0.7, Crit=1.0
        #   SubStation1  (serves all)      -> SVS=0.7, Crit=1.0  (max)
        #   Generator1   (serves all)      -> SVS=0.7, Crit=1.0  (max)
        #
        # Because this runs once at model initialisation, ALL failure paths
        # (event-driven and stochastic) benefit automatically.

        _POWER_WATER_FUNCS = {
            "GeneratePower", "DistributePower", "TransportPower",
            "PassPower",     "ConsumePower",
            "TreatWater",    "PumpWater",       "TransportWater",
            "StoreWater",    "PassWater",        "ConsumeWater",
        }

        # Step 1 — community reference map from building Consumer nodes
        _comm_svs  = {}
        _comm_crit = {}
        for _agent in self.all_agents.values():
            if getattr(_agent, "type", "") != "Consumer":
                continue
            _svs  = float(getattr(_agent, "svs",         0.0) or 0.0)
            _crit = float(getattr(_agent, "criticality", 0.0) or 0.0)
            for _ci, _flag in [(1, "community_1"), (2, "community_2"),
                               (3, "community_3")]:
                if str(getattr(_agent, _flag, False)).lower() in ("true", "1"):
                    _comm_svs[_ci]  = max(_comm_svs.get(_ci,  0.0), _svs)
                    _comm_crit[_ci] = max(_comm_crit.get(_ci, 0.0), _crit)

        def _bfs_community_svs(start_node_ids):
            """
            Walk downstream from start_node_ids through power/water edges.
            Returns (max_svs, max_crit) across all reachable community Consumer
            nodes, using the Step-1 community reference map for SVS lookup.
            """
            visited = set()
            queue   = deque(start_node_ids)
            best_svs = best_crit = 0.0
            while queue:
                cur = queue.popleft()
                if cur in visited:
                    continue
                visited.add(cur)
                node_data = self.graph.nodes.get(cur, {})
                if node_data.get("type") == "Consumer":
                    for _ci, _flag in [(1, "Community_1"), (2, "Community_2"),
                                       (3, "Community_3")]:
                        if str(node_data.get(_flag, False)).lower() in ("true", "1"):
                            best_svs  = max(best_svs,  _comm_svs.get(_ci,  0.0))
                            best_crit = max(best_crit, _comm_crit.get(_ci, 0.0))
                for _, nbr in self.graph.out_edges(cur):
                    if (self.graph.nodes.get(nbr, {}).get("Functionality")
                            in _POWER_WATER_FUNCS):
                        queue.append(nbr)
            return best_svs, best_crit

        # Steps 2 & 3 — assign SVS/Criticality to each RepairTask
        for _resource, _task in self.tasks_by_resource.items():

            # Collect all non-task agents sharing this resource
            _peer_agents = [
                _a for _a in self.all_agents.values()
                if not isinstance(_a, RepairTask)
                and getattr(_a, "resource", None) == _resource
            ]

            # Step 2 — community-flag path
            _primary_comm = 0
            for _a in _peer_agents:
                for _ci, _flag in [(1, "community_1"), (2, "community_2"),
                                   (3, "community_3")]:
                    if str(getattr(_a, _flag, False)).lower() in ("true", "1"):
                        _primary_comm = _ci
                        break
                if _primary_comm:
                    break

            if _primary_comm and _primary_comm in _comm_svs:
                _task.svs         = _comm_svs[_primary_comm]
                _task.criticality = _comm_crit[_primary_comm]
                continue   # done for this task

            # Step 3 — BFS downstream through the hetero-functional graph
            _start_ids = [_a.custom_id for _a in _peer_agents]
            if _start_ids:
                _bsvs, _bcrit = _bfs_community_svs(_start_ids)
                if _bsvs > 0.0 or _bcrit > 0.0:
                    _task.svs         = _bsvs
                    _task.criticality = _bcrit
                    continue

            # Final fallback — shared backbone with no downstream community link
            _task.svs         = max(
                (float(getattr(_a, "svs",         0.0) or 0.0) for _a in _peer_agents),
                default=0.0,
            )
            _task.criticality = max(
                (float(getattr(_a, "criticality", 0.0) or 0.0) for _a in _peer_agents),
                default=0.0,
            )

        # DEBUG: confirm propagation results
        print("\n[DEBUG] RepairTask SVS/Criticality after propagation:")
        for _r, _t in sorted(self.tasks_by_resource.items()):
            print(f"  {_r:<35} SVS={getattr(_t,'svs','MISSING')}  "
                  f"Crit={getattr(_t,'criticality','MISSING')}")
        print()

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
        dbg(f"CREWS IN SCHEDULE -> {[a.custom_id for a in self.schedule.agents if isinstance(a, RepairCrew)]}")



        # helpers used by several reporters
        def _all(a_cls):
            return (ag for ag in self.schedule.agents if isinstance(ag, a_cls))

        def _safe_ratio(num, den):
            return 0.0 if den == 0 else num / den

        # discover communities and building types from the loaded graph
        # This makes every reporter adapt automatically when the GraphML changes.
        self._communities = sorted({
            int(d.get("primary_community", 0))
            for _, d in self.graph.nodes(data=True)
            if d.get("primary_community") not in (None, "", 0, "0")
        })

        # Building types are inferred from the resource names on ConsumePower nodes.
        # We extract the alpha prefix before the trailing digit(s), e.g.
        # "Hospital1" -> "Hospital", "ResidentialBuilding3" -> "ResidentialBuilding".
        import re as _re
        self._building_types = sorted({
            _re.sub(r"\d+$", "", ag.resource)
            for ag in self.schedule.agents
            if isinstance(ag, ConsumePower) and ag.resource
        })

        self.datacollector = DataCollector(
            model_reporters=self._build_model_reporters(_safe_ratio),
            agent_reporters=self._build_agent_reporters(),
        )





    def _build_model_reporters(self, _safe_ratio) -> dict:
        """Build model-level DataCollector reporters dynamically.

        Community and building-type reporters are generated from whatever
        ``primary_community`` values and resource-name prefixes exist in the
        loaded graph, so no code change is needed when the network changes.
        """
        reporters = {
            # core system metrics
            "FailedComponents"     : self.get_failed_components_count,
            "UnservedPowerDemand"  : self.calculate_unserved_power_demand,
            "TotalPowerDemand"     : self.calculate_total_power_demand,
            "UnservedWaterDemand"  : self.calculate_unserved_water_demand,
            "TotalWaterDemand"     : self.calculate_total_water_demand,
            "AvgServiceScore"      : lambda m: (
                float(np.mean([ag.service_score
                               for ag in m.schedule.agents
                               if isinstance(ag, EnableService)]))
                if any(isinstance(ag, EnableService) for ag in m.schedule.agents)
                else 0.0
            ),
            "EnabledServiceRatio"  : lambda m: (
                float(np.mean([ag.enabled
                               for ag in m.schedule.agents
                               if isinstance(ag, EnableService)]))
                if any(isinstance(ag, EnableService) for ag in m.schedule.agents)
                else 0.0
            ),
            "TotalPowerServed"     : lambda m: sum(
                ag.available_power
                for ag in m.schedule.agents if isinstance(ag, ConsumePower)),
            "UnservedPowerPct"     : lambda m: _safe_ratio(
                m.calculate_unserved_power_demand(),
                m.calculate_total_power_demand()),
            "TotalWaterServed"     : lambda m: sum(
                ag.available_water
                for ag in m.schedule.agents if isinstance(ag, ConsumeWater)),
            "UnservedWaterPct"     : lambda m: _safe_ratio(
                m.calculate_unserved_water_demand(),
                m.calculate_total_water_demand()),
            "OpenRepairTasks"      : lambda m: len(m.repair_manager.failed_agents),
            "CrewIdleRatio"        : lambda m: _safe_ratio(
                sum(c.state == "idle" for c in m.repair_crews),
                len(m.repair_crews)),
            "VehiclesOnEdges"      : lambda m: sum(
                ag.current_vehicles
                for ag in m.schedule.agents
                if isinstance(ag, TransportVehicle)),
            "NonOperationalAssets" : lambda m: sum(
                not ag.operational
                for ag in m.schedule.agents
                if isinstance(ag, FunctionalityAgent)),
            "AvgServiceOutage"     : lambda m: (
                float(np.mean([ag.outage_duration
                               for ag in m.schedule.agents
                               if isinstance(ag, EnableService)]))
                if any(isinstance(ag, EnableService) for ag in m.schedule.agents)
                else 0.0
            ),
            "AvgPowerOutage"       : lambda m: (
                float(np.mean([ag.power_outage
                               for ag in m.schedule.agents
                               if isinstance(ag, ConsumePower)]))
                if any(isinstance(ag, ConsumePower) for ag in m.schedule.agents)
                else 0.0
            ),
            "AvgWaterOutage"       : lambda m: (
                float(np.mean([ag.water_outage
                               for ag in m.schedule.agents
                               if isinstance(ag, ConsumeWater)]))
                if any(isinstance(ag, ConsumeWater) for ag in m.schedule.agents)
                else 0.0
            ),
            "CrewTravelTicks"      : lambda m: m.metrics["crew_travel_ticks"],
            "CritWeightedOutage"   : lambda m: m.metrics["crit_weighted_outage"],
            "SVSWeightedOutage"    : lambda m: m.metrics["svs_weighted_outage"],
        }

        # dynamic community-level DNS reporters
        # One reporter per community found in the graph, e.g. C1, C2, C3, C4...
        for c in self._communities:
            key = f"UnservedPowerPct_C{c}"
            reporters[key] = self._make_community_dns_reporter(c, _safe_ratio)

        # dynamic building-level DNS reporters
        # One reporter per (building_type, community) combination.
        for btype in self._building_types:
            for c in self._communities:
                key = f"UnservedPowerPct_{btype}_C{c}"
                reporters[key] = self._make_building_dns_reporter(btype, c, _safe_ratio)

        return reporters

    def _make_community_dns_reporter(self, community_id: int, _safe_ratio):
        """Return a callable that computes DNS% for one community.

        Returns ``None`` when no ConsumePower agents belong to this community
        (i.e. the denominator is zero), so plotting code can distinguish
        "no nodes of this type" from "fully served" without ambiguity.

        Using a factory function avoids the classic Python closure-in-loop
        bug where all lambdas would capture the same final loop value.
        """
        attr = f"community_{community_id}"
        def reporter(m, _attr=attr):
            agents = [ag for ag in m.schedule.agents
                      if isinstance(ag, ConsumePower) and getattr(ag, _attr, 0)]
            total_demand = sum(ag.power_demand for ag in agents)
            if total_demand == 0:
                return None   # no nodes in this community — omit from plots
            unserved = sum(max(0.0, ag.power_demand - ag.available_power)
                           for ag in agents)
            return unserved / total_demand
        reporter.__name__ = f"dns_C{community_id}"
        return reporter

    def _make_building_dns_reporter(self, building_type: str, community_id: int, _safe_ratio):
        """Return a callable that computes DNS% for one (building_type, community) pair.

        Returns ``None`` when the combination does not exist in the network
        (e.g. Hospital in Community 2, CommercialBuilding in Community 3).
        This lets plotting code skip absent combinations rather than drawing
        a misleading zero bar.
        """
        attr = f"community_{community_id}"
        def reporter(m, _btype=building_type, _attr=attr):
            agents = [ag for ag in m.schedule.agents
                      if isinstance(ag, ConsumePower)
                      and getattr(ag, _attr, 0)
                      and _btype in ag.resource]
            total_demand = sum(ag.power_demand for ag in agents)
            if total_demand == 0:
                return None   # combination does not exist — omit from plots
            unserved = sum(max(0.0, ag.power_demand - ag.available_power)
                           for ag in agents)
            return unserved / total_demand
        reporter.__name__ = f"dns_{building_type}_C{community_id}"
        return reporter

    def _build_agent_reporters(self) -> dict:
        """Build agent-level DataCollector reporters."""
        return {
            "AgentName"      : lambda a: a.custom_id,
            "PhysicalStatus" : lambda a: (getattr(a, "physical_status", None)
                                          if isinstance(a, FunctionalityAgent) else None),
            "Operational"    : lambda a: (getattr(a, "operational", None)
                                          if isinstance(a, FunctionalityAgent) else None),
            "OutageDuration" : lambda a: (getattr(a, "outage_duration", None)
                                          if isinstance(a, FunctionalityAgent) else None),
            "PowerDemand"    : lambda a: (a.power_demand
                                          if isinstance(a, ConsumePower) else None),
            "WaterDemand"    : lambda a: (a.water_demand
                                          if isinstance(a, ConsumeWater) else None),
            "PowerReceived"  : lambda a: (a.available_power
                                          if isinstance(a, ConsumePower) else None),
            "WaterReceived"  : lambda a: (a.available_water
                                          if isinstance(a, ConsumeWater) else None),
            "ServiceOutage"  : lambda a: (getattr(a, "outage_duration", None)
                                          if isinstance(a, EnableService) else None),
            "PowerOutage"    : lambda a: (getattr(a, "power_outage", None)
                                          if isinstance(a, ConsumePower) else None),
            "WaterOutage"    : lambda a: (getattr(a, "water_outage", None)
                                          if isinstance(a, ConsumeWater) else None),
            # Community and building type — useful for post-run grouping
            "Community"      : lambda a: getattr(a, "community", None),
            "Resource"       : lambda a: getattr(a, "resource", None),
        }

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
             it is registered in self.all_agents
             it is *not* added to the scheduler, so it never runs
        """

        try:
            #   break cycles -> strongly-connected components
            sccs = list(nx.strongly_connected_components(self.graph))
            C    = nx.condensation(self.graph, sccs)          # SCC -> DAG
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

                #  repair-only *spurs* become dummy edges
                if (
                    props.get("repair_only", False)
                    or func_name == "TransportRepairVehicle"
                ):
                    dummy = TransportRepairVehicle(self, props)
                    self.all_agents[node] = dummy      # lookup works
                    continue                           # no scheduler.add()

                #  normal assets / roads / buildings 
                agent_cls = globals().get(func_name, FunctionalityAgent)
                if agent_cls is FunctionalityAgent and func_name != "None":
                    print(f"Functionality “{func_name}” not found – "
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
            if isinstance(ag, InfraDebug): ag._snapshot(tick)

        # (optional debug prints & datacollector calls here)
        # print("\n **DEBUGGING VEHICLE TRANSFERS**")
        for agent in self.all_agents.values():
            if isinstance(agent, TransportVehicle):
                print(f" TransportVehicle {agent.custom_id}: Available={agent.vehicle_output}, Current Vehicles={agent.current_vehicles}")
            elif isinstance(agent, ConsumeVehicle):
                print(f" ConsumeVehicle {agent.custom_id}:, Received={agent.received_vehicles}")

        #  debugging helper 
        before_dict = dict(self.node_vehicle_queues)          # shallow copy
        before_total = sum(before_dict.values())

        self.schedule.step()                                  # runs all agents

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
            print(f"\n Drift in tick {self.schedule.time}: "
                  f"{before_total} -> {after_total}", file=sys.stderr)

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
            print(f"  {edge[0]} -> {edge[1]}: {count} vehicle(s)")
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
          open_task = True   -> task becomes red  (operational = False)
          open_task = False  -> task becomes green (operational = True)
        """
        for agent in self.all_agents.values():
            if isinstance(agent, RepairTask) and agent.resource == resource:
                agent.operational = not open_task
                break

    # NetworkModel (add / replace)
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

         For **power**  : set .switch / .line_open = False on every directly
                           downstream line or transformer.
         For **vehicle**: set .road_open / .blocked  = False on every directly
                           downstream road element.
         For **water**  : do nothing – water pipes/valves already stop flowing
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

        # Central lookup: resource -> list of flow-control attributes to switch off
        # SHUTDOWN = {
        #     "power":   ["switch", "line_open"],   # PowerLine, Transformer, Switch ...
        #     "vehicle": ["road_open", "blocked"],  # RoadLink, Intersection ...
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

# # CONFIG
# ALLOCATION_METHOD = "proportional"     # "proportional" | "greedy" | "priority"

# # Only used when ALLOCATION_METHOD == "priority"
# PRIORITY_RULE = "weighted"             # "svs" | "criticality" | "weighted"
# ALPHA, BETA   = 0.6, 0.4               # weights for the weighted rule

def run_single(
    seed: int,
    scenario_id: str,
    policy: str = REPAIR_POLICY,
    noise: float = NOISE,
    stochastic_demand: bool = STOCHASTIC_DEMAND,
    failure_file: pathlib.Path = pathlib.Path(FAILURE_SCENARIOS),
    results_root: pathlib.Path = pathlib.Path(RESULTS_ROOT),
    max_time: int = MAX_TIME,
    hard_limit: int = HARD_LIMIT,
) -> Dict:
    """Execute one simulation run and return a dict with run-level metrics.

    All output is written under::

        results_root / scenario_name / logs / ...
        results_root / scenario_name / runs / ...
        results_root / scenario_name / <scenario>_summary.csv

    where *scenario_name* is the part of *scenario_id* before the ``__`` suffix.
    Passing an argument explicitly overrides the global constant for that run.
    """
    #-
    # 0. Derive all output paths from results_root + scenario name
    #-
    scenario_name = scenario_id.split("__", 1)[0]
    scenario_dir  = results_root / scenario_name
    log_dir       = scenario_dir / "logs"
    runs_dir      = scenario_dir / "runs"

    log_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    #-
    # 1. RNG reproducibility
    #-
    random.seed(seed)
    np.random.seed(seed)

    log_file_path = log_dir / f"{scenario_id}.txt"

    with open(log_file_path, "w") as log_file, contextlib.redirect_stdout(log_file):
        #-
        # 1.  Build & run the model
        #-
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
            print(f"\n---  Time Step {model.schedule.time} ---")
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

        #-
        # 2.  Persist run‑level data
        #-
        model_path = runs_dir / f"results_{scenario_id}_model.csv"
        agent_path = runs_dir / f"results_{scenario_id}_agents.csv"

        model_df = model.datacollector.get_model_vars_dataframe()
        agent_df = model.datacollector.get_agent_vars_dataframe()

        model_df.to_csv(model_path, index_label="tick")
        agent_df.to_csv(agent_path, index_label="tick")

    #-
    # 3.  Return aggregate metrics (for after‑the‑fact summarisation)
    #-
    last = model_df.tail(1).squeeze()
    return {
        "scenario": scenario_name,
        #"run": seed,
        "seed": seed,
        "time_to_recovery": model.schedule.time,
        "AvgServiceScore": last["AvgServiceScore"],
        "UnservedPowerPct": last["UnservedPowerPct"],
        "UnservedWaterPct": last["UnservedWaterPct"],
        "CritWeightedOutage": last["CritWeightedOutage"],
        "CrewIdleRatio": last.get("CrewIdleRatio", float("nan")),
    }

# =============================================================================
# CLI ENTRY POINT
# =============================================================================

def _build_arg_parser():
    """Build the argument parser for the CLI."""
    import argparse

    p = argparse.ArgumentParser(
        prog="habit",
        description=(
            "Trace_New_MESA_HFG – multi-infrastructure network simulation.\n"
            "Runs one or more Monte-Carlo trials and writes per-run CSVs plus a\n"
            "summary CSV to the configured output directory."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples
--
# Use the default config file:
  python habit.py

# Point to a different config:
  python habit.py --config path/to/my_params.json

# Override individual values without editing the JSON:
  python habit.py --set general.N_RUNS=10 --set repair.policy=S2

# Override the scenario name and starting seed:
  python habit.py --scenario Hurricane_2024 --seed 99

# Run only a dry-run (validate inputs, print what would happen, then exit):
  python habit.py --dry-run

# Run specific seed range (seeds 10..14 inclusive):
  python habit.py --seed 10 --n-runs 5
""",
    )

    # config path
    p.add_argument(
        "--config", "-c",
        metavar="PATH",
        required=True,
        help="Path to the JSON parameter file. Required.",
    )

    # generic key=value overrides
    p.add_argument(
        "--set", "-s",
        metavar="section.key=value",
        action="append",
        dest="set_values",
        default=[],
        help=(
            "Override any config value as 'section.key=value'. "
            "Can be repeated. Values are auto-cast to int/float/bool/str. "
            "Example: --set general.N_RUNS=10 --set repair.policy=S2"
        ),
    )

    # convenience shortcuts for the most-used overrides
    p.add_argument(
        "--scenario",
        metavar="NAME",
        default=None,
        help="Scenario name (overrides general.SCENARIO in the JSON).",
    )
    p.add_argument(
        "--seed",
        metavar="INT",
        type=int,
        default=None,
        help="Starting random seed (overrides general.seed).",
    )
    p.add_argument(
        "--n-runs",
        metavar="INT",
        type=int,
        default=None,
        help="Number of Monte-Carlo runs (overrides general.N_RUNS).",
    )
    p.add_argument(
        "--policy",
        metavar="S1|S2|S3",
        choices=["S1", "S2", "S3"],
        default=None,
        help="Repair-crew dispatching policy (overrides repair.policy).",
    )
    p.add_argument(
        "--network",
        metavar="PATH",
        default=None,
        help="Path to the GraphML network file (overrides paths.network_graphml).",
    )
    p.add_argument(
        "--failures",
        metavar="PATH",
        default=None,
        help="Path to the failure-events JSON (overrides paths.failure_scenarios).",
    )
    p.add_argument(
        "--outdir",
        metavar="DIR",
        default=None,
        help="Root results directory (overrides paths.results_root).",
    )

    # dry-run
    p.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help=(
            "Validate all inputs and print what would be run, then exit "
            "without executing any simulation steps."
        ),
    )

    # validation strictness
    p.add_argument(
        "--warn-only",
        action="store_true",
        default=False,
        help=(
            "Demote validation errors to warnings instead of aborting. "
            "Use with caution — invalid values may produce silent bad results."
        ),
    )

    return p


def _auto_cast(value_str: str):
    """Try to cast a CLI string to int, float, bool, or leave as str."""
    if value_str.lower() in ("true",  "yes", "1"): return True
    if value_str.lower() in ("false", "no",  "0"): return False
    try:
        return int(value_str)
    except ValueError:
        pass
    try:
        return float(value_str)
    except ValueError:
        pass
    return value_str


def _parse_set_values(set_args: list) -> Dict[str, Any]:
    """Convert ['section.key=value', ...] into {'section.key': value, ...}."""
    overrides: Dict[str, Any] = {}
    for item in set_args:
        if "=" not in item:
            raise ValueError(
                f"--set argument '{item}' must be in 'section.key=value' format"
            )
        dotted_key, _, raw_value = item.partition("=")
        overrides[dotted_key.strip()] = _auto_cast(raw_value.strip())
    return overrides


if __name__ == "__main__":
    parser = _build_arg_parser()
    args   = parser.parse_args()

    # Build the overrides dict from all CLI sources
    overrides: Dict[str, Any] = {}

    # 1) generic --set flags
    overrides.update(_parse_set_values(args.set_values))

    # 2) convenience shortcut flags (these win over --set if both given)
    if args.scenario  is not None: overrides["general.SCENARIO"]             = args.scenario
    if args.seed      is not None: overrides["general.seed"]                  = args.seed
    if args.n_runs    is not None: overrides["general.N_RUNS"]                = args.n_runs
    if args.policy    is not None: overrides["repair.policy"]                 = args.policy
    if args.network   is not None: overrides["paths.network_graphml"]         = args.network
    if args.failures  is not None: overrides["paths.failure_scenarios"]       = args.failures
    if args.outdir    is not None: overrides["paths.results_root"]             = args.outdir

    # Load and validate config
    load_config(
        config_path=args.config,
        overrides=overrides if overrides else None,
        strict=not args.warn_only,
    )

    # Dry-run: print plan and exit
    if args.dry_run:
        print("\n=== DRY RUN — no simulation will execute ===")
        print(f"  Config file      : {args.config}")
        print(f"  Network file     : {NETWORK_GRAPHML}")
        print(f"  Failure events   : {FAILURE_SCENARIOS}")
        print(f"  Scenario         : {SCENARIO}")
        print(f"  Seeds            : {SEED} ... {SEED + N_RUNS - 1}  ({N_RUNS} run(s))")
        print(f"  Repair policy    : {REPAIR_POLICY}")
        print(f"  Max time / limit : {MAX_TIME} / {HARD_LIMIT}")
        print(f"  Stochastic demand: {STOCHASTIC_DEMAND}  (noise={NOISE})")
        print(f"  Results root     : {RESULTS_ROOT}")
        print(f"  Scenario dir     : {RESULTS_ROOT / SCENARIO}")
        if overrides:
            print("  Active overrides :")
            for k, v in overrides.items():
                print(f"    {k} = {v!r}")
        print("\n  All inputs validated successfully. Exiting (--dry-run).")
        sys.exit(0)

    # Run the Monte-Carlo loop
    rows = []
    for r in range(N_RUNS):
        seed        = r + SEED
        scenario_id = f"{SCENARIO}__{r:03d}"
        print(f"\n>>> Run {r+1}/{N_RUNS}  seed={seed}  scenario={scenario_id}")

        row = run_single(
            seed              = seed,
            scenario_id       = scenario_id,
            policy            = REPAIR_POLICY,
            noise             = NOISE,
            stochastic_demand = STOCHASTIC_DEMAND,
            failure_file      = FAILURE_SCENARIOS,
            results_root      = RESULTS_ROOT,
            max_time          = MAX_TIME,
            hard_limit        = HARD_LIMIT,
        )
        rows.append(row)

    # Aggregate and save
    df           = pd.DataFrame(rows)
    scenario_dir = RESULTS_ROOT / SCENARIO
    scenario_dir.mkdir(parents=True, exist_ok=True)
    csv_path     = scenario_dir / f"{SCENARIO}_summary.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n Monte-Carlo finished ({N_RUNS} run(s)) -> {csv_path}")
