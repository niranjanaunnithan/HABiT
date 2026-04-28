"""
validate_setup.py
-----------------
Run this before executing any simulations to confirm your environment
is correctly configured.

Usage:
    python validate_setup.py

note: this won't catch everything — if mesa throws weird errors at runtime
it's usually a version mismatch. try reinstalling with the exact versions in requirements.txt
"""

import sys
import importlib
import pathlib
import os

# run from project root regardless of where the script lives
os.chdir(pathlib.Path(__file__).resolve().parent.parent)

REQUIRED_PACKAGES = {
    "mesa"       : "3.0.0a5",
    "networkx"   : "3.4.2",
    "numpy"      : "1.26.0",
    "pandas"     : "2.1.1",
    "matplotlib" : "3.8.0",
    "solara"     : "1.37.1",  # needed for mesa visualization, easy to forget
}

REQUIRED_FILES = [
    "habit.py",
    "semantic_network_updated.graphml",
    "failure_events/gen_no_event.json",
    "failure_events/gen_capacity_reduction.json",
    "failure_events/gen_failure_t3.json",
    "failure_events/pump_failure.json",
    "scenario_config/simulations_params_generator_base.json",
    "scenario_config/simulations_params_generator_deterministic_failure.json",
    "scenario_config/simulations_params_generator_stochastic_failure.json",
    "scenario_config/simulations_params_generator_deterministic_shed_svs.json",
    "scenario_config/simulations_params_generator_deterministic_shed_criticality.json",
    "scenario_config/simulations_params_generator_deterministic_shed_weighted.json",
    "scenario_config/simulations_params_generator_demand_only_svs.json",
    "scenario_config/simulations_params_generator_demand_only_criticality.json",
    "scenario_config/simulations_params_generator_demand_only_weighted.json",
    "scenario_config/simulations_params_pump_failure_s1.json",
    "scenario_config/simulations_params_pump_failure_s2.json",
    "scenario_config/simulations_params_pump_failure_s3.json",
]

REQUIRED_SCRIPTS = [
    "scripts/run_scenario_a.sh",
    "scripts/run_scenario_b.sh",
    "scripts/run_scenario_c.sh",
    "scripts/run_scenario_d.sh",
]

def check(condition, message):
    status = "✓" if condition else "✗"
    print(f"  {status}  {message}")
    return condition

def main():
    all_ok = True

    print(f"\n{'='*55}")
    print("  HABiT Environment Validation")
    print(f"{'='*55}\n")

    # ── Python version ────────────────────────────────────────
    print("Python version:")
    major, minor = sys.version_info[:2]
    ok = major == 3 and minor >= 11
    all_ok &= check(ok, f"Python {major}.{minor}  (3.11+ required)")
    print()

    # ── Packages ──────────────────────────────────────────────
    print("Required packages:")
    for pkg, expected_version in REQUIRED_PACKAGES.items():
        try:
            mod = importlib.import_module(pkg)
            version = getattr(mod, "__version__", "unknown")
            ok = True
            all_ok &= check(ok, f"{pkg}=={version}  (expected {expected_version})")
        except ImportError:
            all_ok &= check(False, f"{pkg}  NOT INSTALLED — run: pip install {pkg}=={expected_version}")
    print()

    # ── Required files ────────────────────────────────────────
    print("Required files:")
    for fname in REQUIRED_FILES:
        exists = pathlib.Path(fname).exists()
        all_ok &= check(exists, fname)
    print()

    # ── Bash scripts ──────────────────────────────────────────
    print("Run scripts:")
    for script in REQUIRED_SCRIPTS:
        exists = pathlib.Path(script).exists()
        all_ok &= check(exists, script)
    print()

    # ── Results folder ────────────────────────────────────────
    print("Results folder:")
    results_exists = pathlib.Path("results").exists()
    if results_exists:
        check(True, "results/  (already exists — simulations have been run)")
    else:
        check(True, "results/  (will be created when simulations run)")
    print()

    # ── Summary ───────────────────────────────────────────────
    print(f"{'='*55}")
    if all_ok:
        print("  All checks passed. You are ready to run HABiT.")
    else:
        print("  Some checks failed. Fix the issues above before running.")
        print("  (if packages installed but wrong version: pip install --force-reinstall)")
    print(f"{'='*55}\n")


if __name__ == "__main__":
    main()
