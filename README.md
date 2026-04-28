# HABiT: Hetero-functional Agent-Based Infrastructure Toolkit

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

HABiT is an agent-based simulation framework for modeling interdependent power, water, and transportation infrastructure systems. It combines agent-based modeling (ABM) with a hetero-functional graph (HFG) representation to simulate dynamic behavior and cascading dependencies across infrastructure networks.

This repository contains the full simulation code and analysis scripts for the paper:

> **HABiT: A Hetero-functional Agent-Based Infrastructure Toolkit for Modeling Community Resilience**
> Adaeze Okeukwu-Ogbonnaya et al.

---

## Repository Structure

```
HABIT/
├── habit.py                                    ← simulation entry point
├── data                                        ← directory for graph files
│   ├── semantic_network.graphml                ← synthetic 3-community network
├── Failure event files
│   ├── gen_no_event.json                       ← no failure (baseline)
│   ├── gen_capacity_reduction.json             ← generator reduced to 250kW
│   ├── gen_failure_t3.json                     ← complete generator failure at t=3
│   └── pump_failure.json                       ← simultaneous pump failure at t=3
│
├── Scenario config files
│   ├── simulations_params_generator_base.json
│   ├── simulations_params_generator_deterministic_failure.json
│   ├── simulations_params_generator_stochastic_failure.json
│   ├── simulations_params_generator_deterministic_shed_svs.json
│   ├── simulations_params_generator_deterministic_shed_criticality.json
│   ├── simulations_params_generator_deterministic_shed_weighted.json
│   ├── simulations_params_generator_demand_only_svs.json
│   ├── simulations_params_generator_demand_only_criticality.json
│   ├── simulations_params_generator_demand_only_weighted.json
│   ├── simulations_params_pump_failure_s1.json
│   ├── simulations_params_pump_failure_s2.json
│   └── simulations_params_pump_failure_s3.json
│
├── Run scripts
│   ├── run_all.sh                              ← run all scenarios
│   ├── run_scenario_a.sh                       ← Scenario A only
│   ├── run_scenario_b.sh                       ← Scenario B only
│   ├── run_scenario_c.sh                       ← Scenario C only
│   └── run_scenario_d.sh                       ← Scenario D only
│   ├── validate_setup.py                       ← environment checker
├── analysis
│   └── Results.ipynb                           ← all plots and Table 2
│
└── requirements.txt                            ← Python dependencies
```

---

## Installation

**1. Clone the repository**
```bash
git clone https://github.com/your-username/HABiT.git
cd HABiT
```

**2. Create a virtual environment (recommended)**
```bash
python -m venv habit_env
source habit_env/bin/activate        # macOS/Linux
habit_env\Scripts\activate           # Windows
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```
> Note: mesa 3.0 has breaking changes vs older versions — make sure you're using the exact pinned versions or things will break in confusing ways.

**4. Validate your setup**
```bash
python validate_setup.py
```
All checks should show ✓ before proceeding.

---

## Reproducing the Paper Results

### Run all scenarios
```bash
chmod +x run_all.sh
./run_all.sh
```

Or run individual scenarios:
```bash
./run_scenario_a.sh    # Figure 3 — recovery curves
./run_scenario_b.sh    # Figures 4 & 5 — deterministic load shedding
./run_scenario_c.sh    # Figures 6 & 7 — stochastic demand load shedding
./run_scenario_d.sh    # Figures 8, 9, 10 & Table 2 — pump failure
```

### Generate plots
Open and run `Analysis_results.ipynb` in Jupyter after simulations complete:
```bash
jupyter notebook Results.ipynb
```

---

## Scenarios

### Scenario A — Generator Failure Recovery (Figure 3)
Simulates the complete failure of Generator1 (single point of failure) at timestep 3 under two demand profiles: fixed demand and stochastic demand with ±20% Gaussian noise. A no-failure baseline is included as a performance ceiling.

### Scenario B — Deterministic Load Shedding (Figures 4 & 5)
Generator1 capacity is reduced to 250kW (below total system demand of 450kW) to force load shedding under fixed demand. Compares SVS, Criticality, and Weighted prioritisation policies at the community and building level.

### Scenario C — Stochastic Demand Load Shedding (Figures 6 & 7)
Same as Scenario B but with demand perturbed by ±15% Gaussian noise each timestep. 100 Monte Carlo replications per policy.

### Scenario D — Pump Failure Repair Policies (Figures 8, 9, 10 & Table 2)
All three water pumps fail simultaneously at timestep 3. Two repair crews are available. On-site repair duration is drawn from Exp(λ=0.10). Compares three repair prioritisation policies (S1: SVS-first, S2: Criticality-first, S3: Weighted) across 100 Monte Carlo replications each.

---

## Configuration

Each simulation scenario is controlled by a JSON config file. Key parameters:

```json
{
  "general": {
    "max_time": 60,
    "seed": 40,
    "N_RUNS": 100,
    "stochastic_demand": false,
    "noise": 0.0,
    "stochastic_supply": false,
    "generator_noise": 0.0
  },
  "power": {
    "PRIORITY_RULE": "criticality",
    "ALPHA": 0.6,
    "BETA": 0.4
  },
  "repair": {
    "REPAIR_LAMBDA": 0.1,
    "policy": "S1",
    "repair_crew_count": 2
  },
  "paths": {
    "network_graphml": "semantic_network.graphml",
    "failure_scenarios": "pump_failure.json",
    "results_root": "results"
  }
}
```

Run a single config manually:
```bash
python habit.py --config simulations_params_pump_failure_s1.json
```

---

## Network

The synthetic network (`semantic_network.graphml`) models three communities with:
- **Power**: Generator1 (500kW nominal) → SubStation1 → 3 community transformer branches
- **Water**: WaterTreatmentPlant1 → 3 pumps → 3 storage tanks → community buildings
- **Transport**: Road network connecting residential depots to community buildings
- **Community buildings**: Hospital, Elementary School, Residential Building, Commercial Building per community

Social Vulnerability Scores (SVS): Community 1 = 0.2, Community 2 = 0.3, Community 3 = 0.7

> The network is synthetic but loosely inspired by real interdependency structures from the resilience literature. SVS values were assigned to produce meaningful policy differentiation across scenarios.

---

## Citation

If you use HABiT in your research, please cite:

```bibtex
@article{okeukwu2025habit,
  title     = {HABiT: A Hetero-functional Agent-Based Infrastructure Toolkit
               for Modeling Community Resilience},
  author    = {Okeukwu-Ogbonnaya, Adaeze and others},
  journal   = {},
  year      = {2025}
}
```

---

## License

MIT License — see [LICENSE](LICENSE) for details.
