# HABiT: Hetero Functional Agent Based Infrastructure Tool

This repository contains a Python implementation of the HABiT simulation engine.  
It uses Mesa to model interdependent infrastructure systems with a Stochastic Hetero Functional Graph (SHFG).  
Assume the original notebook has been converted into regular Python modules that run from the terminal.

## Features

- Graph driven scheduler suitable for large networks  
- Three passes each tick: edge flow, node transformation, edge flow  
- Multiple layers: power, water, transportation, community services  
- Failure and repair event handling with repair crews  
- Data collection for Quality of Service and Quality of Life metrics  
- Network inputs provided in GraphML format

## Requirements

- Python 3.10 or newer  
- Mesa  
- NetworkX  
- Pandas  
- Matplotlib (optional for plots)

Install dependencies:

```bash
pip install -r requirements.txt
```

Example `requirements.txt`:

```
mesa
networkx
pandas
matplotlib
```

## Project Structure

```
.
├── habit.py                      # Terminal entry point
├── network_model.py                  # NetworkModel class and simulation logic
├── event_manager.py                  # Failure and repair event management
├── semantic_network.graphml  # Example infrastructure network
├── requirements.txt
└── README.md
```

## Running the Simulation

After converting the notebook into `.py` files and splitting into modules, run:

```bash
python run_habit.py \
    --network semantic_network.graphml \
    --steps 200 \
    --failures failure_events_config.json \
    --repair-prob 0.1 \
    --seed 42 \
    --log INFO \
    --out results.csv
```

### Arguments

| Flag            | Description |
|-----------------|-------------|
| `--network`     | Path to the GraphML file that defines the infrastructure network |
| `--steps`       | Number of simulation ticks |
| `--failures`    | Path to a JSON file with failure events (optional) |
| `--repair-prob` | Repair probability per tick (default 0.1) |
| `--seed`        | Random seed for reproducibility |
| `--log`         | Logging level: `DEBUG`, `INFO`, `WARNING`, `ERROR` |
| `--out`         | Path to a CSV file for model level metrics |

## Input Files

**GraphML file**  
Defines nodes, edges, capacities, locations, and other attributes.

**Failure events JSON**  
Optional file that schedules failures at given time steps.

Example `failure_events_config.json`:

```json
{
  "failure_events": [
    {
      "time_step": 5,
      "agents": ["Transformer_12", "WaterPump_7"]
    },
    {
      "time_step": 15,
      "agents": ["Road3"]
    }
  ]
}
```

## Output

When `--out` is provided, the run writes a CSV with model level metrics over time.

Example:

```csv
step,failed_components,unserved_power_demand,unserved_water_demand
0,0,0,0
1,2,15.0,8.0
```


## License

MIT License. See `LICENSE`.
