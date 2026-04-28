#!/bin/bash
# =============================================================================
# run_scenario_c.sh
# Scenario C — Stochastic demand load shedding 
#
# Generator1 capacity reduced to 250kW, demand ±15% Gaussian noise (N=100)
# Three load shedding policies: SVS / Criticality / Weighted
# same as B but with noise added to demand each tick
# =============================================================================

cd "$(dirname "$0")/.."

echo ">>> [$(date +%H:%M:%S)] Scenario C — Stochastic Demand Load Shedding"
echo ""

for f in scenario_config/simulations_params_generator_demand_only_svs.json \
          scenario_config/simulations_params_generator_demand_only_criticality.json \
          scenario_config/simulations_params_generator_demand_only_weighted.json; do

    if [ ! -f "$f" ]; then
        echo "✗ Config not found: $f — stopping"
        exit 1
    fi

    echo ">>> [$(date +%H:%M:%S)] Starting $f"
    python habit.py --config "$f"

    if [ $? -eq 0 ]; then
        echo "✓ [$(date +%H:%M:%S)] Done: $f"
    else
        echo "✗ [$(date +%H:%M:%S)] FAILED: $f — stopping"
        exit 1
    fi
    echo ""
done

echo "✓ Scenario C complete [$(date +%H:%M:%S)]"
