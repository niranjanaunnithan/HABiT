#!/bin/bash
# =============================================================================
# run_scenario_b.sh
# Scenario B — Deterministic load shedding
#
# Generator1 capacity reduced to 250kW (fixed demand, N=1 per policy)
# Three load shedding policies: SVS / Criticality / Weighted
# (N=1 because demand is fixed, no point in MC here)
# =============================================================================

cd "$(dirname "$0")/.."

echo ">>> [$(date +%H:%M:%S)] Scenario B — Deterministic Load Shedding"
echo ""

for f in scenario_config/simulations_params_generator_deterministic_shed_svs.json \
          scenario_config/simulations_params_generator_deterministic_shed_criticality.json \
          scenario_config/simulations_params_generator_deterministic_shed_weighted.json; do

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

echo "✓ Scenario B complete [$(date +%H:%M:%S)]"
