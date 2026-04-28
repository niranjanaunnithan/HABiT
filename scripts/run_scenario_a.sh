#!/bin/bash
# =============================================================================
# run_scenario_a.sh
# Scenario A — Generator failure recovery curves
#
# Three ensembles:
#   BASE         — no failure, no noise (N=1)
#   DETERMINISTIC — Generator1 fails at t=3, fixed demand (N=100)
#   STOCHASTIC   — Generator1 fails at t=3, demand ±20% noise (N=100)
# =============================================================================

cd "$(dirname "$0")/.."

echo ">>> [$(date +%H:%M:%S)] Scenario A — Generator Failure Recovery"
echo ""

for f in scenario_config/simulations_params_generator_base.json \
          scenario_config/simulations_params_generator_deterministic_failure.json \
          scenario_config/simulations_params_generator_stochastic_failure.json; do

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

echo "✓ Scenario A complete [$(date +%H:%M:%S)]"
