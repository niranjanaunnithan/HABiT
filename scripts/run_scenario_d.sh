#!/bin/bash
# =============================================================================
# run_scenario_d.sh
# Scenario D — Pump failure repair policies 
#
# All three pumps fail simultaneously at t=3 (N=100 per policy)
# Three repair policies: S1 (SVS) / S2 (Criticality) / S3 (Weighted)
# repair times drawn from Exp(lambda=0.10), 2 crews available
# =============================================================================

cd "$(dirname "$0")/.."

echo ">>> [$(date +%H:%M:%S)] Scenario D — Pump Failure Repair Policies"
echo ""

for f in scenario_config/simulations_params_pump_failure_s1.json \
          scenario_config/simulations_params_pump_failure_s2.json \
          scenario_config/simulations_params_pump_failure_s3.json; do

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

echo "✓ Scenario D complete [$(date +%H:%M:%S)]"
