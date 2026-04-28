#!/bin/bash
# =============================================================================
# run_all.sh
# Run all HABiT simulation scenarios sequentially.
# WARNING: this takes a while (~30-40 min total for all 100-run scenarios)
#
# Usage:
#   chmod +x run_all.sh
#   ./run_all.sh
#
# Scenarios:
#   A — Generator failure recovery (BASE / DETERMINISTIC / STOCHASTIC)
#   B — Deterministic load shedding (SVS / Criticality / Weighted)
#   C — Stochastic demand load shedding (SVS / Criticality / Weighted)
#   D — Pump failure repair policies (S1 / S2 / S3)
#
# =============================================================================

cd "$(dirname "$0")/.."   # ensure we run from the project root

echo ""
echo "============================================="
echo "  HABiT — Full Simulation Suite"
echo "  Started: $(date)"
echo "============================================="
echo ""

run_scenario() {
    local name=$1
    local script=$2
    echo "---------------------------------------------"
    echo "  Running Scenario $name  [$(date +%H:%M:%S)]"
    echo "---------------------------------------------"
    bash "$script"
    if [ $? -ne 0 ]; then
        echo ""
        echo "✗ Scenario $name FAILED — stopping."
        exit 1
    fi
    echo "✓ Scenario $name complete  [$(date +%H:%M:%S)]"
    echo ""
}

run_scenario "A" "scripts/run_scenario_a.sh"
run_scenario "B" "scripts/run_scenario_b.sh"
run_scenario "C" "scripts/run_scenario_c.sh"
run_scenario "D" "scripts/run_scenario_d.sh"

echo "============================================="
echo "  All scenarios complete  [$(date +%H:%M:%S)]"
echo "  Results saved in: results/"
echo "============================================="
echo ""
