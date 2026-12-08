#!/usr/bin/env bash
# coverage 賽道（正向、鏡像）與 kmdkl（未見過的測試賽道）的資料收集；六組平行執行，各自寫入 logs/collect_<名稱>.log。
# 設定一律取自 main.py 當下的參數（路寬 1.5、defend、relative_overtake、probe_follow）。
set -u
cd "$(dirname "$0")/../../.."
export OPENBLAS_NUM_THREADS=1
PY=./.venv/Scripts/python.exe
LOG=reports/experiments/2026-12-07_coverage_gp/logs
ATTACK="--features history --rear-strategy relative_overtake --attacker-base relative --speed-strata 3 4 5 6 7 --deviation-weights 0 1 3 --speed-advantage 0.5 1.5 --initial-gap 1.5 4 --seconds 20"
PROBE="--features history --randomize-probes --probe-amplitudes 0.2 0.4 0.6 --speed-strata 3 4 5 6 7"
$PY interaction_gp.py collect $ATTACK --episodes 36 --seed 51 --episode-prefix covaf --track coverage          --output data/training/coverage_attack_fwd_20261207 > $LOG/collect_attack_fwd.log 2>&1 &
$PY interaction_gp.py collect $ATTACK --episodes 36 --seed 52 --episode-prefix covam --track coverage --mirror --output data/training/coverage_attack_mir_20261207 > $LOG/collect_attack_mir.log 2>&1 &
$PY interaction_gp.py collect $PROBE --episodes 16 --seconds 30 --seed 53 --episode-prefix covpf --track coverage          --output data/training/coverage_probe_fwd_20261207 > $LOG/collect_probe_fwd.log 2>&1 &
$PY interaction_gp.py collect $PROBE --episodes 16 --seconds 30 --seed 54 --episode-prefix covpm --track coverage --mirror --output data/training/coverage_probe_mir_20261207 > $LOG/collect_probe_mir.log 2>&1 &
$PY interaction_gp.py collect $ATTACK --episodes 12 --seed 55 --episode-prefix kmda --track kmdkl                --output data/training/kmdkl_attack_test_20261207 > $LOG/collect_kmdkl_attack.log 2>&1 &
$PY interaction_gp.py collect $PROBE --episodes 16 --seconds 15 --seed 56 --episode-prefix kmdp --track kmdkl    --output data/training/kmdkl_probe_test_20261207 > $LOG/collect_kmdkl_probe.log 2>&1 &
wait
echo "all collections finished"
