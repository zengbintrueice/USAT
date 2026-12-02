#!/usr/bin/env bash
# Real-field baselines: one process per (method, seed), each writing its own
# CSV the moment it finishes, so a reclaimed sandbox loses at most one run.
set -u
M=${1:?method}
S0=${2:?first seed}
N=${3:-1}
for k in $(seq "$S0" $((S0+N-1))); do
  out="results/real_field/stage1/real/baselines/${M}_s${k}.csv"
  [ -s "$out" ] && { echo "skip $M seed $k"; continue; }
  env SCALE_RUN=1 USV_CONFIG=usv_scale6.yaml HORIZON=1800 S1_CASE=ow-0447-01-001152 \
      S1_AGE_MIN=60 S1_WIND=1 S1_WIND_K=0.035 ADD_MESH=75 ADD_HALF=900 \
      ADD=0 METHODS="$M" SCEN=S1 PRIOR_REGIME=stale SEED0=$k \
      python3 experiments/run_real_field.py 1 > "logs/base_${M}_s${k}.log" 2>&1
done
