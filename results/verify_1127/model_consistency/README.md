# Detector consistency and likelihood set-points -- reproduction note

Two probes, both read-only with respect to the simulator sources.

## 1. What the detector actually delivers

    python experiments/probe_detector_consistency.py

Sampling path of `src/env/usv.py` (concentration at the cell + N(0, sigma_n),
clamped at zero) followed by the threshold `c_det` of `src/methods/add_slick.py`.
Scene S4, at t = 0 and t = 600 s, analytic and Monte Carlo.

Result: P(z=1 | inside) = 0.9804 (MC 0.9795), P(z=1 | outside) = 0.0016
(MC 0.0015). The likelihood assumed in the paper is 0.9 / 0.1. The transition
band (0.05 < P < 0.95) is 0.048 km^2, 17.2 percent of the slick area, roughly
+/-15 m wide. There is no Bernoulli(rho, eps) generator anywhere in the source.

    results/verify_1127/model_consistency/summary.json
    results/verify_1127/model_consistency/distance_profile_t000.csv
    results/verify_1127/model_consistency/distance_profile_t600.csv

## 2. Same evidence, three likelihoods

    python experiments/probe_likelihood_replay.py --scenario S4 --seed 0

1200 samples drawn through the simulator's own sampling path on a fixed survey
pattern (a quarter of them within +/-30 m of the contour), 81 hypotheses, prior
offset 400 m, truth offset taken from the prior. The posterior of
`eq:update` is replayed under each assumed pair, and under a likelihood that
resolves the signed distance to the predicted contour.

    results/verify_1127/model_consistency/replay_S4_seed{0..4}.json
    results/verify_1127/model_consistency/summary_replay_S4.json
    results/verify_1127/model_consistency/consistency_report.json

Five seeds: every fixed pair from 0.99/0.01 to 0.7/0.3 puts the mode on the
truth node (rank 1, error 50 m = distance from the truth offset to the nearest
node). Samples needed for the truth node to reach 0.9: median 134 (0.9/0.1),
104 (realised), 282 (0.7/0.3), 104 (0.99/0.01). The distance-resolved
likelihood solves 0/5 and lands 530 m away (median rank 48 of 81); flooring it
at 2 percent does not help (rank 77). With a false-alarm rate of order 1e-3 a
sharpened likelihood rewards the hypothesis whose footprint over-covers.

Paper: Section "Detector statistics and the likelihood set-points"
(Sec. 4.x, Table `tab:detector`), plus the caveat in Sec. 2.4 (eq:obsbinary)
and Sec. 3.2.
