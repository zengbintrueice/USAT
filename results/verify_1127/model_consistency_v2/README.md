# v2 audit: where the generator and the fixed likelihood differ

    python experiments/probe_detector_consistency_v2.py

Four controlled scenes x three seeds x four instants (48 fields) and the four
measured footprints x four instants (16 fields). Each field is stratified by the
local concentration, since the generator gives
p(z=1) = Phi((C - c_det)/sigma_n) and that is an exact function of C:

  * the assumed 0.9 holds only at C = c_det + 1.28 sigma = 0.2256
  * the assumed 0.1 holds only at C = c_det - 1.28 sigma = 0.1744
  * between those two levels the two models disagree; that shell is 0.9 percent
    of the domain, about an eighth of the slick

Outputs: audit_v2.json, bins_controlled.csv, bins_measured.csv

Headline numbers
  controlled: realised miss 1.7 percent, false alarm 0.2 percent,
              event volume 17 percent (miss) and 2 percent (false alarm) of
              what the assumed pair predicts, area-averaged Bernoulli KL
              between the two models 0.105 nats per sample
  measured masks: miss 1.5 percent, false alarm 0.1 percent,
              volume 15 percent / 1 percent, same KL
  shipped runs (redo8, M1 stale, 5 seeds): n_samples median 125, of which
              contested 13 (10.4 percent) and contradictory 10 (8.4 percent),
              i.e. nine in ten samples cannot move the lattice at all

Verdict: the generator and the likelihood are not the same object; the
mismatch is a deliberate softening confined to a thin shell, and its direction
is pessimistic (the pair charges 2.2 nats per informative sample where the data
supply more). probe_likelihood_replay.py shows the decision does not change.
