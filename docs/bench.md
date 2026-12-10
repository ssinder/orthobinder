# Measuring a campaign

A design campaign is an experiment, and the measurement is where it is usually
done wrong. This package answers three questions about runs that already
happened. Nothing here runs an engine.

## 1. Yield, not speed

`orthobinder bench yield --manifest runs.json`

The primary metric is **submittable designs per GPU hour**. A setting that is
faster per trajectory but kills trajectories earlier looks good on a stopwatch
and produces less, and wall-clock is reported only as a paired difference.

The manifest names, per arm, one entry per seed:

```json
{
  "arms": {
    "off":  [{"seed": 1, "log": "off/s1/run.log", "design_path": "off/s1", "wall_s": 3600}],
    "fast": [{"seed": 1, "log": "fast/s1/run.log", "design_path": "fast/s1", "wall_s": 2400}]
  }
}
```

Per arm it reports designs per GPU hour, acceptance rate, the outcome
taxonomy, pLDDT at iterations 35 and 50, the steady-state seconds per design
iteration, and what a watchdog rule would have done to that arm.

Three details make the comparison honest:

* **Pairing.** With the same seeds, trajectory *k* of two arms is the same work.
  Differences are computed per pair and summarised with a bootstrap 95% interval
  that assumes nothing about the distribution.
* **Reaching MPNN.** `mpnn_agreement` says whether both arms agree that a
  trajectory lived long enough to produce designs. That predicts yield; agreeing
  on the *label* of its death does not.
* **Steady-state cost.** The first trajectory of every binder length pays an XLA
  recompilation of the AF2 graph. It is reported separately and excluded from the
  steady-state figure.

## 2. Early-abort rules

`orthobinder bench watchdog --logs "runs/*/logs/*.log" [--check 35:cur:0.55]`
`orthobinder bench watchdog --logs "runs/*/logs/*.log" --calibrate`

A stage-1 watchdog aborts a trajectory at iteration K when its confidence is
below a threshold. The trade is asymmetric: a false abort destroys a design, a
missed abort wastes time. So `--calibrate` sweeps a grid of (iteration, kind,
threshold) and sorts by false aborts first, then by iterations saved.

It also says out loud when there are too few doomed trajectories for "zero false
aborts" to mean anything - which is the mistake that makes a rule look safe.

## 3. Exactness

`orthobinder bench exact --a runs/stock --b runs/fast`

When an optimisation claims to be numerically identical, "it looks the same" is
not evidence. Files are compared by hash, CSVs field by field with the volatile
columns (timings) ignored, and the designed sequence from `trajectory_stats.csv`
- produced before the relaxation step - is the sharpest criterion. The command
exits non-zero when anything differs.

## Why this is in the package

The scoring pipeline is only half of a design campaign. The other half is
knowing whether a change made it better, and "it ran faster" is the answer that
has cost the most GPU time in this field.
