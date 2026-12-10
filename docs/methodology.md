# Why orthogonal binder design

This document is the argument behind the design of `orthobinder`. If you disagree
with it, the code is arranged so that you can change the policy without touching
the machinery.

## 1. The failure mode: an engine grading its own homework

Every modern binder-design engine is a loop: propose a backbone, design a
sequence, fold the complex with a structure predictor, score it, keep it if it
passes. The scoring model inside that loop is part of the generator. Its
failures are correlated with the generator's own biases, which means the number
it reports is not evidence about the design - it is evidence about the
generator's taste.

Two consequences follow, and both are routinely observed:

* **Good designs are thrown away.** The generator's internal gate is usually
  stricter and differently conditioned than any realistic evaluation. A gate
  that kills 97 % of trajectories at a binder-pLDDT threshold is not a filter,
  it is a random number generator with a good story.
* **Bad designs are promoted.** The designs that survive are the ones the
  generator's own model is most confident about, which is exactly the set most
  likely to be over-optimised against that model.

The remedy is not a better gate. It is to keep the entire candidate pool and
let a model that was never part of the design process decide.

## 2. Orthogonality: three independent lines of evidence

`orthobinder` treats every metric as a claim with a source, recorded in the
column schema itself:

| Provenance | Meaning | Weight in ranking |
|---|---|---|
| `generator` | the engine that made the design, scoring itself | low, tie-breaker only |
| `rescorer` | a different model, never involved in making the design | dominant |
| `geometry` | computed from coordinates, no neural network involved | substantial |
| `derived` | aggregation, multi-target conservation, ranking products | varies |

The practical rules that fall out of this:

1. **Generate with more than one engine.** Two engines with different
   architectures produce different failure modes, so their agreement is
   informative in a way that one engine's confidence never is.
2. **Rescore with a model that is not the generator.** If the generator folds
   with AF2 internally, rescore with something else. A rescorer from the same
   family inherits the same blind spots.
3. **Rank on model-free geometry too.** Buried surface area, contact counts,
   clashes and hotspot satisfaction are computed from coordinates. They cannot
   flatter a design, and they catch the failure where a predictor is confident
   about a physically impossible interface.
4. **Refuse to rank without independent evidence.** The default ranking policy
   raises an error rather than producing a shortlist in which every number
   comes from the generator. This is the single most important default in the
   package.

## 3. Rank on the worst seed, not the mean

Rescoring is stochastic. A design that scores 0.8, 0.8, 0.3 across three seeds
has a mean of 0.63 and a worst case of 0.3. If the real evaluation runs one
seed, that design is a coin flip. A design that scores 0.6, 0.6, 0.6 is worth
more even though its mean is lower.

So the primary ranking key is a *worst-case* statistic (`ef2_ipsae_min`,
`ipsae_min_worst`), and the mean is kept as a secondary term. This is a
deliberate, opinionated choice: it optimises for robustness rather than for the
best single number.

## 4. Why ipSAE

ipTM is a whole-complex statistic: it asks how confident the model is about the
relative placement of two chains, averaged over everything. For a 60-residue
binder against a 300-residue target, the interface is a small fraction of the
pairs that contribute, and a well-folded monomer with a badly placed binder
still scores respectably.

ipSAE applies a PAE cutoff before averaging, so only residue pairs the model is
actually confident about contribute, and then takes the *maximum* over source
residues rather than the mean. It therefore answers a sharper question: "how
confident is the model about the best-placed residue of this chain relative to
the other?" For short binders that is much closer to what you want to know.

Three details matter and are implemented to match the reference definition:

* a pair contributes only when its PAE is strictly below the cutoff; nothing is
  clipped or reweighted;
* the score is a maximum over source residues, so it is a best-residue
  statistic, not an average;
* for a multi-chain target the maximum is taken over each chain pair separately.
  Pooling the target into one entity dilutes a design that binds one chain of a
  trimer, and that dilution has ruined real campaigns.

## 5. Deduplication: sequence identity is not fold identity

Sequence-design models produce many sequences for one backbone, and those
sequences often share only 60-80 % identity. Deduplicating by sequence
identity alone therefore leaves one scaffold occupying several slots in a
shortlist, and a shortlist that is really one design six times is a wasted
experiment.

`orthobinder` deduplicates twice: by sequence identity, and optionally by
fold-level C-alpha RMSD after superposition. The fold-level pass is deliberately
conservative: unequal-length comparisons must align over a minimum fraction of
both chains *and* pass an identity threshold, otherwise the pair is declared
different. Merging two genuinely different folds loses a design; counting one
fold twice only wastes a slot. Prefer the second error.

## 6. Multi-target conservation and pH, honestly

When a campaign must bind several variants of a target, the interface should
land on residues that are conserved across them. `orthobinder` computes that
fraction from alignments and surface accessibility - a model-free measurement.

pH is different, and the honest statement is short: **structure predictors do
not model pH**. The pH term in this package is the change in interface net
charge between two pH values, computed from a protonation model. It is a
relative ranking proxy for "does this interface's electrostatics change across
the pH range", not a prediction of pH-dependent affinity. That would need
explicit-solvent simulation or a pH-aware scoring function.

The pH term has two modes because campaigns mean opposite things by it:

* `minimise` - a binder that must work at any pH: any charge shift is a
  liability;
* `target` - a pH-switch binder: deviation from a target shift in *either*
  direction is bad, including too little sensitivity.

## 7. What this package does not do

* It does not predict affinity. ipSAE is a confidence filter, not an energy.
* It does not replace experimental validation, and nothing here has been
  validated against wet-lab data by this project.
* It does not compare backbone-only designs with all-atom designs. A
  backbone-only structure has systematically lower buried surface area and no
  hydrogen bonds; the table flags such rows instead of quietly mixing them in.
* It does not model pH, dynamics, solubility or expression.

## 8. The one-paragraph version

Generate with independent engines. Keep everything they produce. Rescore with a
model that never saw the design process, several seeds, worst seed wins. Add
geometry that no network can bias. Deduplicate by fold, not just by sequence.
And never, ever rank on the generator's opinion of itself.
