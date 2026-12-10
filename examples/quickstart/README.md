# Quickstart: the whole pipeline, no GPU

```bash
python examples/quickstart/demo.py --run-dir /tmp/quickstart
```

This runs every stage of the pipeline on synthetic data. It needs no GPU, no
network and no design engine installed, and it takes a few seconds.

## What it actually does

It writes a synthetic target and two engine output directories in exactly the
layout the real engines produce:

* a BindCraft shard with `mpnn_design_stats.csv` and relaxed structures,
* a Boltz-2 prediction directory with confidence JSON and PAE matrices.

Then it runs the real pipeline over them - the real parsers, the real scoring,
the real ranking - and prints every command it runs, so the tour doubles as a
worked example of the CLI:

```
init → prep → collect → merge → score → rank → export → check
```

## What to look at

Three designs are produced, and the ranking separates them for reasons the
table makes visible:

| Design | What the generator says | What the independent model says |
|---|---|---|
| `demo_l12_s1` | its favourite (highest i_pTM) | best ipSAE, real interface |
| `demo_l14_s2` | lower i_pTM | weaker ipSAE |
| `demo_l16_s3` | same i_pTM as the second | no interface at all |

The last one is the point: the generator is perfectly happy with it, and it
touches nothing. Geometry and the independent model both say so.

The run ends with `orthobinder check`, which verifies that the exported
submission is self-consistent - FASTA and table agree row by row, ranks have no
gaps, one structure per design.

## Nothing here is real

The structures are generated from a fixed sequence pattern and the numbers are
chosen to make the ranking interesting. No real target, sequence or campaign
data is involved.
