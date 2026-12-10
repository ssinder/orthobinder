# Quickstart

## The whole pipeline, no GPU

```bash
python examples/quickstart/demo.py --run-dir /tmp/quickstart
```

This needs no GPU, no network and no design engine installed, and it takes a
few seconds. It writes a synthetic target and two engine output directories in
exactly the layout BindCraft and Boltz-2 produce, then runs the real pipeline
over them - the real parsers, the real scoring, the real ranking - printing
every command it runs:

```
init → prep → collect → merge → score → rank → export → check
```

Three designs come out, and the ranking separates them for reasons the table
makes visible: the generator's favourite is not the independent model's
favourite, and a design the generator is perfectly happy with turns out to touch
nothing at all.

The source is [examples/quickstart](https://github.com/ssinder/orthobinder/tree/main/examples/quickstart).

## A real campaign

```bash
orthobinder init runs/demo --target target.pdb --name demo \
    --chains A --hotspots A:56,A:45 --lengths 65,100
orthobinder prep runs/demo
orthobinder doctor                 # is this machine able to run the engines?
orthobinder design runs/demo --engine bindcraft-v1 --num-designs 50   # dry run
orthobinder collect runs/demo
orthobinder rescore runs/demo --model boltz2 --seeds 1,2,3 --execute
orthobinder merge runs/demo --model boltz2
orthobinder score runs/demo
orthobinder multitarget runs/demo --ph-a 5.0 --ph-b 9.0
orthobinder rank runs/demo --top 20 --fold-rmsd 2.0
orthobinder export runs/demo
orthobinder check runs/demo/submit
```

Every command that spends GPU time is a **dry run by default**; `--execute` is
required to start anything. On a cluster, plan on the login node and run one
command per job - see [Running on SLURM](slurm.md).

## What a run looks like

```
runs/demo/
├── run.yaml              the configuration, machine-read and versioned
├── target/               cleaned target, variants, recorded facts
├── design/<engine>/      raw generator output, never modified
├── rescore/<model>/      raw rescorer output, never touches the generator
├── tables/               designs.csv, ranked.csv
├── submit/               ranked.csv, submission.fasta, structures, config
└── logs/                 one log per job
```

Generator output is immutable and rescoring writes its own tables, so a design
can be re-scored with another model without re-running the expensive part.
