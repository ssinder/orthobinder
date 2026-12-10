"""orthobinder - orthogonal binder design pipeline.

The idea in one line: generate with several *independent* engines, rescore
with a model that is *not* the generator, and rank only what survives both.
A design that only its own generator believes is the most common way to lose
a binder campaign, and this package exists to make that failure mode visible.

Nothing in this package ships target structures, sequences or campaign
results: it is tooling only.
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
