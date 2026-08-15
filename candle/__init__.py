"""CANDLE: Consciousness-Adjacent Numerical Diagnostics for Language-model Evaluation.

Phase 1: shared perturbation engine + LLM-PCI head.

These are consciousness-*relevant* structural indices (necessary-condition
probes), never claims of "consciousness detected".
"""

__version__ = "0.1.0"

from candle.lz76 import lz76_complexity, lz76_normalized  # noqa: F401
from candle.pci import binarize, casali_pci, delta_matrix, pci_from_traces  # noqa: F401
from candle.stats import bootstrap_ci  # noqa: F401

# candle.engine is torch-dependent and imported lazily by consumers.
