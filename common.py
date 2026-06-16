import numpy as np
from dataclasses import dataclass
from typing import Sequence
from qiskit.circuit.library import StatePreparation
from qiskit.quantum_info import Operator
from qc_utils import make_gate


@dataclass
class LCUTerm:
    alpha: float
    unitary: float
    label: str


@dataclass
class LCUApproximation:
    method: str
    terms: list[LCUTerm]


def prepare_state(state: Sequence[complex], label: str = "Prep|state>"):
    state_prep = StatePreparation(state, normalize=True)
    return make_gate(Operator(state_prep), label=label)


