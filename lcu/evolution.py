from typing import Callable
from abc import ABC, abstractmethod
import numpy as np
from scipy.linalg import expm
from qiskit.circuit.library import UnitaryGate, PauliEvolutionGate
from qiskit.quantum_info import SparsePauliOp, Operator
from qiskit.synthesis import LieTrotter

import sys
sys.path.append("..")
from qc_utils import get_LCU


class EvolutionStrategy(ABC):
    """Abstract interface for Hamiltonian evolution strategies."""

    @abstractmethod
    def power(self, A: np.ndarray, time: float) -> Operator:
        """
        Construct a powered time-evolution gate.

        Parameters
        ----------
        A : np.ndarray
            Hermitian matrix defining the system Hamiltonian.
        time : float
            Evolution time parameter.

        Returns
        -------
        Operator
            Operator representing U^power where U = exp(-i A time).
        """

        pass


class DenseMatrixEvolution(EvolutionStrategy):
    """
    Exact dense matrix-based time evolution.

    Parameters
    ----------
    None

    Notes
    -----
    Computes the unitary evolution operator exactly using matrix exponentiation.
    """

    def power(self, A: np.ndarray, time: float) -> Operator:
        """
        Construct exact evolution gate using matrix exponentiation.

        Parameters
        ----------
        A : np.ndarray
            Hermitian matrix defining the system Hamiltonian.
        time : float
            Evolution time parameter.

        Returns
        -------
        Gate
            Unitary gate implementing exp(-i A time).
        """

        U = expm(-1j * A * time)
        return Operator(U)


class PauliTrotterEvolution(EvolutionStrategy):
    """
    Trotterized evolution using Pauli decomposition.

    Parameters
    ----------
    pauli_decomposer : Callable[[np.ndarray], SparsePauliOp], optional
        Function to decompose a matrix into a SparsePauliOp representation.
    reps : int, optional
        Number of Trotter steps used in the Lie-Trotter approximation.
    """

    def __init__(
        self,
        pauli_decomposer: Callable[[np.ndarray], SparsePauliOp] = get_LCU,
        reps: int = 1,
    ):
        """
        Initialize the Pauli Trotter evolution strategy.

        Parameters
        ----------
        pauli_decomposer : Callable[[np.ndarray], SparsePauliOp], optional
            Function that converts a matrix into its Pauli decomposition
            as a SparsePauliOp (default is get_LCU).
        reps : int, optional
            Number of repetitions used in the Lie-Trotter product formula,
            controlling the approximation accuracy (default is 1).
        """

        self.pauli_decomposer = pauli_decomposer
        self.reps = reps

    def power(self, A: np.ndarray, time: float) -> Operator:
        """
        Construct Trotterized evolution gate.

        Parameters
        ----------
        A : np.ndarray
            Hermitian matrix defining the system Hamiltonian.
        time : float
            Evolution time parameter.

        Returns
        -------
        Gate
            Gate implementing an approximate evolution using Lie-Trotter
            decomposition of exp(-i A time * power).
        """

        H = self.pauli_decomposer(A)
        evo = PauliEvolutionGate(
            H,
            time=time,  
            synthesis=LieTrotter(reps=self.reps),
        )
        return Operator(evo)