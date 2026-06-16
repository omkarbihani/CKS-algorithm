import numpy as np
from utils import normalize_state, check_hermitian, is_power_of_two
from dataclasses import dataclass


@dataclass
class LinearSystemProblem:
    """
    Representation of a linear system problem of the form Ax = b,
    tailored for quantum algorithms such as HHL.

    Parameters
    ----------
    A : np.ndarray
        A square Hermitian matrix representing the system operator.
        Its dimension must be a power of 2.
    b : np.ndarray
        Right-hand side vector representing the quantum state |b⟩.
        It will be normalized automatically.
    metadata : Dict[str, Any], optional
        Optional dictionary for storing additional problem-specific
        information.

    Raises
    ------
    ValueError
        If A is not a square matrix.
    ValueError
        If dimensions of A and b are incompatible.
    ValueError
        If the dimension of A is not a power of 2.
    ValueError
        If A is not Hermitian within the specified tolerance.
    """

    A: np.ndarray
    b: np.ndarray
    epsilon: float
    kappa: float

    def __post_init__(self):
        """
        Validate and preprocess inputs after initialization.

        Converts inputs to complex numpy arrays, normalizes the
        vector b, and validates structural and physical constraints
        required for quantum linear system algorithms.

        Raises
        ------
        ValueError
            If A is not a square matrix.
        ValueError
            If dimensions of A and b do not match.
        ValueError
            If the dimension of A is not a power of 2.
        ValueError
            If A is not Hermitian within the specified tolerance.
        """

        self.A = np.asarray(self.A, dtype=complex)
        self.b = normalize_state(np.asarray(self.b, dtype=complex))

        if self.A.ndim != 2 or self.A.shape[0] != self.A.shape[1]:
            raise ValueError("A must be a square matrix.")
        if self.A.shape[0] != self.b.shape[0]:
            raise ValueError("Dimensions of A and b do not match.")
        if not is_power_of_two(self.A.shape[0]):
            raise ValueError("Dimension of A must be a power of 2.")
        check_hermitian(self.A)

    @property
    def n_system_qubits(self) -> int:
        """
        Number of qubits required to represent the system.

        This is determined as log2 of the dimension of matrix A.

        Returns
        -------
        int
            Number of qubits needed to encode the system size.
        """

        return int(np.log2(self.A.shape[0]))