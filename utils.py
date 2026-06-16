import numpy as np

def is_power_of_two(n: int) -> bool:
    """
    Check if an integer is a power of two.

    Parameters
    ----------
    n : int
        Integer to be checked.

    Returns
    -------
    bool
        True if n is a power of two, otherwise False.
    """

    return n > 0 and (n & (n - 1)) == 0


def normalize_state(vec: np.ndarray) -> np.ndarray:
    """
    Normalize a vector to unit norm.

    Parameters
    ----------
    vec : np.ndarray
        Input vector representing a quantum state.

    Returns
    -------
    np.ndarray
        Normalized vector with unit Euclidean norm.

    Raises
    ------
    ValueError
        If the input vector has zero norm.
    """

    vec = np.asarray(vec, dtype=complex).flatten()
    norm = np.linalg.norm(vec)
    if norm == 0:
        raise ValueError("State vector cannot be zero.")
    return vec / norm


def check_hermitian(a: np.ndarray, atol: float = 1e-10) -> None:
    """
    Validate that a matrix is Hermitian.

    Parameters
    ----------
    a : np.ndarray
        Matrix to be checked.
    atol : float, optional
        Absolute tolerance for Hermiticity check (default is 1e-10).

    Raises
    ------
    ValueError
        If the matrix is not Hermitian within the specified tolerance.
    """

    if not np.allclose(a, a.conj().T, atol=atol):
        raise ValueError("HHL requires a Hermitian matrix A in this framework.")