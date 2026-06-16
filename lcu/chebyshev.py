import numpy as np
import math
import scipy as sp
import sys
sys.path.append("..")

from dataclasses import dataclass
from common import LCUTerm, LCUApproximation, prepare_state
from .evolution import EvolutionStrategy, DenseMatrixEvolution
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.quantum_info import Operator
from qiskit.circuit import Gate
from typing import Optional 
from problem import LinearSystemProblem
from qc_utils import make_gate

@dataclass
class ChebyshevConfig:
    max_j0: Optional[int] = None
    max_b: Optional[int] = None
    

def get_chebyshev_params(kappa: float, eps: float, d: int):
    """Small helper for the Chebyshev truncation parameters.

    Theory uses b = Theta((kappa*d)^2 log(kappa*d/eps)) and
    j0 = Theta(sqrt(b log(4b/eps))).  For small simulations, max_b is useful
    because the exact theoretical values become large quickly.
    """


    kd = kappa * d
    b_float = kd**2 * np.log(kd / eps)

    b = max(1, int(math.ceil(b_float)))
    j0 = max(0, int(math.ceil(np.sqrt(b * np.log(4 * b / eps)))))
    
    return j0, b



def _rescale_matrix(A: np.ndarray):
    """Return H=A/d and d=max row sparsity.

    In the CKS Chebyshev construction, H=A/d.  The value d is the maximum
    number of nonzero entries in a row.  The original code counted zeros;
    that is incorrect.
    """
    A = np.asarray(A, dtype=complex)
    assert A.ndim == 2 and A.shape[0] == A.shape[1], "A must be square"
    assert np.allclose(A.conj().T, A), "A must be Hermitian"
    assert np.max(np.abs(A)) <= 1 + 1e-12, "the largest absolute entry of the matrix A must be at most 1."

    N = A.shape[0]

    d = max([np.count_nonzero(A[i, :]) for i in range(N)])
    if d == 0:
        raise ValueError("A has no nonzero entries")

    H = A / d
    return H, d


def _directed_entry_sqrt_matrix(A: np.ndarray) -> np.ndarray:
    """Return directed amplitudes R[j,k] for the walk construction.

    We need conj(R[j,k]) * R[k,j] = A[j,k] for every Hermitian pair.
    NumPy's principal square root does not satisfy this for negative real
    off-diagonal entries, because conj(sqrt(a)) * sqrt(a) = |a| when a < 0.

    This routine chooses compatible square-root branches for each directed
    pair (j,k).  It handles the common Hermitian case with nonnegative real
    diagonal entries.  A negative diagonal entry cannot be represented by the
    simple one-state construction because conj(z) z is always nonnegative.
    """
    A = np.asarray(A, dtype=complex)
    N = A.shape[0]
    R = np.zeros_like(A, dtype=complex)

    for j in range(N):
        for k in range(j, N):
            a = A[j, k]
            if np.isclose(a, 0.0):
                continue

            if j == k:
                if abs(a.imag) > 1e-12 or a.real < -1e-12:
                    raise ValueError(
                        "This simple walk-state construction requires nonnegative real diagonal entries."
                    )
                R[j, j] = np.sqrt(max(a.real, 0.0))
                
            else:
                # Pick one branch for the upper-triangular directed entry.
                R[j, k] = np.sqrt(np.conjugate(a))
                # Pick the lower-triangular branch so that
                # conj(R[j,k]) * R[k,j] = A[j,k].
                R[k, j] = a / np.conjugate(R[j, k])
            

    return R


def _build_isometry(A: np.ndarray, d: int) -> Operator:
    """Build T = sum_j |psi_j><j| as a rectangular matrix.

    |psi_j> lives in C^(2N) tensor C^(2N), so T has shape (4N^2, N).
    """
    A = np.asarray(A, dtype=complex)
    N = A.shape[0]
    walk_dim_one = 2 * N
    walk_dim = walk_dim_one * walk_dim_one

    T = np.zeros((walk_dim, N), dtype=complex)
    directed_sqrt = _directed_entry_sqrt_matrix(A)

    for j in range(N):
        psi_second = np.zeros(walk_dim_one, dtype=complex)
        nonzero_cols = np.where(~np.isclose(A[j, :], 0.0))[0]

        for k in nonzero_cols:
            psi_second[k] += directed_sqrt[j, k]
            psi_second[k + N] += np.sqrt(max(0.0, 1.0 - np.abs(A[j, k])))

        psi_second /= np.sqrt(d)

        # |psi_j> = |j> tensor psi_second.
        psi = np.kron(np.eye(walk_dim_one, dtype=complex)[j], psi_second)
        T[:, j] = psi

    return Operator(T)


def _complete_isometry_to_unitary(T: Operator) -> Operator:
    """
    Complete T, shape (D,N), to a full unitary U=[T T_perp].
    """
    
    D, N = T.data.shape

    gram = T.adjoint() @ T
    if not np.allclose(gram.data, np.eye(N)):
        raise ValueError("T is not an isometry")

    # Null space of T gives the orthogonal component
    T_perp_data = sp.linalg.null_space(T.adjoint().data)

    if T_perp_data.shape[1] != D - N:
        raise ValueError("Unexpected null-space dimension")
    
    U = np.hstack([T.data, T_perp_data])
    U = Operator(U)

    if not U.is_unitary():
        raise ValueError("U is not unitary")

    return U


def _build_swap_operator(N: int) -> Operator:
    """Build S|a,b> = |b,a> on C^(2N) tensor C^(2N)."""
    dim = 2 * N
    total_dim = dim * dim
    S = np.zeros((total_dim, total_dim), dtype=complex)

    for a in range(dim):
        for b in range(dim):
            input_index = a * dim + b
            output_index = b * dim + a
            S[output_index, input_index] = 1.0

    return Operator(S)


def _build_walk_operator(A: np.ndarray, d: int) -> Operator:
    """Build W = S(2TT^dagger - I)."""
    A = np.asarray(A, dtype=complex)
    N = A.shape[0]

    T = _build_isometry(A, d=d)
    S = _build_swap_operator(N)
    walk_dim = 4 * N * N

    projector = T.data @ T.adjoint().data
    reflection = 2.0 * projector - np.eye(walk_dim, dtype=complex)
    W = S.data @ reflection
    return Operator(W)



def get_chebyshev_LCU(
        problem: LinearSystemProblem,
        chebyshev_config: ChebyshevConfig,
) -> LCUApproximation:
    
    A = problem.A
    H, d = _rescale_matrix(A=A)
    kappa = problem.kappa 
    eps = problem.epsilon 
    
    j0, b = get_chebyshev_params(kappa=kappa, eps=eps, d=d)
    
    j0 = np.min(j0, chebyshev_config.max_j0)
    b = np.min(b, chebyshev_config.max_b)

    num_terms = j0 + 1 

    j_values = np.arange(j0 + 1)
    alphas = (4.0 / d) * sp.stats.binom.sf(b + j_values, 2 * b, 0.5)
    W = _build_walk_operator(A=A, d=d)

    lcu_terms = []
    for j in range(num_terms):
        
        alpha = alphas[j]
        phase = (-1)**j
        unitary = phase * W.power(2*j + 1)

        lcu_terms.append(LCUTerm(alpha=alpha, unitary=unitary, label=f" W({2*j+1})"))

    return LCUApproximation(method="chebyshev", terms=lcu_terms)


def get_chebyshev_select_operator(lcu_approximation: LCUApproximation):

    num_terms = len(lcu_approximation.terms)
    
    if num_terms < 1:
        raise ValueError("num_terms must be positive")
    

    n_coeffs = math.ceil(np.log2(num_terms))
    n_walk = lcu_approximation.terms[0].unitary.num_qubits

    control_dim = 2**n_coeffs
    walk_dim = 2**n_walk 
    total_dim = control_dim * walk_dim
    select = np.zeros((total_dim, total_dim), dtype=complex)

    I = np.eye(2**n_walk, dtype=complex)

    for j in range(control_dim):
        row = slice(j * walk_dim, (j + 1) * walk_dim)
        if j < num_terms:
            block = lcu_approximation.terms[j].unitary
        else:
            # These states have zero amplitude after state_prep_coeff, but using
            # identity keeps SELECT unitary on the full padded control space.
            block = I
        select[row, row] = block

    return Operator(select)

def get_chebyshev_circuit(problem: LinearSystemProblem, chebyshev_config: ChebyshevConfig) -> QuantumCircuit:

    N = problem.A.shape[0]
    n_sys = problem.n_system_qubits

    H, d = _rescale_matrix(A=problem.A)

    walk_dim = 4*N*N
    n_anc = math.ceil(np.log2(4*N))
    
    lcu_approximation = get_chebyshev_LCU(problem=problem, chebyshev_config=chebyshev_config)
    num_terms = len(lcu_approximation.terms)

    n_coeffs = math.ceil(np.log2(num_terms))

    U_T_operator = _complete_isometry_to_unitary(_build_isometry(A=problem.A, d=d))
    U_T_gate = make_gate(U_T_operator, label="U_T")

    select_operator = get_chebyshev_select_operator(lcu_approximation=lcu_approximation)
    select_gate = make_gate(select_operator, label="SELECT")

    prepare_b = prepare_state(state=problem.b, label="Prep|b>")


    alphas = [np.sqrt(term.alpha) for term in lcu_approximation.terms]
    state_alpha = np.zeros(2**n_coeffs)
    state_alpha[:num_terms] = alphas

    prepare_coeff = prepare_state(state=state_alpha, label="Prep|alpha>")
 
    n_total = n_coeffs + n_sys + n_anc 

    coeff_reg = QuantumRegister(n_coeffs, "coeff") 
    sys_reg = QuantumRegister(n_sys, "sys") 
    anc_reg = QuantumRegister(n_anc, "anc") 
    
    all_qubits = list(range(n_total))
    coeff_qubits = all_qubits[:n_coeffs]
    sys_qubits = all_qubits[n_coeffs: n_coeffs+n_sys]
    anc_qubits = all_qubits[n_coeffs+n_sys: n_total]

    qc = QuantumCircuit(coeff_reg, sys_reg, anc_reg)

    qc.append(prepare_b, sys_qubits)
    qc.barrier()
    qc.append(prepare_coeff, coeff_qubits)
    qc.append(U_T_gate, sys_qubits + anc_qubits)
    qc.barrier()
    qc.append(select_gate, sys_qubits + anc_qubits + coeff_qubits)
    qc.barrier()
    qc.append(U_T_gate.inverse(), sys_qubits + anc_qubits)
    qc.append(prepare_coeff.inverse(), coeff_qubits)
    

    return qc