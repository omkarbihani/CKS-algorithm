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
class FourierConfig:
    max_J: Optional[int] = None
    max_K: Optional[int] = None
    evolution_strategy: EvolutionStrategy = DenseMatrixEvolution()


def get_fourier_params(kappa: float, eps: float):

    J = math.ceil((kappa/eps) * np.log(kappa/eps))
    K = math.ceil(kappa*np.log(kappa/eps))
    dy = eps/(np.sqrt(np.log(kappa/eps)))
    dz = 1 / (kappa * np.sqrt(np.log(kappa/eps)))

    return  J, K, dy, dz 


def get_fourier_LCU(
        problem: LinearSystemProblem,
        fourier_config: FourierConfig,
) -> LCUApproximation:
    
    A = problem.A
    kappa = problem.kappa 
    eps = problem.epsilon 
    
    J, K, dy, dz = get_fourier_params(kappa, eps)
    
    J = np.min(J, fourier_config.max_J)
    K = np.min(K, fourier_config.max_K)

    evolution = fourier_config.evolution_strategy

    lcu_terms = []

    for j in range(J):
        yj = j * dy

        for k in range(-K, K + 1):
            zk = k * dz

            if zk == 0:
                continue

            alpha = dy * dz * abs(zk) * np.exp(-(zk * zk) / 2) / np.sqrt(2 * np.pi)
            t = yj * zk
            phase = 1j * np.sign(zk)

            unitary = phase * evolution.power(A=A, time=t)
            lcu_terms.append(LCUTerm(alpha=alpha, unitary=unitary, label=f"e ^ (-i A {t})"))

    return LCUApproximation(method="fourier", terms=lcu_terms)


def get_fourier_select_operator(lcu_approximation: LCUApproximation):

    num_terms = len(lcu_approximation.terms)
    
    if num_terms < 1:
        raise ValueError("num_terms must be positive")
    

    n_coeffs = math.ceil(np.log2(num_terms))
    n_sys = lcu_approximation.terms[0].unitary.num_qubits

    control_dim = 2**n_coeffs
    system_dim = 2**n_sys 
    total_dim = control_dim * system_dim
    select = np.zeros((total_dim, total_dim), dtype=complex)

    I = np.eye(2**n_sys, dtype=complex)

    for j in range(control_dim):
        row = slice(j * system_dim, (j + 1) * system_dim)
        if j < num_terms:
            block = lcu_approximation.terms[j].unitary
        else:
            # These states have zero amplitude after state_prep_coeff, but using
            # identity keeps SELECT unitary on the full padded control space.
            block = I
        select[row, row] = block

    return Operator(select)

def get_fourier_circuit(problem: LinearSystemProblem, fourier_config: FourierConfig) -> QuantumCircuit:

    lcu_approximation = get_fourier_LCU(problem=problem, fourier_config=fourier_config)
    num_terms = len(lcu_approximation.terms)

    n_coeffs = math.ceil(np.log2(num_terms))

    select_operator = get_fourier_select_operator(lcu_approximation=lcu_approximation)
    select_gate = make_gate(select_operator, label="SELECT")

    prepare_b = prepare_state(state=problem.b, label="Prep|b>")

    alphas = [np.sqrt(term.alpha) for term in lcu_approximation.terms]
    state_alpha = np.zeros(2**n_coeffs)
    state_alpha[:num_terms] = alphas

    prepare_coeff = prepare_state(state=state_alpha, label=r"V")
    prepare_coeff_dagger = make_gate(prepare_coeff.inverse(), label=r"V_dagger") 
    


    n_sys = lcu_approximation.terms[0].unitary.num_qubits
    n_total = n_coeffs + n_sys 

    coeff_reg = QuantumRegister(n_coeffs, "coeff") 
    sys_reg = QuantumRegister(n_sys, "sys") 
    
    all_qubits = list(range(n_total))
    coeff_qubits = all_qubits[:n_coeffs]
    sys_qubits = all_qubits[n_coeffs:]

    qc = QuantumCircuit(coeff_reg, sys_reg)
    
    qc.append(prepare_b, sys_qubits)
    qc.barrier()

    qc.append(prepare_coeff, coeff_qubits)
    qc.barrier()

    qc.append(select_gate, sys_qubits + coeff_qubits)
    qc.barrier()

    qc.append(prepare_coeff_dagger, coeff_qubits)

    return qc
