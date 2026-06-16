# CKS Quantum Linear Systems Algorithm

This repository contains an experimental Python/Qiskit implementation of the Childs--Kothari--Somma (CKS) quantum algorithm for the Quantum Linear Systems Problem (QLSP). The code explores two LCU-based approaches to approximating the inverse of a Hermitian matrix \(A\):

1. a **Fourier approach**, where \(A^{-1}\) is approximated by a linear combination of Hamiltonian evolutions \(e^{-iAt}\), and
2. a **Chebyshev approach**, where \(A^{-1}\) is approximated by a linear combination of odd Chebyshev polynomials implemented through powers of a quantum walk operator.

The goal is not yet a production-grade implementation. The current code is primarily a research/simulation prototype for understanding the block-encoding and LCU structure of the CKS algorithm on small matrices.

## Background

The quantum linear systems problem asks for a quantum state proportional to the solution of

```text
A x = b
```

rather than the full classical vector `x`. In this project, the input matrix `A` is assumed to be Hermitian, square, and of dimension \(2^n\), so that it can be represented on an `n`-qubit system register.

The CKS algorithm avoids the high precision cost of phase estimation used in HHL by approximating \(A^{-1}\) directly as a linear combination of easier-to-implement unitary operations. Conceptually, the algorithm has the form:

```text
prepare |b>
prepare coefficient superposition
apply SELECT over LCU terms
unprepare coefficient superposition
postselect / amplify success branch
```

The paper gives two decompositions of \(A^{-1}\): one using Fourier/Hamiltonian simulation terms and one using Chebyshev polynomial terms implemented by a quantum walk.

## Repository layout

```text
|
|-- common.py
|-- problem.py
|-- qc_utils.py
|-- utils.py
|-- README.md
|-- tex/
|-- lcu/
|   |-- evolution.py
|   |-- fourier.py
|   `-- chebyshev.py
`-- notebooks/
    |-- test_fourier.ipynb
    `-- test_chebyshev.ipynb
```

### `problem.py`

Defines the `LinearSystemProblem` dataclass.

This class stores:

- `A`: the Hermitian system matrix,
- `b`: the right-hand-side vector,
- `epsilon`: target approximation precision,
- `kappa`: condition number or condition-number estimate.

It validates that:

- `A` is square,
- `A` and `b` have compatible dimensions,
- the dimension of `A` is a power of two,
- `A` is Hermitian,
- `b` is normalized.


### `common.py`

Contains simple shared abstractions:

- `LCUTerm`: one term in a linear combination of unitaries,
- `LCUApproximation`: a collection of LCU terms associated with a method name,
- `prepare_state`: helper for building Qiskit state-preparation gates.

The central object is:

```python
LCUTerm(alpha, unitary, label)
```

where `alpha` is the positive LCU coefficient and `unitary` is the corresponding Qiskit `Operator`.

### `qc_utils.py`

Contains Qiskit helper functions:

- `get_LCU(obj)`: converts matrices/circuits/operators into a Pauli decomposition using `SparsePauliOp`,
- `make_gate(obj)`: converts a unitary matrix/operator/circuit into a Qiskit gate,
- `make_control_gate(obj)`: creates a controlled version of a gate.

These utilities are used by both the Fourier and Chebyshev implementations.

### `utils.py`

Contains basic numerical utilities:

- `is_power_of_two`,
- `normalize_state`,
- `check_hermitian`.

### `lcu/evolution.py`

Defines the Hamiltonian evolution interface used by the Fourier approach.

Available strategies:

- `DenseMatrixEvolution`: computes \(e^{-iAt}\) directly using dense matrix exponentiation,
- `PauliTrotterEvolution`: decomposes `A` into Pauli terms and applies a Trotterized evolution circuit.

For small simulations, `DenseMatrixEvolution` is the simplest and most stable choice. For larger experiments, dense matrix exponentiation will become impractical.

### `lcu/fourier.py`

Implements the Fourier-based LCU approximation.

Main components:

- `FourierConfig`: configuration for truncating the Fourier expansion,
- `get_fourier_params(kappa, eps)`: computes discretization/truncation parameters,
- `get_fourier_LCU(problem, fourier_config)`: builds the Fourier LCU terms,
- `get_fourier_select_operator(lcu_approximation)`: builds the block-diagonal SELECT operator,
- `get_fourier_circuit(problem, fourier_config)`: builds the full PREP/SELECT/PREP† circuit.

The Fourier terms have the form:

```text
alpha_{j,k} * phase_k * exp(-i A t_{j,k})
```

where the evolution unitary acts only on the system register.

### `lcu/chebyshev.py`

Implements the Chebyshev/quantum-walk-based LCU approximation.

Main components:

- `ChebyshevConfig`: configuration for truncating the Chebyshev expansion,
- `get_chebyshev_params(kappa, eps, d)`: computes Chebyshev truncation parameters,
- `_rescale_matrix(A)`: computes the sparsity `d` and rescales `A` as `H = A / d`,
- `_build_isometry(A, d)`: constructs the walk isometry `T`,
- `_build_swap_operator(N)`: constructs the swap operator on the walk space,
- `_build_walk_operator(A, d)`: constructs the walk operator `W`,
- `get_chebyshev_LCU(problem, chebyshev_config)`: builds the Chebyshev LCU terms,
- `get_chebyshev_select_operator(lcu_approximation)`: builds SELECT over powers of `W`,
- `get_chebyshev_circuit(problem, chebyshev_config)`: builds the Chebyshev block-encoding circuit.

Unlike the Fourier approach, the Chebyshev unitaries do not act only on the original system register. They act on an enlarged walk space built from the system and ancilla registers. This is why the Chebyshev circuit has `coeff`, `sys`, and `anc` registers.

### `notebooks/`

The notebooks provide small numerical tests:

- `test_fourier.ipynb`: builds and postselects the Fourier LCU circuit,
- `test_chebyshev.ipynb`: builds and postselects the Chebyshev walk-based circuit.

Both notebooks compare the postselected quantum output against the normalized classical solution:

```python
x = np.linalg.solve(A, b)
x = x / np.linalg.norm(x)
```


## Minimal Fourier example

```python
import sys
sys.path.append("cks")

import numpy as np
from problem import LinearSystemProblem
from lcu.fourier import FourierConfig, get_fourier_circuit

A = np.array([
    [-1.5, 0.8],
    [ 0.8, 1.5],
])

b = np.array([1, 0])

problem = LinearSystemProblem(
    A=A,
    b=b,
    epsilon=0.2,
    kappa=np.linalg.cond(A),
)

config = FourierConfig(
    max_J=10,
    max_K=10,
)

qc = get_fourier_circuit(problem, config)
qc.draw()
```

## Minimal Chebyshev example

```python
import sys
sys.path.append("cks")

import numpy as np
from problem import LinearSystemProblem
from lcu.chebyshev import ChebyshevConfig, get_chebyshev_circuit

A = np.array([
    [1.5, 0.8],
    [0.8, 1.5],
]) / 1.5

b = np.array([1, 0])

problem = LinearSystemProblem(
    A=A,
    b=b,
    epsilon=0.2,
    kappa=np.linalg.cond(A),
)

config = ChebyshevConfig(
    max_j0=3,
    max_b=20,
)

qc = get_chebyshev_circuit(problem, config)
qc.draw()
```

## Conceptual flow

### Fourier approach

```text
LinearSystemProblem
        |
        v
get_fourier_LCU
        |
        v
LCU terms: alpha_jk * exp(-i A t_jk)
        |
        v
PREP_alpha -> SELECT -> PREP_alpha†
        |
        v
postselect coefficient register on |0...0>
```

In this approach, the LCU unitaries act directly on the system register.

### Chebyshev approach

```text
LinearSystemProblem
        |
        v
rescale A by sparsity d
        |
        v
build walk isometry T and walk operator W
        |
        v
LCU terms: alpha_j * (-1)^j * W^(2j+1)
        |
        v
PREP_b -> PREP_alpha -> U_T -> SELECT(W powers) -> U_T† -> PREP_alpha†
        |
        v
postselect coefficient and ancilla registers
```

In this approach, the LCU unitaries act on the enlarged walk space, not just on the system register.

## Current limitations

This repository is a prototype. The following points are important:

1. **The implementation is dense-matrix heavy.** Many operators are explicitly constructed as matrices. This is acceptable for small examples but does not scale.

2. **The CKS theory has asymptotic parameters.** Directly using theoretical values of `J`, `K`, `b`, and `j0` can generate very large circuits. The config caps are useful for small demonstrations.

3. **There is no full amplitude amplification layer yet.** The notebooks inspect the postselected success branch. This is suitable for validation, but it is not the complete success-amplified algorithm.

4. **The Fourier and Chebyshev circuits have different register structures.** Fourier acts on `coeff + sys`; Chebyshev acts on `coeff + sys + anc` because the walk operator lives in an enlarged Hilbert space.

5. **The Chebyshev walk construction assumes a simplified dense-oracle model.** It builds the walk operator directly from the matrix `A`, rather than from sparse-access black-box oracles.

6. **The project currently uses direct imports and notebook path manipulation.** This is fine for experimentation, but packaging the project properly would require replacing `sys.path.append` usage with package-relative imports.


## References

- Andrew M. Childs, Robin Kothari, and Rolando D. Somma, *Quantum algorithm for systems of linear equations with exponentially improved dependence on precision*, arXiv:1511.02306.
- Harrow, Hassidim, and Lloyd, *Quantum algorithm for linear systems of equations*, Physical Review Letters, 2009.