# CKS Quantum Linear Systems Algorithm

This repository contains an experimental Python/Qiskit implementation of the Childs--Kothari--Somma (CKS) quantum algorithm for the Quantum Linear Systems Problem (QLSP).

The project explores two LCU-based approximations of $A^{-1}$:

1. **Fourier approach**: approximates $A^{-1}$ using Hamiltonian evolutions $e^{-iAt}$.
2. **Chebyshev approach**: approximates $A^{-1}$ using odd Chebyshev polynomials implemented through powers of a quantum walk operator.

The code is a research prototype for small matrix simulations. It is not intended to be production-grade or scalable yet.

## Background

The QLSP asks for a quantum state proportional to the solution of

```text
A x = b
```

rather than the full classical vector `x`.

Here, `A` is assumed to be Hermitian, square, and of dimension (2^n), so that it can be represented on an `n`-qubit system register.

The CKS algorithm avoids high-precision phase estimation by approximating $A^{-1}$ directly as a linear combination of simpler unitary operations. Conceptually:

```text
prepare |b>
prepare coefficient superposition
apply SELECT over LCU terms
unprepare coefficient superposition
postselect / amplify success branch
```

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

## Main files

### `problem.py`

Defines the `LinearSystemProblem` dataclass.

It stores the matrix `A`, vector `b`, target precision `epsilon`, and condition number `kappa`. It also validates that the matrix is square, Hermitian, power-of-two dimensional, and compatible with `b`.

### `common.py`

Contains shared LCU abstractions:

* `LCUTerm`
* `LCUApproximation`
* `prepare_state`

An LCU term has the form:

```python
LCUTerm(alpha, unitary, label)
```

where `alpha` is the coefficient and `unitary` is the corresponding Qiskit `Operator`.

### `qc_utils.py`

Contains Qiskit helper functions for converting matrices, operators, and circuits into gates or controlled gates.

### `utils.py`

Contains small numerical helpers such as normalization, Hermitian checks, and power-of-two checks.

### `lcu/evolution.py`

Defines Hamiltonian evolution methods used by the Fourier approach.

Current strategies:

* `DenseMatrixEvolution`
* `PauliTrotterEvolution`

Dense evolution is best for small simulations. It does not scale.

### `lcu/fourier.py`

Implements the Fourier LCU approximation.

Important functions:

* `get_fourier_params`
* `get_fourier_LCU`
* `get_fourier_select_operator`
* `get_fourier_circuit`

The Fourier terms are based on evolutions of the form:

```text
exp(-i A t)
```

These act directly on the system register.

### `lcu/chebyshev.py`

Implements the Chebyshev/quantum-walk LCU approximation.

Important functions:

* `get_chebyshev_params`
* `_rescale_matrix`
* `_build_isometry`
* `_build_swap_operator`
* `_build_walk_operator`
* `get_chebyshev_LCU`
* `get_chebyshev_select_operator`
* `get_chebyshev_circuit`

Unlike the Fourier case, the Chebyshev terms act on an enlarged walk space. Therefore, the Chebyshev circuit uses `coeff`, `sys`, and `anc` registers.

## Notebooks

The `notebooks/` folder contains small tests:

* `test_fourier.ipynb`: tests the Fourier LCU circuit.
* `test_chebyshev.ipynb`: tests the Chebyshev walk-based circuit.

Both notebooks compare the postselected quantum output with the normalized classical solution:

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
Fourier LCU terms: alpha_jk * exp(-i A t_jk)
        |
        v
PREP_alpha -> SELECT -> PREP_alpha_dagger
        |
        v
postselect coefficient register
```

The Fourier unitaries act directly on the system register.

### Chebyshev approach

```text
LinearSystemProblem
        |
        v
rescale A by sparsity d
        |
        v
build walk operator W
        |
        v
Chebyshev LCU terms: alpha_j * W^(2j+1)
        |
        v
PREP_b -> PREP_alpha -> T -> SELECT(W powers) -> T_dagger -> PREP_alpha_dagger
        |
        v
postselect coefficient and ancilla registers
```

The Chebyshev unitaries act on the enlarged walk space.

## Current limitations

* The implementation uses dense matrices in several places.
* The circuits are intended only for small examples.
* Full amplitude amplification is not implemented yet.
* The Fourier and Chebyshev circuits have different register structures.
* The Chebyshev walk is built directly from a dense matrix, not sparse-access oracles.
* The project currently uses direct imports and notebook path manipulation.

## References

* Andrew M. Childs, Robin Kothari, and Rolando D. Somma, *Quantum algorithm for systems of linear equations with exponentially improved dependence on precision*, arXiv:1511.02306.
* Harrow, Hassidim, and Lloyd, *Quantum algorithm for linear systems of equations*, Physical Review Letters, 2009.
