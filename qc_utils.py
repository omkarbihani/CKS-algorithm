import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, SparsePauliOp
from qiskit.circuit import Gate

def get_LCU(obj) -> SparsePauliOp:
    """
    Convert an object to a Linear Combination of Unitaries (LCU).

    Parameters
    ----------
    obj : np.ndarray or QuantumCircuit or SparsePauliOp or Operator
        Input object representing an operator.

    Returns
    -------
    SparsePauliOp
        Equivalent operator expressed as a linear combination of Pauli terms.

    Raises
    ------
    TypeError
        If the input type is not supported.
    """

    if isinstance(obj, np.ndarray):
        return SparsePauliOp.from_operator(Operator(obj))

    if isinstance(obj, QuantumCircuit):
        return SparsePauliOp.from_operator(Operator.from_circuit(obj))

    if isinstance(obj, (SparsePauliOp, Operator)):
        return SparsePauliOp.from_operator(obj)

    raise TypeError(
        "Input must be of type np.ndarray, QuantumCircuit, SparsePauliOp, or Operator."
    )


def make_gate(obj, label=None) -> Gate:
    """
    Convert an object into a Qiskit gate.

    Parameters
    ----------
    obj : QuantumCircuit or np.ndarray or Operator or SparsePauliOp or Gate
        Input object representing a quantum operation.
    label : str, optional
        Name assigned to the resulting gate.

    Returns
    -------
    Gate
        Gate representation of the input object.

    Raises
    ------
    ValueError
        If the input represents a non-unitary operator.
    TypeError
        If the input type is not supported.
    """

    if isinstance(obj, QuantumCircuit):
        return obj.to_gate(label=label)

    if isinstance(obj, (np.ndarray, Operator, SparsePauliOp)):
        op = Operator(obj)
        if not op.is_unitary():
            raise ValueError("Input object must be a unitary matrix.")

        qc = QuantumCircuit(op.num_qubits)
        qc.unitary(op, list(range(op.num_qubits)))
        return qc.to_gate(label=label)

    if isinstance(obj, Gate):
        if label:
            obj.name = label
        return obj

    raise TypeError(
        "Input must be of type QuantumCircuit, np.ndarray, Operator, SparsePauliOp, Pauli, or Gate."
    )


def make_control_gate(obj, num_ctrl_qubits=1, label=None) -> Gate:
    """
    Create a controlled version of a quantum gate.

    Parameters
    ----------
    obj : QuantumCircuit or np.ndarray or Operator or SparsePauliOp or Gate
        Input object representing a quantum operation.
    num_ctrl_qubits : int, optional
        Number of control qubits to add (default is 1).
    label : str, optional
        Name assigned to the controlled gate.

    Returns
    -------
    Gate
        Controlled gate derived from the input object.
    """

    gate = make_gate(obj)
    return gate.control(num_ctrl_qubits, label=label)