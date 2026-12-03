"""Circuit blocks with their selected definitions, and `lower_qiskit`, which builds their Qiskit circuit.

Selecting a block imports no quantum SDK.
"""

from .records import (
    BlockSemantics, PauliEncoding, Primitive, SelectedConstruction, SelectedDefinition, SelectedKernel, StructuredCall,
)
from .selection import (
    SelectedBlock, pauli_readout_cx_bound, select_pauli_preparation, select_pauli_readout,
    select_preparation, select_signed_pauli, select_zero_reflection, signed_pauli_cx_bound,
    transform_block,
)
from .lowering import LogicalCircuit, lower_qiskit
from .encoding import select_block_encoding
from ._archive import read_blocks, write_blocks

__all__ = [
    "BlockSemantics", "PauliEncoding", "Primitive", "SelectedConstruction", "SelectedDefinition", "SelectedKernel",
    "StructuredCall", "SelectedBlock", "select_pauli_preparation", "select_preparation", "select_signed_pauli",
    "select_zero_reflection", "signed_pauli_cx_bound", "transform_block", "LogicalCircuit", "lower_qiskit",
    "select_pauli_readout", "pauli_readout_cx_bound",
    "select_block_encoding", "write_blocks", "read_blocks",
]
