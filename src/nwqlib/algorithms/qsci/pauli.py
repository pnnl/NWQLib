"""Configuration selection on the computational basis of a qubit Hamiltonian."""

from collections.abc import Mapping
from dataclasses import replace
from math import fsum

import numpy as np
from scipy.sparse import diags_array
from scipy.sparse.linalg import eigsh

from nwqlib._limits import check_memory
from nwqlib._numerics import binary_scaled_matrix, stable_vector_norm
from nwqlib._validation import integer
from nwqlib.problems.records import Eigenproblem
from . import kernels
from .acquisition import OccupationCounts

# SciPy's default subspace size for one eigenpair, shared with the workspace estimate.
_NCV = 20


def _sampled_bytes(n, entries, itemsize, width, num_modes, diagonal):
    """Estimate peak array bytes for projection onto n computational basis states.

    The labels and real diagonal accompany a tile or the solution vector.
    For a coupled projection compare assembly to iteration. SciPy ARPACK
    keeps ncv basis vectors, a residual, three work vectors and the start.
    Extraction adds ncv real columns or one complex column. Two CSR arrays
    hold the original entries and the shifted copy with its diagonal.
    """
    base = n * (kernels._label_bytes(num_modes) + 8)
    assembly = kernels._connection_bytes(n, entries, itemsize, width, num_modes)
    if not entries:
        return base + max(diagonal, assembly, n * itemsize)
    ncv = min(n, _NCV)
    columns = ncv + 5 + (ncv if itemsize == 8 else 1)
    sparse = (2 * entries + n) * (itemsize + 4) + 8 * (n + 1)
    return base + max(assembly, sparse + n * columns * itemsize)


def _sampled_ritz(action, states, max_bytes):
    size = len(states)
    if size <= 2:
        energy, vector, diagnostics, _ = kernels._project(action, states, max_bytes)
    else:
        check_memory(_sampled_bytes(size, 0, action.dtype.itemsize, action.largest_group,
                                    action.num_modes, action._diagonal_workspace(size)),
                     max_bytes, "QSCI sampled Pauli subspace")
        diagonal = action.diagonal(states)
        matrix = None
        if np.any(action.flips):
            matrix = kernels._offdiagonal(action, states, action.dtype.itemsize, max_bytes, workspace=_sampled_bytes)
        if matrix is not None and matrix.nnz:
            # ARPACK can discard a zero eigenspace when it starts in the
            # range of H. A coupled two-state block has a lower eigenvalue
            # strictly below its larger diagonal, so this shift makes the
            # lowest eigenvalue negative without changing the eigenvectors.
            shifted = matrix + diags_array(diagonal - diagonal.max(), format="csr")
            # A positive power-of-two scale preserves eigenvectors and keeps
            # small energy units above ARPACK's absolute convergence floor.
            shifted.data, _ = binary_scaled_matrix(shifted.data)
            start = np.random.default_rng(0).standard_normal(size)
            _, vectors = eigsh(shifted, k=1, which="SA", v0=start, tol=1e-12, ncv=min(size, _NCV))
            vector = vectors[:, 0]
            image = matrix @ vector + diagonal * vector
            energy = float(np.vdot(vector, image).real / np.vdot(vector, vector).real)
            diagnostics = dict(hermiticity_error=float(np.max(abs((matrix - matrix.conj().T).data), initial=0.)),
                               normalization_error=abs(float(np.linalg.norm(vector)) - 1.),
                               residual_norm=stable_vector_norm(image - energy * vector))
        else:
            index = np.argmin(diagonal)
            energy = float(diagonal[index])
            vector = np.zeros(size, dtype=action.dtype)
            vector[index] = 1
            # A coordinate vector of a real diagonal matrix satisfies all
            # three identities exactly for the computed diagonal.
            diagnostics = dict(hermiticity_error=0., normalization_error=0., residual_norm=0.)
    curve = [dict(requested=size, R=size, energy=energy, **diagnostics, exhausted=False)]
    return kernels.NestedResult(states, vector, energy, diagnostics, curve, [], "sampled_subspace",
                                size * action.num_strings)


def _row_sums(terms):
    """Sum signed amplitudes without losing small terms to intermediate cancellation."""
    if terms.shape[1] <= 2:
        return terms.sum(axis=1)
    result = np.empty(len(terms), dtype=terms.dtype)
    result.real[:] = np.fromiter(map(fsum, terms.real), dtype=float, count=len(terms))
    if np.iscomplexobj(terms):
        result.imag[:] = np.fromiter(map(fsum, terms.imag), dtype=float, count=len(terms))
    return result


class _PauliAction:
    coalesced_connections = True

    def __init__(self, table):
        self.num_modes = table.num_qubits
        self.num_strings = len(table)
        flip = kernels.labels_from_words(table.x, self.num_modes)
        phase = kernels.labels_from_words(table.z, self.num_modes)
        order = np.argsort(flip, kind="stable")
        self.flips, self.starts = np.unique(flip[order], return_index=True)
        lengths = np.diff(self.starts, append=self.num_strings)
        self.long_groups = [(i, slice(self.starts[i], self.starts[i] + lengths[i]))
                            for i in np.flatnonzero(lengths > 2)]
        self.phase = phase[order]
        # A Pauli word acts as i**(#Y) X**flip Z**phase on a basis ket.
        amplitude = table.coefficients * (1j ** (kernels.popcount(flip & phase) % 4))
        self.amplitude = (amplitude if np.any(amplitude.imag) else amplitude.real)[order]
        self.dtype = self.amplitude.dtype
        self.largest_group = self.num_strings
        self.constant = 0.0  # The zero-flip group already includes any identity term.
        diag = flip == 0
        self.z_diagonal = phase[diag]
        self.c_diagonal = table.coefficients[diag].real

    def connections(self, states):
        if not self.num_strings:
            return np.empty(0, dtype=np.intp), states[:0], self.amplitude[:0]
        signs = 1 - 2 * (kernels.popcount(states[:, None] & self.phase) % 2)
        terms = signs * self.amplitude
        values = np.add.reduceat(terms, self.starts, axis=1)
        # A rounded nonzero opens an ACI transition. Only groups with at
        # least three terms have intermediate sums that can lose a cancellation.
        for i, group in self.long_groups:
            values[:, i] = _row_sums(terms[:, group])
        source, group = np.nonzero(values)
        return source, states[source] ^ self.flips[group], values[source, group]

    def _diagonal_workspace(self, count):
        return kernels._pass_bytes(min(count, kernels.TILE), len(self.z_diagonal), self.num_modes)

    def diagonal(self, states):
        out = np.empty(len(states))
        for i in range(0, len(states), kernels.TILE):
            block = states[i:i + kernels.TILE]
            signs = 1 - 2 * (kernels.popcount(block[:, None] & self.z_diagonal) % 2)
            out[i:i + len(block)] = _row_sums(signs * self.c_diagonal)
        return out


def pauli_qsci(problem, *, reference, counts=None, caps=(32, 64, 128, 256, 512),
               initial=None, max_bytes=None):
    """Select computational-basis configurations and compute their lowest Ritz energy.

    With counts, the CPU diagonalizes the Hamiltonian on the entire
    [sampled subspace](../../algorithms/qsci_pauli.md#pauli-hamiltonian) if it fits
    the last cap. This includes configurations disconnected from the reference.
    Larger samples use the same nested two-state energy ranking as molecular QSCI.

    Args:
        problem (Eigenproblem): Full-space `Eigenproblem` with a Hermitian Pauli sum in `A`.
        reference (int | str): Basis index or full-width bitstring of the starting
            ket. Qubit 0 is the least significant bit, printed on the right.
        counts (Mapping | OccupationCounts | None): Map from basis indices or
            full-width bitstrings to shot counts, or `OccupationCounts`
            for computational-basis measurements. For the latter, classical bit k
            reports qubit `stratum.modes[k]`. Positive counts make a configuration
            eligible. The default `None` admits all Hamiltonian-connected candidates
            and gives a Hamiltonian-only classical comparison.
        caps (Sequence[int] | None): Strictly increasing positive integers, by default
            `(32, 64, 128, 256, 512)`. With counts, each distinct observed bitstring,
            initial configuration and reference counts once toward the last cap.
            If their union exceeds it or counts are absent, each cap limits one
            selection step. Set `caps=None` to diagonalize on the entire union
            subject to `max_bytes`. This requires counts or initial configurations.
        initial (Iterable[int | str] | None): Basis indices or bitstrings to include
            with the reference. When selection is necessary, these starting
            configurations and the reference must fit in the first cap.
            For a diagonal starting projection, the first selection uses the
            coupling norm over all configurations tied for the lowest energy.
        max_bytes (int | None): Limit in bytes for the estimated workspaces of
            selection and projection. The default uses physical memory.

    Returns:
        result (NestedResult): `energy` in the Hamiltonian's unit, sorted `states`, corresponding
            coefficients in `vector`, and a `curve` of variational energies and dimensions.
            A single solve on the entire sample gives one row and
            `stop_reason="sampled_subspace"`. Nested selection gives one row per cap.
            With counts, `observed_used` of the `observed` distinct positive-count
            bitstrings occur in `states`. The `solver` is `"sampled_subspace"` or `"nested"`.

    Raises:
        TypeError: If counts are neither a mapping nor `OccupationCounts`.
        ValueError: For an incompatible operator, a specified sector, invalid counts,
            reference or caps. Use the same computational basis for the counts and the Hamiltonian.
        ResourceLimitError: If a checked workspace exceeds `max_bytes`.
        scipy.sparse.linalg.ArpackNoConvergence: If the sparse iteration fails to converge.
    """
    if not isinstance(problem, Eigenproblem) or "pauli_terms" not in problem.A.manifest.access:
        raise ValueError("pauli_qsci requires an Eigenproblem with a Pauli Hamiltonian")
    if problem.sector is not None or problem.subspace is not None:
        raise ValueError("pauli_qsci requires the full computational basis")
    table = problem.A.pauli_terms()
    width = table.num_qubits
    check_memory(kernels._pass_bytes(3, len(table), width), max_bytes, "QSCI Pauli terms")

    def basis_index(label):
        if isinstance(label, str):
            if len(label) != width or any(c not in "01" for c in label):
                raise ValueError(f"expected a {width}-bit binary string")
            return int(label, 2)
        value = integer(label, "basis index", 0)
        if value.bit_length() > width:
            raise ValueError(f"basis index is outside the {width}-qubit Hamiltonian")
        return value

    reference = basis_index(reference)
    admit = None
    if counts is not None:
        if isinstance(counts, OccupationCounts):
            if counts.num_bits != width:
                raise ValueError("counts and Pauli Hamiltonian must have the same width")
            labels = np.concatenate([
                kernels.canonical_labels(counts.outcomes(i)[0], stratum.modes, width)
                for i, stratum in enumerate(counts.strata)
            ])
        elif isinstance(counts, Mapping):
            labels = [basis_index(x) for x, n in counts.items() if integer(n, "shot count", 0)]
        else:
            raise TypeError("counts must be a basis-index mapping or OccupationCounts")
        admit = kernels.SortedAdmission(kernels.label_array(labels, width))
        del labels
    start = None if initial is None else kernels.label_array([basis_index(x) for x in initial], width)
    action = _PauliAction(table)
    if caps is not None and admit is not None:
        caps = kernels._validated_caps(caps)
    if caps is None or (admit is not None and admit.size <= caps[-1]):
        if admit is None and start is None:
            raise ValueError("caps=None needs counts or initial configurations to define the subspace")
        states = kernels.label_array([reference], width)
        if admit is not None:
            states = np.union1d(states, admit.labels)
        if start is not None:
            states = np.union1d(states, start)
        if caps is None or len(states) <= caps[-1]:
            result = _sampled_ritz(action, states, max_bytes)
            if admit is None:
                return result
            return replace(result, observed=admit.size, observed_used=admit.size)
    result = kernels.nested_aci(action, reference, caps, admit=admit, max_bytes=max_bytes, initial=start)
    if admit is None:
        return result
    return replace(result, observed=admit.size, observed_used=int(np.count_nonzero(admit(result.states))))
