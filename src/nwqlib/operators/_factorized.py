"""Products of operators kept as separate factors.

Their classical action and expansion are checked against byte and product
limits before they run.
"""

from dataclasses import dataclass

import numpy as np
from scipy import sparse

from .access import ProductManifest, _check_bytes, _check_products
from .inputs import OperatorInput, _matvec_requirements, _coalesced_input, _pauli_identity_bytes, ingest_sparse
from ._fermion import _check, _count_product, _fermion_law, _coalesced_fermion
from ._pauli import pauli_product_requirements


@dataclass(frozen=True, eq=False, init=False, slots=True)
class FactorizedOperatorProduct:
    """Ordered product `A_1 A_2 ... A_k` of operators, kept as separate factors.

    Build it with a nonempty tuple of
    [`OperatorInput`][nwqlib.operators.inputs.OperatorInput] objects that
    share one basis, for example `FactorizedOperatorProduct((A, B))`. The
    factors are referenced, not copied or read. `matvec` applies the product
    to a vector factor by factor, and `expand` multiplies it out into one
    operator when the factors share a representation. The fields below are
    read-only.

    Attributes:
        factors: The factors, as OperatorInput objects, in product order.
        manifest: The [`ProductManifest`][nwqlib.operators.access.ProductManifest]:
            factor references, shared basis and sizes. Its structure is
            always `"general"`.
    """

    factors: tuple[OperatorInput, ...]
    manifest: ProductManifest

    def __init__(self, factors, *, max_bytes=None):
        """Build the product from its factors, in order, without reading their data.

        Args:
            factors (tuple[OperatorInput, ...]): Nonempty tuple of
                OperatorInput objects with one shared basis and dimension.
            max_bytes (int | None): Limit on the bytes of the factor references and
                dimension metadata. Default `None`, the physical
                memory of this computer.

        Raises:
            ValueError: If `factors` is not a nonempty tuple, the bases
                differ, or the references exceed `max_bytes`.
            TypeError: If a factor is not an `OperatorInput`.
        """
        if type(factors) is not tuple or not factors:
            raise ValueError("factorized product requires a nonempty native tuple")
        _check_bytes(8 * len(factors), max_bytes, "factor references")
        if any(not isinstance(f, OperatorInput) for f in factors):
            raise TypeError("factors must be admitted OperatorInput handles")
        basis = factors[0].manifest.basis
        metadata_bytes = 8 * len(factors) + (basis.dimension.bit_length() + 7) // 8
        _check_bytes(metadata_bytes, max_bytes, "factor references")
        if any(f.manifest.basis != basis for f in factors):
            raise ValueError("factorized product requires identical basis and dimension")
        sizes = tuple(f.manifest.payload_bytes for f in factors)
        manifest = ProductManifest(factors=tuple(f.manifest.reference for f in factors), basis=basis,
                                   payload_bytes=metadata_bytes,
                                   referenced_payload_bytes=None if None in sizes else sum(sizes))
        object.__setattr__(self, "factors", factors)
        object.__setattr__(self, "manifest", manifest)

    def action_requirements(self):
        """Return the size of one `matvec` call as `(D, bytes, products)`, from metadata only.

        The bytes are ``32*D`` for the two intermediate vectors alive across a
        step, where `D` is the operator dimension (the original input may
        stay referenced), plus each factor's own `matvec` byte count.
        For Pauli factors this byte count includes conversion to complex128
        and workspace for bounded batches of vector coordinates.

        The products are the sum of the scalar-product counts of the
        factors.

        Raises:
            ValueError: If a factor has no classical action, or a Pauli
                factor acts on more than 64 qubits.
        """
        if any("matvec" not in f.manifest.access or
               (f.manifest.reference.representation == "pauli" and
                f.manifest.basis.dimension.bit_length() - 1 > 64) for f in self.factors):
            raise ValueError("classical matvec is unavailable for a factor")
        laws = tuple(_matvec_requirements(f) for f in self.factors)
        d = self.manifest.basis.dimension
        return d, 32 * d + sum(law[1] for law in laws), sum(law[2] for law in laws)

    def matvec(self, vector, *, max_bytes=None, max_products=None,
               limit_name="max_products"):
        """Apply the product to a vector classically, rightmost factor first.

        The total bytes and scalar products of all factors, from
        `action_requirements`, are checked before the vector is read.

        Args:
            vector (numpy.ndarray): float64 or complex128 vector of length D.
            max_bytes (int | None): Byte limit. Default `None`, the physical
                memory of this computer.
            max_products (int | None): Limit on the total scalar products.
                Default `None`, no limit.
            limit_name (str): Name of the caller's option that supplies
                `max_products`, used in the error message.

        Returns:
            result (numpy.ndarray): `A_1 @ (A_2 @ (... @ (A_k @ vector)))`.

        Raises:
            ValueError: If a factor has no classical action, the vector is
                invalid, or a limit is exceeded.
        """
        requirements = self.action_requirements()
        _check(max_bytes, requirements)
        _check_products(requirements[2], max_products, limit_name)
        current = vector
        for factor in reversed(self.factors):
            current = factor.matvec(current, max_bytes=max_bytes, max_products=max_products,
                                    limit_name=limit_name)
        return current

    def expansion_requirements(self, *, max_bytes=None, max_products=None):
        """Check and return the size of `expand` as `(items, bytes, work)`, before any multiplication.

        For sparse factors, the first product `A*B` takes

            C = sum over stored A[i, k] of row_nnz(B, k)

        scalar products, with `C >= structural nnz >= final nnz` of `A*B`.
        Each later factor multiplies the previous nnz bound by its largest
        row nnz. No sparsity-pattern pass is made.

        For Pauli factors, each step multiplies the running M-row product by
        the next K-row factor and counts the bytes that `PauliTerms.product`
        checks.

        The products are checked against `max_products` and the bytes
        against `max_bytes`.

        Args:
            max_bytes (int | None): Byte limit. Default `None`, the physical
                memory of this computer.
            max_products (int | None): Limit on the scalar products of a sparse
                expansion. Default `None`, no limit.

        Returns:
            sizes (tuple[int, int, int]): Items, bytes and work of the
                expansion.

        Raises:
            ValueError: If a factor has a declared identifier rather than
                one computed from its data, a factor holds metadata only, the
                factors do not all share one of the Pauli, fermionic or
                sparse representations, or a limit is exceeded.
        """
        if any(f.manifest.identity_status != "ingested" for f in self.factors):
            raise ValueError("expansion is unavailable for a declared factor")
        for factor in self.factors:
            factor._require_data()
        representations = {f.manifest.reference.representation for f in self.factors}
        sparse_factors = representations <= {"csr", "csc"}
        if not sparse_factors and (len(representations) != 1 or not representations <= {"pauli", "fermion"}):
            raise ValueError("expansion requires homogeneous Pauli, Fermion or sparse factors")
        # Admit metadata/index traversal before touching sparse storage or offsets.
        d = self.manifest.basis.dimension
        if sparse_factors:
            # Two int64 count arrays of length d (_sparse_chain_requirements).
            _check_bytes(16 * d, max_bytes, "sparse row census")
            return _sparse_chain_requirements(self.factors, d, max_bytes, max_products)
        q = d.bit_length() - 1
        _check_bytes(8 * len(self.factors) + (q + 8) // 8, max_bytes, "factor expansion metadata")
        tables = tuple(f._data for f in self.factors)
        count = len(tables[0])
        p = len(tables[0].modes) if representations == {"fermion"} else 0
        payload, work, items = 0, max(q, len(tables)), max(count + p, len(tables))
        for table in tables[1:]:
            new_count = _count_product(count, len(table), max_bytes)
            if representations == {"pauli"}:
                w = (q + 63) // 64
                # The step's bytes are the law its PauliTerms.product call checks.
                law = (new_count, pauli_product_requirements(count, len(table), w), new_count * (w + 1))
            else:
                p = (_count_product(p, len(table), max_bytes)
                     + _count_product(count, len(table.modes), max_bytes))
                law = _fermion_law(new_count, p, q)
            count = new_count
            items, payload, work = max(items, law[0]), payload + law[1], work + law[2]
            _check(max_bytes, (items, payload, work))
        if representations == {"pauli"}:
            w = (q + 63) // 64
            # Final coalescing into an operator: the four copies of
            # _coalesced_input plus the identity JSON share that every Pauli
            # operator admission charges per term.
            final = (count, count * (4 * (16 * w + 16) + _pauli_identity_bytes(q)), max(q, count * (w + 1)))
        else:
            final = _fermion_law(count, p, q)
        law = max(items, final[0]), payload + final[1], work + final[2]
        _check(max_bytes, law)
        return law

    def expand(self, *, max_bytes=None, max_products=None):
        """Multiply the factors out into one operator of their shared representation.

        Pauli, ordered fermionic, and CSR or CSC factors can be expanded. The
        sizes from `expansion_requirements` are checked first.

        Terms are combined only in the final step, in which

        - identical Pauli words or fermionic strings are summed and exact
          zeros are removed, and
        - a sparse product is returned in canonical form, with duplicate
          entries summed and zeros removed.

        Args:
            max_bytes (int | None): Byte limit. Default `None`, the physical
                memory of this computer.
            max_products (int | None): Limit on the scalar products of a sparse
                expansion. Default `None`, no limit.

        Returns:
            operator (OperatorInput): The expanded operator.

        Raises:
            ValueError: As for `expansion_requirements`.
        """
        self.expansion_requirements(max_bytes=max_bytes, max_products=max_products)
        representation = self.factors[0].manifest.reference.representation
        if representation in ("csr", "csc"):
            # Normalization/snapshot/workspace for every factor and intermediate
            # was admitted before this first native operation.
            current = sparse.csr_matrix(self.factors[0]._data, copy=True)
            for factor in self.factors[1:]:
                right = sparse.csr_matrix(factor._data, copy=True)
                current = current @ right
            # Do not trust inherited SciPy canonical flags after multiplication.
            current.has_sorted_indices = False
            current.has_canonical_format = False
            current.sum_duplicates()
            current.eliminate_zeros()
            current.sort_indices()
            return ingest_sparse(current, max_bytes=max_bytes)
        current = self.factors[0]._data
        for factor in self.factors[1:]:
            current = current.product(factor._data, max_bytes=max_bytes)
        return _coalesced_input(current) if representation == "pauli" else _coalesced_fermion(current, max_bytes=max_bytes)


def _sparse_layout(nnz, d):
    # Complex values plus int64 indices/pointers bound both native index widths.
    return 24 * nnz + 8 * (d + 1)


def _axis_counts(matrix, compressed, d):
    """Return int64 stored-entry counts per row (``compressed="csr"``) or per column (``"csc"``) of a CSR or CSC matrix."""
    if matrix.format == compressed:
        return np.diff(matrix.indptr).astype(np.int64, copy=False)
    return np.bincount(matrix.indices, minlength=d).astype(np.int64, copy=False)


def _sparse_chain_requirements(factors, d, max_bytes, max_products):
    """Check the size of a whole sparse product chain from row counts, before multiplying.

    For the first product A*B the number of scalar products is the sum over
    stored ``A[i, k]`` of ``row_nnz(B, k)``, which bounds the structural and
    final nnz of A*B. Each later factor multiplies the previous nnz bound by
    its largest row nnz. Products, bytes and work are checked cumulatively,
    so no prefix product runs only to discover that a later step exceeds a
    limit. The formulas are in docs/development/input_contracts.md.
    """
    scan = sum(f._data.nnz + d for f in factors)
    # All CSR/CSC normalization copies, including index conversion and scratch.
    payload = sum(2 * _sparse_layout(f._data.nnz, d) for f in factors)
    work, items = 2 * scan, max(f._data.nnz for f in factors)
    _check(max_bytes, (items, payload, work))
    _check_products(0, max_products)
    products = 0
    previous = factors[0]._data.nnz
    for step, factor in enumerate(factors[1:], start=1):
        right = factor._data
        # Row counts of B: index-pointer differences for CSR, a histogram of
        # the stored row indices for CSC, which the traversal work law covers.
        row_counts = _axis_counts(right, "csr", d)
        widest = int(row_counts.max(initial=0))
        if step == 1:
            # Sum over stored A[i, k] of row_nnz(B, k): the number of stored
            # entries of A in column k times the row count of B at k.
            left = factors[0]._data
            columns = _axis_counts(left, "csc", d)
            if left.nnz * widest < 2**63:
                candidates = int(columns @ row_counts)
            else:
                candidates = sum(int(a) * int(b) for a, b in zip(columns.tolist(), row_counts.tolist()))
        else:
            # Each stored entry of the previous product meets at most the
            # widest row of B. The count is a Python integer, exact at any size.
            candidates = previous * widest
        products += candidates
        _check_products(products, max_products)
        upper = min(d * d, candidates)
        # Inputs/intermediate CSR, multiplication workspace, canonical sorting,
        # finite scan, Hermiticity comparison and final immutable ingestion.
        payload += 4 * _sparse_layout(upper, d) + 32 * d
        work += candidates + previous + right.nnz + d + upper * max(1, upper.bit_length())
        items = max(items, upper)
        _check(max_bytes, (items, payload, work))
        previous = upper
    payload += 4 * _sparse_layout(previous, d)
    work += 4 * (previous + d) + previous * max(1, previous.bit_length())
    law = items, payload, work
    _check(max_bytes, law)
    return law
