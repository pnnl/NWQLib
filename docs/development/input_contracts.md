# Input cost controls

The functions that accept operator and state inputs check concrete data before conversion, copying, hashing or explicit expansion. This page gives the default limits, what they count, and the byte or work formula of each input operation.

## Default and what it counts

With the default `max_bytes=None`, the limit is the physical memory of the computer, read when the operation runs. Each operation compares the limit with an upper bound on its peak live arrays, the bytes of the arrays alive at the same time at the peak of that operation. The bound is computed before allocation, from what the code knows at that point. Producing the metadata description of an input performs no numerical action. [Byte and work budgets](../CODE_TOUR.md#byte-and-work-budgets) explains why these budgets are checked before the work they bound.

## What it does not count

The count excludes the following:

- the inputs that the caller holds, unless the table lists them,
- SDK and LAPACK internal workspace,
- Python object overhead,
- the resident memory (RSS) of the process.

With these formulas the refusal comes before the work, but they do not measure SDK allocations or the time spent in a caller's explicit term iterator. A sized term collection that exceeds the limit is rejected before iteration. Pauli and Fermion constructors given an iterator of unknown length hold the accepted entries plus one entry read ahead. `operator_input` and `state_input` accept numerical containers only when their size is known.

## Other limits

- Methods and backends set their own limits for later construction and execution.
- `matvec(max_products=...)`, `PauliTerms.group(max_comparisons=...)` and `expand(max_products=...)` limit work, as [Matrix-vector action](#matrix-vector-action), [Pauli grouping](#pauli-grouping) and [Sparse products](#sparse-products) describe.

## Peak live arrays by operation

| Operation | Peak live arrays checked before work |
| --- | --- |
| Dense input | $D^2$ float64 or complex128 entries |
| CSR/CSC input | Converted values plus original indices and indptr bytes |
| Physical vector | Physical float64/complex128 entries plus $16D$ direction bytes |
| Product preparation input | Physical entries plus $32q$ direction bytes, with no $2^q$ vector |
| Occupation input | $q$ bytes plus two dimension integers |
| Periodic stencil | `48 + ceil(bit_length(q)/8) + 2*ceil((q+1)/8)` bytes |
| Pauli labels | $R\cdot(q+4L+S)$, with $L=16\cdot\lceil q/64\rceil+16$ and $S=3\cdot\max(2q+120,150)+112$ |
| Pauli masks | $R\cdot(4L+S)$ plus dimension metadata |
| Qiskit `SparsePauliOp` | $R\cdot(5L+S)$ plus dimension metadata, because the converted masks and coefficients stay alive through the mask conversion |
| Pauli label output | $M\cdot(q+16)$ returned data plus $t\cdot(q+25)+q+4$ bytes for a tile of $t\le\min(M,1024)$ rows |
| Ordered Pauli product | $2\cdot M\cdot K\cdot L+64\cdot C\cdot W+128\cdot C$, with $W=\lceil q/64\rceil$ and blocks of $C=\min(\max(M,K),1024)$ rows of the longer factor |
| First-fit Pauli grouping | $M\cdot L+64\cdot t\cdot W+64\cdot t+32\cdot W$, with $W=\lceil q/64\rceil$ and candidate tiles of $t\le\min(M,1024)$ terms |
| Matrix-vector action | $33D$ bytes for dense/sparse, $49D+254M+1282+\max(9M,96\cdot\min(D,1024))$ for $M$ stored Pauli terms, including the Python dict and lists that group the terms |
| Supplied circuit snapshot | 256 bytes per instruction and qubit of each copied circuit and per annotation modifier, plus the parameter data of gates other than Qiskit's standard gates, with a shared payload copied once ([engineering constants](../ENGINEERING_CONSTANTS.md#supplied-circuit-snapshot-estimate)) |

The Pauli rows also reserve $S$ bytes per term for the content-hash JSON of the Plan records that will hold the term. `Record.content_id` holds two JSON copies beside the record's own data, and the records' own label and coefficient data take at most one more copy. Each record's content hash is computed on its own, so one JSON copy holds a term in its widest single layout.

That widest layout takes $J=\max(2q+120,150)$ bytes:

- 150 for a per-term record, which enters its parent as a 145-character reference, with a separator and 4 bytes of list brackets,
- $2q+120$ for the label and coefficient written inline, as in an Expectation readout spec.

Each per-term record also keeps its computed content hash, 112 bytes on CPython 3.12, as long as the Plan, so $S=3J+112$, which is 562 for $q$ up to 15. [Engineering constants](../ENGINEERING_CONSTANTS.md#record-identity-json) gives the measured Plans and the Methods that count their own records.

## Matrix-vector action

`matvec(max_products=...)` limits the scalar products that the representation needs, and the default `None` sets no limit. The counts are the following:

- $D^2$ for dense,
- nnz+D for sparse,
- $(M+g)+3M+D(M+g+1)+D+M\cdot D$ for $M$ stored Pauli terms, with the metadata bound $g=\min(M,D)$ on distinct single-word flip masks.

The Pauli allowance includes preprocessing, grouped action and a possible ordered retry after overflow. Factorized action sums the counts of the chosen factors before reading the vector.

A method that repeats an action must also account for its whole number of iterations or queries before the overall computation. Passing a per-action limit does not show that any number of repeated actions is cheap.

## Pauli grouping

`PauliTerms.group(max_comparisons=...)`, with no limit by default, counts each candidate tile of at most 1024 comparisons against the remaining comparison budget before testing it. The worst case is $M(M-1)/2$ comparisons, but it is not reserved in advance. Each comparison visits the masks' word width. Grouping returns the original term indices and the number of comparisons made, without building a dense graph. Neither grouping strategy claims optimality. These local controls are never silently increased after a refusal, and they do not limit symbolic resource estimates.

## Fermion input

For raw Fermion input, M strings with P ordered ladder entries use 24M+9P+8 bytes. Six layouts plus dimension metadata cover conversion, copying and the merging of equal terms. A $p$-operator string maps to $2^p$ raw Pauli rows. Before its first product, the complete mapper checks the local two-row ladders, every intermediate ordered product, the final scaling, the destination arrays, the merging of equal terms and the share `S` of each mapped row. Count arithmetic is capped before huge powers are formed. No nonzero coefficient is thresholded.

## Sparse products

For a sparse product $A\cdot B$, the candidate scalar products are `C=sum(row_nnz(B,k) for each stored A(i,k))`, and C bounds both the structural and the final nnz. Later factors use the previous nnz upper bound times the next maximum row nnz. `expand(max_products=1_000_000_000)` checks the cumulative candidate products before SciPy multiplies the matrices. `max_bytes` covers normalization copies, multiplication and sorting workspace, and the final immutable storage. No prefix multiplication runs merely to discover a later refusal.

The final output explicitly merges duplicate entries, removes exact zeros and sorts its indices. SciPy's format flags are not trusted, because they can be stale.

## Double-factorized input

When factors are present, double-factorized (DF) conversion accepts $1+2\cdot n^2+4\cdot n^4$ raw Fermion rows and $1+8\cdot n^2+64\cdot n^4$ Pauli terms of the Jordan–Wigner conversion before equal labels are combined. The quartic contributions vanish for an empty factor tuple. For $r$ factors and $k$ total columns, its dense contractions use $n^2\cdot k+r\cdot n^3+r\cdot(n(n+1)/2)^2$ scalar products. Numerical and mapping arrays are checked before contraction, and no full spin-orbital tensor or reference operator is constructed. The cost fields in its record of the conversion (its receipt) are derived formulas, not CPU measurements.

## Structural refinement

Structural refinement streams exact `Fraction` arithmetic over binary64 input. Every finite value has a denominator dividing $2^{1074}$ and a magnitude below $2^{1024}$. A sum's numerator needs at most `2098+bit_length(number_of_terms)` bits, and endpoint cross comparisons add at most 1074 bits. Before each scan, `refine_operator_facts` checks an allowance of 32 exact integers of `3174+bit_length(number_of_terms)` bits each, which adds two bits for the Gershgorin radius and diagonal offset to the widths above (`operators/refinement.py::_scalar_frontier`, registered in [engineering constants](../ENGINEERING_CONSTANTS.md#numerical-choices-and-representation-sizes)).

For each scan, `refine_operator_facts` records the number of input entries and bytes, the derived scalar operations and the output numerator and denominator bytes under a new identifier for that scan. Reports share the scientific [facts](../glossary.md#fact) of previous scans and never repeat a scan merely to display them.

## Dense matrices that are later synthesized

A dense matrix accepted here can later be synthesized into gates, which costs of order M³ work for an M-square unitary, far more than accepting the matrix. That synthesis has its own formula, `_dense_synthesis.dense_synthesis_size`, or `controlled_synthesis_size` for a directly controlled unitary. Qiskit's control of the synthesized gates has its own formula, `gatewise_control_size`.

A Method that controls a unitary built from such a matrix, or a supplied circuit that holds one, counts the synthesis and Qiskit's control of it against its own work and byte limits at planning. A subroutine builder does so before its construction.

Two other steps check the memory of the synthesis against the physical memory before it starts and count its work in the Run's `synthesis_work`, a total over the Run's saved preparations:

- a backend that compiles an uncontrolled unitary built from such a matrix to a gate basis,
- circuit building inside a Run that controls a transformed block.

The backend synthesizes each distinct matrix once per Run object ([Exact dense synthesis](../development/dense_synthesis.md#admission-of-the-exact-synthesis)).

## Stored input arrays

Input arrays are kept as immutable copies backed by bytes objects. Sparse storage keeps its original CSR/CSC orientation and index dtype. Input hashes bind the stored dtype, shape, ordering and content once. Exact Hermitian equality is a structural input check, and no eigenvalue calculation or symmetrization is performed. Access to the numerical data through a metadata-only input object is always rejected. On an input object that holds its data, the source content hash, the preparation phase and the physical scale cannot be rebound independently.

## Input invariants and their reasons

These rules are NWQLib's own design. The rules on immutable copies and hashes, exact Hermitian structure, term merging that removes only exact zeros, densification, physical scale and metadata-only records are indexed, with their tests, in [Design rationale](design_rationale.md#input-admission). The two rules below protect later code that uses the input.

| Invariant | Failure it prevents | Code |
| --- | --- | --- |
| Size and product formulas are checked before conversion, copying or multiplication | Memory or work limits discovered only after partial computation | `operators.access._check_bytes`, `_check_products`, `operators._factorized._sparse_chain_requirements` |
| Structural refinement records exact rationals and a new entry in the report's `receipts` for each scan | A rounded value is reported as a certified bound, or reused facts are relabeled as a new zero-cost scan | `operators.refinement.refine_operator_facts` |
