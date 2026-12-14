"""Saved data for the built-in preparation, Pauli and transformed blocks.

The saved graph carries its layout format ``BLOCKS_FORMAT``, and
``read_blocks`` rejects any other layout.
"""

from . import selection as native
from .records import SelectedDefinition


BLOCKS_FORMAT = "nwqlib.blocks/2"

_CONSTRUCTORS = dict(preparation=native._preparation_circuit, primitives=native._primitive_circuit,
    select=native._select_circuit, readout=native._readout_circuit, reflection=native._reflection_circuit)


# For m terms on q qubits, P = 2**a >= m padded amplitudes, a address
# qubits and w = ceil(q/64), the packed operator holds
# B_op = 16mw + 16m bytes of numerical data. The shared amplitude file
# adds 8P bytes, so B_archive,data = 16mw + 16m + 8P. The four fixed-dtype
# rank-one or rank-two arrays also have NPY headers of at most 256 bytes
# each, and the graph and manifest require their actual JSON bytes.
#
# The NumPy 2.5.2 NPY writer (numpy/lib/_format_impl.py::write_array)
# writes a contiguous array with at most one data chunk of
# min(array.nbytes, 2**24) bytes. A noncontiguous array can need a second
# such buffer. Let B_held,other bound the other live numerical arrays,
# excluding this operator, its 8m-byte selected coefficients and its
# 8P-byte amplitudes. Let H_archive bound the graph serialization and
# writer bookkeeping for the actual graph and writer. Given those two
# caller-dependent bounds, contiguous packed and amplitude arrays have
# the write-phase byte envelope
#
# B_held,other + B_op + 8m + 8P + min(max(8mw, 16m, 8P), 2**24) + H_archive.
#
# This expression gives no fixed whole-archive memory limit without
# values for B_held,other and H_archive. Compare it with the selection
# peak under the same accounting, counting shared operator bytes once.
def write_blocks(blocks, files):
    """Return the saved form of a Method's blocks, for its `save_archive` hook.

    Import it from `nwqlib.blocks`. Call it in
    `save_archive(plan, files)` with the archive object `files` that the hook
    receives, and store the returned dict with the saved
    [Plan](../glossary.md#plan).

    Only these built-in blocks can be saved: preparation, Pauli SELECT, Pauli
    readout, reflection and transformed blocks. Each block is written once,
    base blocks before the blocks that transform them. A signed Pauli SELECT
    or readout saves its operator and amplitude array only, because loading
    derives the coefficients from the operator. Blocks that share an operator
    or amplitude array write it once.

    This function takes no byte limit. The byte limits of the archive apply
    to each file it writes. The `max_bytes` limit of
    [`select_signed_pauli`][nwqlib.blocks.selection.select_signed_pauli] does not
    bound the whole archive or the packed operator in memory. Code that holds a
    whole archive in memory, for example to transfer it, needs its own byte
    budget.

    Args:
        blocks (Iterable[SelectedBlock]): The blocks to save, usually the Plan's
            [bound](../glossary.md#binding) blocks.
        files (ArchiveFiles): The archive object of the hook.

    Returns:
        saved (dict): The saved block graph, with its format, nodes and roots, for
            [`read_blocks`][nwqlib.blocks._archive.read_blocks].
    """
    from nwqlib.problems.inputs import StateInput
    roots = {id(block): index for index, block in enumerate(blocks)}
    nodes, saved = [], {}
    constructors = {value: key for key, value in _CONSTRUCTORS.items()}

    def write(block):
        """Append one block's node after its base and return its node index, once per block.

        A block that is one of the supplied roots stores its root index in
        place of its record, and ``read_blocks`` resolves that index in the
        caller's record table. Any other block, such as a base reached only
        through a transform, stores its record JSON. A transformed node
        stores its base's index. A leaf stores its constructor kind and its
        input, written through the archive's state, operator or array writers,
        or stored as is, such as a reflection's width.
        """
        if id(block) in saved:
            return saved[id(block)]
        base = None if block._base is None else write(block._base)
        index = len(nodes)
        name = f"block-{index}"
        record = roots.get(id(block))
        if record is None:
            record = block.record.model_dump(mode="json", exclude_computed_fields=True)
        if base is not None:
            node = dict(record=record, kind="transformed", base=base)
        else:
            kind = constructors[block._constructor]
            if kind == "primitives" and isinstance(block._payload, StateInput):
                kind = "preparation_primitives"
            if kind in ("preparation", "preparation_primitives"):
                payload = files.write_state(name, block._payload)
            elif kind in ("select", "readout"):
                operator, _, amplitudes = block._payload
                payload = dict(operator=files.write_operator(name, operator),
                               amplitudes=files.write_array(name+".amplitudes.npy", amplitudes))
            else:
                payload = block._payload
            node = dict(record=record, kind=kind, payload=payload)
        nodes.append(node)
        saved[id(block)] = index
        return index

    indices = [write(block) for block in blocks]
    return dict(format=BLOCKS_FORMAT, nodes=nodes, roots=indices)


def unsupported_block(blocks):
    """Return the signature name of a block that `write_blocks` cannot save, among ``blocks`` and their bases, or None.

    `write_blocks` saves a leaf block by the kind of the built-in function
    that made it (``_CONSTRUCTORS``) and a transformed block through its base.
    A block bound to an author's own constructor has no saved kind. A caller
    that must refuse before it writes any file checks the block graph here,
    because `write_blocks` writes each leaf's input as it reaches it.
    """
    known, seen, pending = set(_CONSTRUCTORS.values()), set(), list(blocks)
    while pending:
        block = pending.pop()
        if id(block) in seen:
            continue
        seen.add(id(block))
        if block._base is not None:
            pending.append(block._base)
        elif block._constructor not in known:
            return block.record.signature.name
    return None


def read_blocks(data, records, files):
    """Restore the blocks saved by `write_blocks`, for a Method's `load_archive` hook.

    Import it from `nwqlib.blocks`. Loading never imports or calls code named
    in the archive, because the saved kind of a block selects one constructor
    from a fixed table of built-in block kinds.

    A preparation is bound to its restored state input, and a transformed
    block is bound to its restored base. A signed Pauli SELECT or readout
    derives its coefficients from the restored operator with the expression
    that [`select_signed_pauli`][nwqlib.blocks.selection.select_signed_pauli]
    uses. Alpha, the coefficients and the PREP amplitudes therefore equal
    those before saving. A SELECT and its readout share one restored
    operator.

    Args:
        data (dict): The saved block graph that `write_blocks` returned.
        records (Sequence[SelectedDefinition]): The
            [`SelectedDefinition`][nwqlib.blocks.records.SelectedDefinition]
            records that the saved root blocks refer to by position. The
            reference Method passes `plan.construction.selections`.
        files (ArchiveFiles): The archive object of the hook.

    Returns:
        blocks (tuple[SelectedBlock, ...]): The restored blocks, in the saved order.

    Raises:
        ValueError: If the saved format is not the current block format.
    """
    import json

    if data.get("format") != BLOCKS_FORMAT:
        raise ValueError(f"unsupported saved block graph format; expected {BLOCKS_FORMAT}")
    nodes, pauli = [], {}
    for item in data["nodes"]:
        saved_record = item["record"]
        record = records[saved_record] if type(saved_record) is int else SelectedDefinition.model_validate(saved_record)
        kind = item["kind"]
        if kind == "transformed":
            block = native.SelectedBlock.bind(record, base=nodes[item["base"]])
        else:
            payload = item["payload"]
            constructor = _CONSTRUCTORS["primitives" if kind == "preparation_primitives" else kind]
            if kind in ("preparation", "preparation_primitives"):
                payload = files.read_state(payload)
            elif kind in ("select", "readout"):
                key = json.dumps(payload, sort_keys=True)
                if key not in pauli:
                    operator = files.read_operator(payload["operator"])
                    pauli[key] = (operator, native.signed_pauli_coefficients(operator),
                                  files.read_array(payload["amplitudes"]))
                payload = pauli[key]
            block = native.SelectedBlock.bind(record, payload=payload, constructor=constructor)
        nodes.append(block)
    return tuple(nodes[index] for index in data["roots"])
