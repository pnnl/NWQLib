"""Save and reload a bound QSCI Plan and the recorded reduction of supplied counts, without planning or reducing again."""

from nwqlib._choice_archive import unsupported_archive_format
from nwqlib.blocks._archive import read_blocks, write_blocks

from .acquisition import read_counts, write_counts
from .method import _LOGICAL, QSCI, ReductionSummary, _host_blocks, _logical_block, _logical_input, _validated
from .records import LogicalPreparation, QSCIReconstruction

FORMAT = "qsci/7"


def save(plan, files):
    """Write the Plan, its Problem, output and Method, the preparation inputs and blocks or the supplied counts.

    A quantum Plan saves the blocks of its state inputs with `write_blocks`
    and names its logical-gate blocks. Loading rebuilds them from the
    guided preparations recorded in the Plan, or from preparations supplied
    with the Method. The archive also stores the Hamiltonian in the
    measurement orbitals when the Plan rotated the input. A Plan of supplied counts
    saves the counts once, as their outcome, count and setting-boundary
    arrays and the setting records, so that loading rebinds them without
    reading the original source again.
    """
    method = plan.method
    measured = plan.reconstruction.measurement_problem
    acquisition = plan._native.get("acquisition")
    return dict(
        format=FORMAT,
        plan=plan.to_record(),
        problem=files.write_problem(plan.problem),
        measurement_h=None if measured is plan.problem else files.write_operator("qsci-measurement-H", measured.H),
        output=files.write_output(plan.output),
        method=method.model_dump(mode="json", exclude_computed_fields=True),
        # A LogicalPreparation is saved by its gates in the Method's fields.
        preparations=[None if isinstance(state, LogicalPreparation) else
                      files.write_state(f"qsci-preparation-{index}", state)
                      for index, state in enumerate(method.preparations or ())],
        blocks=None if plan.execution != "quantum" else dict(
            logical=[block.record.implementation == _LOGICAL for block in plan.blocks],
            graph=write_blocks(tuple(block for block in plan.blocks if block.record.implementation != _LOGICAL),
                               files)),
        acquisition=None if acquisition is None else write_counts(files, "qsci-counts", acquisition),
    )


def load(saved, files):
    """Rebuild the bound Plan from an index written by `save`, without planning again.

    The Method is rebuilt from its saved fields and preparation inputs and the
    Plan from its saved record. A quantum Plan rebinds its saved blocks. A
    Plan of supplied counts rebinds the saved counts, which must carry the
    identity the Plan recorded, and its classical computation.
    """
    if saved.get("format") not in ("qsci/6", FORMAT):
        raise unsupported_archive_format("QSCI archive", saved.get("format"), FORMAT)
    fields = dict(saved["method"])
    if saved["format"] == "qsci/6":
        fields["assembly"] = "strings"
    elif "assembly" not in fields:
        raise ValueError("the QSCI archive is missing its measured-space assembly choice")
    if fields["preparations"] is not None:
        fields["preparations"] = tuple(LogicalPreparation.model_validate(described) if item is None
                                       else files.read_state(item)
                                       for item, described in zip(saved["preparations"], fields["preparations"],
                                                                  strict=True))
    method = QSCI(**fields)
    problem = files.read_problem(saved["problem"])
    reconstruction = saved["plan"]["reconstruction"]
    measured = problem
    if saved["measurement_h"] is not None:
        measured = type(problem).model_validate(dict(reconstruction["measurement_problem"],
                                                    H=files.read_operator(saved["measurement_h"])))
    rec = QSCIReconstruction.model_validate(dict(reconstruction, measurement_problem=measured))
    plan = files.read_plan(saved["plan"], problem=problem, method=method,
                           output=files.read_output(saved["output"]), reconstruction=rec)
    if plan.execution == "quantum":
        logical, selections = saved["blocks"]["logical"], plan.construction.selections
        restored = iter(read_blocks(saved["blocks"]["graph"],
                                    tuple(r for r, flag in zip(selections, logical, strict=True) if not flag), files))
        preparations = {_logical_input(p, plan.reconstruction.num_modes).identity: p
                        for p in (method.preparations or rec.guided_preparations) if isinstance(p, LogicalPreparation)}
        blocks = []
        for record, flag in zip(selections, logical, strict=True):
            if not flag:
                blocks.append(next(restored))
                continue
            block = _logical_block(record.signature.name, preparations[record.semantics.input.identity],
                                   measured)
            if block.record != record:
                raise ValueError("a rebuilt logical preparation differs from the Plan's saved block")
            blocks.append(block)
        return plan._bind(blocks=tuple(blocks))
    acquisition = read_counts(files, saved["acquisition"])
    if acquisition.reference != plan.reconstruction.acquisition:
        raise ValueError("saved occupation counts differ from the counts the Plan analyzed")
    return plan._bind(blocks=_host_blocks(plan, acquisition), acquisition=acquisition)


def save_summary(summary, files):
    """Write a recorded reduction: its arrays once each and its records as JSON."""
    fields = summary.fields

    def dump(value):
        return None if value is None else value.model_dump(mode="json")

    return dict(
        words=files.write_array("qsci-basis.npy", summary.words),
        coefficients=files.write_array("qsci-coefficients.npy", summary.coefficients),
        membership=files.write_array("qsci-membership.npy", summary.membership),
        origins=files.write_array("qsci-origins.npy", summary.origins),
        returned=files.write_array("qsci-returned-counts.npy", summary.returned),
        core_words=files.write_array("qsci-core-basis.npy", summary.core_words),
        core_coefficients=files.write_array("qsci-core-coefficients.npy", summary.core_coefficients),
        recovered_words=files.write_array("qsci-recovered-outcomes.npy", summary.recovered_words),
        recovered_weights=files.write_array("qsci-recovered-weights.npy", summary.recovered_weights),
        fields=dict(curve=[dump(step) for step in fields["curve"]], pools=dump(fields["pools"]),
                    settings=[dump(row) for row in fields["settings"]], spin_partners=dump(fields["spin_partners"]),
                    recovery=dump(fields["recovery"]), stop_reason=fields["stop_reason"],
                    eigenvalue=fields["eigenvalue"], string_applications=fields["string_applications"],
                    measured_space=fields["measured_space"], enrichment=fields["enrichment"]))


def load_summary(data, files):
    """Restore a recorded reduction written by `save_summary`, with its arrays memory-mapped."""
    return ReductionSummary(
        words=files.read_array(data["words"]), coefficients=files.read_array(data["coefficients"]),
        membership=files.read_array(data["membership"]), origins=files.read_array(data["origins"]),
        returned=files.read_array(data["returned"]), core_words=files.read_array(data["core_words"]),
        core_coefficients=files.read_array(data["core_coefficients"]),
        recovered_words=files.read_array(data["recovered_words"]),
        recovered_weights=files.read_array(data["recovered_weights"]), fields=_validated(data["fields"]))
