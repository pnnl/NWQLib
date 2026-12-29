"""Occupation-number counts that QSCI analyzes: their records, admission, mapping to determinants and storage.

An `OccupationCounts` holds measured outcomes of one or more measurement
settings in the occupation-number basis, each with the map from its classical
bits to the modes of the Problem's Hamiltonian. It is immutable input data,
whether NWQLib measured it in a Run or a caller imported counts measured
elsewhere. `canonical_counts` maps every outcome once to the determinant label
that QSCI ranks and selects.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated
from uuid import uuid4

import numpy as np
from pydantic import Field

from nwqlib.core.records import InputRef, Record, Source, StrictInteger, Text
from nwqlib.ir.expressions import NonnegativeInt

_SOURCE = Source(name="nwqlib.qsci.occupation_counts", version="1", domain="occupation-number counts",
                 reference="docs/algorithms/qsci.md")


class CountStratum(Record):
    """One measurement setting of an `OccupationCounts`: its label, its bit map, its shots and where it came from.

    Build it with keyword arguments, for example
    `CountStratum(setting="pub_17", modes=(0, 1, 2, 3), shots=312)`.

    Attributes:
        setting: Required. Label of the measurement setting, such as the
            label of a preparation or of a submitted circuit.
        modes: Required. Classical bit k of an outcome reports the
            occupation of mode `modes[k]` of the Problem's `H`. Bit 0 is the
            rightmost character of a Qiskit bit string. Every mode appears
            exactly once.
        shots: Default `None`. Number of shots requested for this setting.
            When given, the counts of the setting must add up to it.
        preparation: Default `None`. Name of the state preparation measured
            by this setting. Several settings can measure one preparation.
        provenance: Default `()`. Pairs `(name, value)` of text that record
            where the counts came from, such as `("job", "d1umvq5...")`,
            `("pub", "17")` or `("backend", "ibm_fez")`. They are kept as
            given and do not change the analysis.
    """

    setting: Text
    modes: tuple[NonnegativeInt, ...]
    shots: Annotated[StrictInteger, Field(gt=0)] | None = None
    preparation: Text | None = None
    provenance: tuple[tuple[Text, Text], ...] = ()


@dataclass(frozen=True, eq=False, init=False)
class OccupationCounts:
    """Measured outcomes in the occupation-number basis, grouped by measurement setting.

    Build it with [`occupation_counts`][nwqlib.algorithms.qsci.acquisition.occupation_counts],
    or take it from a QSCI [Result](../../glossary.md#result) as
    `result.acquisition`. It holds every outcome with a positive count,
    including outcomes outside the requested electron numbers, so that
    `QSCI.analyze_counts` can use the same counts with another selection
    rule. It is immutable.

    Attributes:
        orbital_basis: Name of the orbital basis in which the occupations
            were measured. It must equal the `orbital_basis` of the
            [Problem](../../glossary.md#problem).
        num_bits: Number of classical bits of each outcome.
        strata: The `CountStratum` of each measurement setting, in order.
        reference: An `InputRef` whose `identity` names these counts and
            their settings. A [Plan](../../glossary.md#plan) that analyzes
            the counts records it.
    """

    orbital_basis: str
    num_bits: int
    strata: tuple
    reference: InputRef
    _words: np.ndarray
    _counts: np.ndarray
    _offsets: np.ndarray

    def __init__(self, *args, **kwargs):
        raise TypeError("build OccupationCounts with occupation_counts(...) or take result.acquisition")

    @classmethod
    def _make(cls, orbital_basis, num_bits, strata, words, counts, offsets, identity=None):
        for array in (words, counts, offsets):
            array.flags.writeable = False
        if identity is None:
            # Each imported set of counts gets its own name. Saving keeps it, so a
            # Plan and its saved counts stay associated; importing the same
            # numbers twice gives two names and two Plans.
            identity = f"occupation-counts:{uuid4()}"
        instance = object.__new__(cls)
        for name, value in (("orbital_basis", orbital_basis), ("num_bits", num_bits), ("strata", tuple(strata)),
                            ("reference", InputRef(identity=identity, representation="occupation counts",
                                                   source=_SOURCE)),
                            ("_words", words), ("_counts", counts), ("_offsets", offsets)):
            object.__setattr__(instance, name, value)
        return instance

    def __len__(self):
        """Number of stored outcomes, summed over the settings."""
        return len(self._counts)

    def __repr__(self):
        return (f"OccupationCounts({len(self.strata)} settings, {len(self)} outcomes, "
                f"{int(self._counts.sum(dtype=np.int64)) if len(self) else 0} shots, "
                f"orbital_basis={self.orbital_basis!r})")

    def outcomes(self, index):
        """Return the outcomes and counts of setting `index`.

        Args:
            index (int): Position of the setting in `strata`.

        Returns:
            (words, counts): A read-only `(n, ceil(num_bits/64))` uint64 array
                of outcome bits, word 0 holding classical bits 0 to 63, and a
                read-only int64 array of their positive counts.
        """
        start, end = int(self._offsets[index]), int(self._offsets[index + 1])
        return self._words[start:end], self._counts[start:end]

    def shots(self, index):
        """Return the total count of setting `index`."""
        return int(self.outcomes(index)[1].sum(dtype=np.int64))


def occupation_counts(strata, counts, *, orbital_basis):
    """Build `OccupationCounts` from one mapping of outcomes to counts per measurement setting.

    Args:
        strata (Sequence[CountStratum]): One record per setting, with its bit
            map and provenance. All settings have the same number of bits.
        counts (Sequence[Mapping[str | int, int]]): For each setting, its
            counts. A key is a bit string with classical bit 0 rightmost, as
            Qiskit prints counts, or a nonnegative integer whose bit k is
            classical bit k. Values are nonnegative integers. Outcomes with
            a zero count carry no information and are left out.
        orbital_basis (str): Name of the orbital basis in which the
            occupations were measured.

    Returns:
        counts (OccupationCounts): The counts, with outcomes in the order
            given.

    Raises:
        ValueError: If the settings disagree on the number of bits, a bit
            map does not list each mode once, a key does not fit the number
            of bits, a count is negative, a setting repeats an outcome, or
            a setting's counts do not add up to its `shots`.
    """
    strata = tuple(CountStratum.model_validate(item) for item in strata)
    counts = tuple(counts)
    if not strata or len(strata) != len(counts):
        raise ValueError("give one counts mapping for each of at least one CountStratum")
    num_bits = len(strata[0].modes)
    if num_bits < 1 or any(sorted(s.modes) != list(range(num_bits)) for s in strata):
        raise ValueError("each CountStratum.modes must list the modes 0..q-1 of H once, the same q for all settings")
    words_per_row = (num_bits + 63) // 64
    rows, weights, offsets = [], [], [0]
    for stratum, table in zip(strata, counts):
        seen = set()
        total = 0
        for key, value in table.items():
            if isinstance(key, str):
                if len(key) != num_bits or set(key) - {"0", "1"}:
                    raise ValueError(f"setting {stratum.setting!r}: outcome {key!r} is not a {num_bits}-bit string")
                outcome = int(key, 2)
            elif isinstance(key, (int, np.integer)) and not isinstance(key, bool) and 0 <= key < 1 << num_bits:
                outcome = int(key)
            else:
                raise ValueError(f"setting {stratum.setting!r}: outcome {key!r} is not a {num_bits}-bit outcome")
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
                raise ValueError(f"setting {stratum.setting!r}: counts must be nonnegative integers")
            if outcome in seen:
                raise ValueError(f"setting {stratum.setting!r} lists outcome {key!r} twice")
            seen.add(outcome)
            if value:
                rows.append(outcome)
                weights.append(int(value))
                total += int(value)
        if stratum.shots is not None and total != stratum.shots:
            raise ValueError(f"setting {stratum.setting!r}: counts add up to {total}, not to its shots={stratum.shots}")
        offsets.append(len(rows))
    words = np.zeros((len(rows), words_per_row), dtype=np.uint64)
    mask = (1 << 64) - 1
    for word in range(words_per_row):
        words[:, word] = np.array([(row >> (64 * word)) & mask for row in rows], dtype=np.uint64)
    return OccupationCounts._make(orbital_basis, num_bits, strata, words, np.array(weights, dtype=np.int64),
                                  np.array(offsets, dtype=np.int64))


@dataclass(frozen=True)
class CanonicalCounts:
    """Distinct measured determinants as canonical labels, with their pooled counts.

    The canonical label of a determinant is an unsigned integer whose bit i
    is alpha orbital i of the Problem's `alpha_modes` and whose bit `m + i`
    is beta orbital i of `beta_modes`, with `m = len(alpha_modes)`. Up to 64
    modes the labels are a uint64 array, and above that an object array of
    Python integers, so wider labels keep every bit.

    Attributes:
        labels: Distinct canonical labels of every outcome with a positive
            count, in increasing order, inside and outside the requested
            electron numbers.
        weights: int64 total count of each label over all settings.
        settings: One `(setting, shots, sector_shots, distinct)` tuple per
            setting: its label, its total count, the count of its outcomes
            with the requested electron numbers and its number of distinct
            outcomes.
    """

    labels: np.ndarray
    weights: np.ndarray
    settings: tuple


def canonical_permutation(problem):
    """Return the canonical bit of each mode of `problem.H`, as an int64 array indexed by mode."""
    position = np.empty(len(problem.alpha_modes) + len(problem.beta_modes), dtype=np.int64)
    position[list(problem.alpha_modes)] = np.arange(len(problem.alpha_modes))
    position[list(problem.beta_modes)] = len(problem.alpha_modes) + np.arange(len(problem.beta_modes))
    return position


def canonical_counts(problem, acquisition):
    """Map every outcome of `acquisition` once to its canonical determinant label and pool equal labels.

    Classical bit k of a setting reports mode `modes[k]` of `H`, which is
    canonical bit `canonical_permutation(problem)[modes[k]]`. Only the
    occupation pattern moves, so integer bit rearrangement is exact and no
    sign arises: a determinant's phase convention enters only through the
    Hamiltonian's matrix elements. Counts of equal labels from all settings
    are added. The settings are measurements of possibly different
    preparations, so the pooled counts are a mixture of their outcome
    distributions weighted by their shots, not a sample of one state.

    Raises:
        ValueError: If the counts name another orbital basis or measure
            another number of modes.
    """
    if acquisition.orbital_basis != problem.orbital_basis:
        raise ValueError(f"the counts were measured in orbital basis {acquisition.orbital_basis!r}, the Problem is "
                         f"written in {problem.orbital_basis!r}; occupations of one basis are other determinants "
                         "in another, so transform the counts or the Hamiltonian explicitly first")
    q = len(problem.alpha_modes) + len(problem.beta_modes)
    if acquisition.num_bits != q:
        raise ValueError(f"the counts have {acquisition.num_bits} bits per outcome, H has {q} modes")
    from .kernels import canonical_labels, pool_outcomes, popcount

    position = canonical_permutation(problem)
    m = len(problem.alpha_modes)
    pieces, settings = [], []
    for index, stratum in enumerate(acquisition.strata):
        raw, counts = acquisition.outcomes(index)
        labels = canonical_labels(raw, position[list(stratum.modes)], q)
        mask = (1 << m) - 1
        alpha = popcount(labels & (mask if labels.dtype == object else np.uint64(mask)))
        beta = popcount(labels >> (m if labels.dtype == object else np.uint64(m)))
        sector = (alpha == problem.n_alpha) & (beta == problem.n_beta)
        settings.append((stratum.setting, int(counts.sum(dtype=np.int64)),
                         int(counts[sector].sum(dtype=np.int64)), len(raw)))
        pieces.append((labels, counts))
    labels, weights = pool_outcomes(np.concatenate([piece[0] for piece in pieces]),
                                    np.concatenate([piece[1] for piece in pieces]))
    return CanonicalCounts(labels=labels, weights=weights, settings=tuple(settings))


def live_counts(plan, data):
    """Return the counts of a quantum QSCI Run as `OccupationCounts`, one setting per counts chunk, in Plan order.

    Each chunk is first matched to its Plan experiment, readout and
    completed attempt, then placed at its setting, so counts collected in
    any order export in the order of `plan.reconstruction.settings`, each
    with the provenance of its own chunk. Classical bit k of every setting
    reports mode k of `H`, as the Plan's measurement declares. Each setting
    records the run, attempt, job, chunk, preparation record, target and
    requested shots of its chunk. The identity of the counts names the Run
    and the attempt and chunk of each setting's table, so two exports of
    the same tables share one identity and exports that differ in any
    setting's table do not. Outcomes with a zero count are left out.
    Nothing is measured or simulated.

    Raises:
        ValueError: Unless the analysis has one count table for every setting
            of the Plan. The message names completed measurements of the
            missing settings.
    """
    from nwqlib.algorithms._eigen_support import matched_chunks

    rec = plan.reconstruction
    settings = {setting.experiment: setting for setting in rec.settings}
    requested = {experiment.name: plan._point_shots(experiment) for experiment in plan.experiments}
    targets = {receipt.content_id: receipt.target.name for receipt in data.receipts}
    returned = {}
    for chunk, _ in matched_chunks(plan, data):
        if chunk.observation.kind != "counts":
            raise ValueError("a quantum QSCI Run holds counts only")
        if chunk.experiment in returned:
            raise ValueError(f"the Run's counts are ambiguous: setting {chunk.experiment!r} returned twice")
        histogram = chunk.histogram()
        weights = np.asarray(histogram.weights, dtype=np.int64)
        keep = weights > 0
        total = int(weights.sum(dtype=np.int64))
        provenance = tuple((name, str(value)) for name, value in (
            ("run", chunk.run_id), ("attempt", chunk.attempt), ("job", chunk.job), ("chunk", chunk.chunk),
            ("prepared", chunk.prepared_id), ("target", targets.get(chunk.prepared_id)),
            ("requested_shots", requested[chunk.experiment])) if value is not None)
        returned[chunk.experiment] = (
            CountStratum(setting=chunk.experiment, modes=tuple(range(rec.num_modes)), shots=total or None,
                         preparation=settings[chunk.experiment].identity, provenance=provenance),
            np.asarray(histogram.packed_indices(), dtype=np.uint64)[keep], weights[keep])
    missing = [name for name in settings if name not in returned]
    if missing:
        # A completed table can be absent from the analysis even after
        # collection if it has not been chosen for its setting.
        receipts = {receipt.content_id: receipt for receipt in data.receipts}
        missing_settings = set(missing)
        completed = {}
        for event in data.trace.events:
            receipt = receipts.get(event.prepared_id)
            if event.status == "completed" and receipt is not None and receipt.realization.experiment in missing_settings:
                completed.setdefault(receipt.realization.experiment, []).append(event.attempt)
        detail = "" if not completed else (
            f". Completed measurements by setting and attempt: {completed}. Choose one attempt for each such "
            "setting with run.collect(run.completed_observation(attempt), primary=True), then call run_counts(run) again")
        raise ValueError(f"the Run's counts are incomplete: the Plan measures {len(settings)} settings, "
                         f"and {missing} have no count table in the analysis{detail}")
    # A quantum Plan measures at least one setting, and each returned exactly once.
    strata, words, counts = zip(*(returned[name] for name in settings))
    offsets = np.cumsum([0, *(len(piece) for piece in counts)], dtype=np.int64)
    # One Run can hold several tables of a setting, so the name lists the attempt
    # and chunk of the table chosen for each setting, in Plan order. Exporting the
    # same choice again gives the same name; choosing another table gives another
    # name, and so another analysis Plan.
    chosen = ",".join(f"{info['attempt']}/{info['chunk']}" for info in (dict(s.provenance) for s in strata))
    return OccupationCounts._make(
        rec.measurement_problem.orbital_basis, rec.num_modes, strata, np.ascontiguousarray(np.concatenate(words)),
        np.concatenate(counts), offsets, identity=f"run-counts:{data.trace.run_id}:{chosen}")


def run_counts(run):
    """Return the occupation counts collected for each setting of a quantum QSCI Run, with or without a Result.

    Use it when the analysis of a completed [Run](../../glossary.md#run)
    failed for a reason that depends on the counts, for example `max_bytes`
    at the dimension reached, or to analyze the same counts with another
    rule. The counts and their per-setting provenance (run, attempt, job,
    PUB (primitive unified bloc) position, preparation record, target and
    requested shots) are those that `QSCIResult.acquisition` returns. Pass
    them to `QSCI.analyze_counts`, which measures nothing. If all settings
    returned counts and the analysis exceeded its memory limit, reopen
    the Run with its matching backend and choose a new limit in bytes.

        with nwqlib.load_run(directory, backend=backend) as run:
            counts = run_counts(run)
            measured = run.plan.reconstruction.measurement_problem
            method = run.plan.method.revise(max_bytes=budget_in_bytes)
        result = method.analyze_counts(measured, acquisition=counts)

    Args:
        run (Run): An open Run of a quantum QSCI Plan, for example from
            `nwqlib.load_run`.

    Returns:
        counts (OccupationCounts): One counts table per setting in Plan
            order. A guided setting can combine several allocations.

    Raises:
        TypeError: If `run` is not a Run of a QSCI Plan.
        ValueError: If the Run analyzed counts supplied to
            `QSCI.analyze_counts`, which are that Run's input, or if any
            setting lacks a unique count table for analysis. For a missing
            table, the message lists completed attempts. Choose the one to
            use with `run.collect(run.completed_observation(attempt), primary=True)`
            and export again without running the circuit again.
    """
    from .method import QSCI

    plan = getattr(run, "plan", None)
    if plan is None or not isinstance(plan.method, QSCI):
        raise TypeError("run_counts reads a Run of a QSCI Plan")
    if plan.reconstruction.acquisition is not None:
        raise ValueError("this Run analyzed supplied counts; they are its input, not a measurement")
    return live_counts(plan, run._fixed_data())


def write_counts(files, name, acquisition):
    """Save an `OccupationCounts` once as three NPY arrays and a JSON description, and return the description."""
    return dict(orbital_basis=acquisition.orbital_basis, num_bits=acquisition.num_bits,
                identity=acquisition.reference.identity,
                strata=[s.model_dump(mode="json") for s in acquisition.strata],
                words=files.write_array(f"{name}.words.npy", acquisition._words),
                counts=files.write_array(f"{name}.counts.npy", acquisition._counts),
                offsets=files.write_array(f"{name}.offsets.npy", acquisition._offsets))


def read_counts(files, data):
    """Restore saved `OccupationCounts` after checking the array headers, without rescanning the counts.

    The saved identity is kept, as for the other saved inputs, so a restored
    Plan keeps the identity of the counts it was planned with.
    """
    strata = tuple(CountStratum.model_validate(item) for item in data["strata"])
    words, counts, offsets = (files.read_array(data[key]) for key in ("words", "counts", "offsets"))
    width = (data["num_bits"] + 63) // 64
    if (words.dtype != np.uint64 or words.ndim != 2 or words.shape[1] != width or counts.dtype != np.int64
            or counts.shape != (len(words),) or offsets.dtype != np.int64 or offsets.shape != (len(strata) + 1,)
            or offsets[0] != 0 or offsets[-1] != len(words)):
        raise ValueError("saved occupation counts differ from their declared layout")
    return OccupationCounts._make(data["orbital_basis"], data["num_bits"], strata, words, counts, offsets,
                                  identity=data["identity"])
