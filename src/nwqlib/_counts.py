"""Identifiers of the sampling behind sets of counts, from preparation records and provider job coordinates.

The identifiers record known reuse of a sampling stream, not circuit
equivalence or statistical independence. This module traverses no backend
circuit, hashes no saved circuit data, does no numerical work and runs nothing.
"""

from dataclasses import dataclass
from hashlib import sha256

from nwqlib._limits import memory_limit
from nwqlib.execution import PreparedArtifact


_CLOUD_PROVIDERS = {"ibm", "ionq", "nexus"}


@dataclass(frozen=True)
class CountsSource:
    """Identifier of one set of counts and of its fixed sampling stream, if any.

    ``kind`` is ``fixed_seed`` when the preparation record fixes the sampler
    seed, ``unknown`` when sampling semantics are not recorded, or the
    record's own sampling kind otherwise. ``identified`` records whether
    the preparation or completed acquisition has the required provenance.
    ``cloud`` identifies an acquisition with a cloud provider's job coordinates.
    """

    identity: str
    stream: str | None
    kind: str
    identified: bool = True
    cloud: bool = False


class CountsSources:
    """Sampling identifiers, within byte limits, for the submission checks of one Run or for one reduction.

    Likelihood-based estimators multiply the likelihoods of sets of counts and
    so assume those sets are independent samples. A backend sampler with a
    fixed seed returns the same counts for the same circuit and context.
    Feeding that set in twice, or two queries sharing one seeded stream, would
    count one set of samples as independent evidence more than once and
    overstate confidence. This class derives a sampling identifier from the
    preparation record (seed, backend configuration, target, compiler,
    environment and the prepared point), refuses a new submission whose
    stream is already used, and refuses a reduction that would count one set
    of counts twice. Reading the same data collection again, for example while
    a pending job is recovered, stays allowed. It is used by the Run's
    submission checks, by the reduction of expectation counts and by the QPE
    likelihood controllers.
    """

    def __init__(self, receipt_for, acquisition_for, *, max_bytes=None):
        self.receipt_for, self.acquisition_for = receipt_for, acquisition_for
        self.max_bytes = max_bytes
        self.preparations = {}
        self.counted, self.streams = {}, {}

    def _identity(self, fields):
        """Return "sha256:" plus the hex digest of the _run_journal JSON encoding of fields."""
        from nwqlib._run_journal import encode
        # Bound the portable scalar JSON plus UTF-8 copy before encoding. The
        # bound, a third of max_bytes or of the physical memory when it is
        # None, is an untuned allowance. Without a reported memory size no
        # bound applies. The Run accounts for cumulative receipt and data
        # storage. No backend circuit or payload is hashed here.
        limit = memory_limit(self.max_bytes)
        encoded = encode(fields, None if limit is None else limit // 3)
        return "sha256:" + sha256(encoded.encode("utf-8")).hexdigest()

    def _preparation(self, prepared_id, *, receipt=None):
        """Return the cached CountsSource that one preparation record determines.

        A fixed-seed record yields a stream identifier (seed, backend
        configuration, target, compiler and environment) and a counts
        identifier that adds the prepared point, construction, observation,
        native basis, logical-to-native map and logical and native layouts.
        Preparations with equal counts identifiers give one set of counts,
        since the fixed seed reproduces their counts. Without a record the
        kind is ``unknown``. Otherwise the record's own sampling kind is kept,
        and resolve derives the identifier from the data collection that took
        place. Raises ValueError for a record that is not a counts preparation.
        """
        cached = self.preparations.get(prepared_id)
        if cached is None:
            # A preparation joins this index only when its submission
            # commits. Until then the caller supplies the record.
            supplied = receipt is not None
            if not supplied:
                receipt = self.receipt_for(prepared_id)
            if receipt is not None and (type(receipt) is not PreparedArtifact or receipt.observation.kind != "counts"):
                raise ValueError("counts source requires its actual counts preparation receipt")
            if receipt is None or receipt.counts_sampling.kind != "fixed_seed":
                cached = CountsSource("", None, "unknown" if receipt is None else receipt.counts_sampling.kind,
                                      identified=receipt is not None)
            else:
                # Only effective seed and actual producer context determine the
                # stream. Runtime ancestry and fresh preparation UUIDs do not.
                stream = self._identity(("nwqlib.counts-stream/1", receipt.counts_sampling.seed,
                    receipt.backend_configuration_id, receipt.target, receipt.compiler, receipt.environment))
                identity = self._identity(("nwqlib.seeded-counts/1", stream,
                    receipt.realization_id, receipt.construction_id, receipt.observation,
                    receipt.native_basis, receipt.logical_to_native,
                    receipt.native_quantum_layout, receipt.native_classical_layout,
                    receipt.quantum_layout, receipt.classical_layout))
                cached = CountsSource(identity, stream, "fixed_seed")
            if not supplied:
                self.preparations[prepared_id] = cached
        return cached

    def admit_preparation(self, receipt, *, provider=None):
        """Check a prospective receipt and return its source without reserving the stream."""
        source = self._preparation(receipt.content_id, receipt=receipt)
        if not source.identified:
            raise ValueError("count likelihood updates require an identified preparation")
        if source.kind == "unknown" and provider not in _CLOUD_PROVIDERS:
            raise ValueError("independent count likelihoods require known sampling preparation semantics")
        if source.kind == "fixed_seed" and (source.identity in self.counted or source.stream in self.streams):
            raise ValueError("one fixed sampling stream cannot supply another independent likelihood population")
        return source

    def reserve_preparation(self, prepared_id):
        """Keep a saved fixed stream, including unused or uncertain attempts.

        Keeping the stream does not claim observed counts. The completed data
        collection is still joined and checked by require_independent.
        """
        source = self._preparation(prepared_id)
        if source.kind == "fixed_seed":
            self.streams.setdefault(source.stream, source.identity)

    def resolve(self, prepared_id, attempt):
        """Return the CountsSource of one attempt of a preparation.

        A fixed-seed preparation is its own source. Any other preparation is
        identified by the provider coordinates of the data collection that took
        place (provider, account, instance, project, region, cluster, host,
        job, child job, item and result key), so that one preparation can
        supply several fresh sets of counts. An attempt without a provider job
        locator is an unresolved gap of kind ``unknown``. Raises ValueError when the
        attempt's submission item names another preparation.
        """
        cached = self._preparation(prepared_id)
        if cached.kind == "fixed_seed":
            return cached
        submission, item = self.acquisition_for(attempt)
        if item.prepared_id != prepared_id:
            raise ValueError("counts source differs from its actual submission item")
        # An unresolved intent is a gap, never a fresh observed population.
        if submission.locator is None:
            return CountsSource(self._identity(("nwqlib.unresolved-counts/1", submission.run_id, attempt)),
                                None, "unknown", identified=False)
        locator = submission.locator
        identity = self._identity(("nwqlib.acquired-counts/1", locator.provider, locator.account,
            locator.instance, locator.project, locator.region, locator.cluster, locator.host,
            locator.job_id, item.child_job, item.item, item.result_key))
        return CountsSource(identity, None, cached.kind, identified=cached.identified,
                            cloud=locator.provider in _CLOUD_PROVIDERS)

    def observation(self, chunk):
        """Return the CountsSource of an observed chunk after checking its preparation record.

        When a record exists, it must record the chunk's Plan, point,
        observation, layouts and population field. Raises ValueError otherwise.
        """
        receipt = self.receipt_for(chunk.prepared_id)
        if receipt is not None and (receipt.plan_id != chunk.plan_id or receipt.realization_id != chunk.realization_id
                or receipt.observation != chunk.observation or receipt.quantum_layout != chunk.quantum_layout
                or receipt.classical_layout != chunk.classical_layout or receipt.population != chunk.population):
            raise ValueError("counts preparation differs from its actual observed point/readout")
        return self.resolve(chunk.prepared_id, chunk.attempt)

    def require_independent(self, chunk):
        """Require an attributable acquisition and reject known reuse before a likelihood update.

        Reading the same data collection again is allowed when a pending job is
        recovered. It does not permit a second likelihood update, a saved
        transition that belongs to the controller. Distinct seeds or data
        collections still need the model's assumptions.
        """
        source = self.observation(chunk)
        if not source.identified or (source.kind == "unknown" and not source.cloud):
            raise ValueError("count likelihood updates require an identified source of count data")
        previous = self.counted.get(source.identity)
        if previous is not None and previous != chunk.acquisition_key:
            raise ValueError("one frozen counts source cannot supply independent likelihood populations")
        if source.stream is not None and self.streams.get(source.stream, source.identity) != source.identity:
            raise ValueError("different queries sharing one fixed sampling stream cannot supply independent likelihood populations")
        self.counted[source.identity] = chunk.acquisition_key
        if source.stream is not None:
            self.streams[source.stream] = source.identity
