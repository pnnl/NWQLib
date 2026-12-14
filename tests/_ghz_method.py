"""The GHZ Method of docs/own_circuit.md in an importable module, saved with `FixedCircuitArchive`.

A Run or Result saved by one process reopens in another only when both import
the Method and its Records from the same module, because the saved data name
each class by module and qualified name. The test suite imports this module
as ``_ghz_method`` in both.
"""

from typing import ClassVar

from qiskit import QuantumCircuit

from nwqlib.algorithms import ApplicabilityError
from nwqlib.algorithms.authoring import FixedCircuitArchive, MethodCase
from nwqlib.algorithms.protocol import AlgorithmDescriptor, Method
from nwqlib.blocks import SelectedConstruction, select_preparation
from nwqlib.core import Record
from nwqlib.core.analysis import Result
from nwqlib.core.planning import Experiment, ObservationSpec, Plan
from nwqlib.ir import Allocate, BlockCall, ClassicalValue, Definition, Measure, PortMap, Program, Register, Sequence
from nwqlib.problems.inputs import state_input


class GHZProblem(Record):
    qubits: int = 2

    def default_output(self):
        return GHZCounts()


class GHZCounts(Record):
    pass


class GHZResult(Result):
    counts: tuple[tuple[str, int], ...]

    def validate_plan(self, plan):
        """Require distinct bit strings of the Plan's qubit count with nonnegative counts.

        Noisy outcomes other than all zeros and all ones, and fewer returned
        shots than requested, are lawful counts of the same measurement.
        """
        self._validate_common_plan(plan, Plan)
        width = plan.problem.qubits
        if (len({bits for bits, _ in self.counts}) != len(self.counts)
                or any(len(bits) != width or set(bits) - {"0", "1"} or count < 0 for bits, count in self.counts)):
            raise ValueError(f"GHZ counts must be distinct {width}-bit strings with nonnegative counts")


def ghz_circuit(qubits):
    circuit = QuantumCircuit(qubits)
    circuit.h(0)
    for target in range(1, qubits):
        circuit.cx(0, target)
    return circuit


def ghz_program(qubits, body):
    nodes = {
        "allocate": Allocate(wire="q"),
        "body": BlockCall(signature="body", ports=(PortMap(port="system", wire="q"),)),
        "measure": Measure(wire="q", result="c"),
        "root": Sequence(children=("allocate", "body", "measure")),
    }
    return Program(root="root", registers=(Register(name="q", width=qubits),),
                   signatures=(body.record.signature,),
                   classical=(ClassicalValue(name="c", dtype="bits", width=qubits),),
                   definitions=tuple(Definition(id=name, node=node) for name, node in nodes.items()))


class GHZMethod(FixedCircuitArchive, Method):
    descriptor: ClassVar[AlgorithmDescriptor] = AlgorithmDescriptor(method="ghz_counts", version="1")
    result_type: ClassVar[type[Result]] = GHZResult
    problem_type: ClassVar[type] = GHZProblem
    output_type: ClassVar[type] = GHZCounts

    def plan(self, problem, *, output, execution, shots, rng):
        if (not isinstance(problem, GHZProblem) or not isinstance(output, GHZCounts)
                or execution != "quantum" or shots is None):
            raise ApplicabilityError("ghz_counts returns the counts of a GHZProblem and needs "
                                     "quantum execution with a shot count")
        body = select_preparation("body", state_input(ghz_circuit(problem.qubits)))
        return Plan(problem=problem, method=self, output=output, execution=execution, shots=shots,
                    randomness=rng.snapshot(),
                    construction=SelectedConstruction(program=ghz_program(problem.qubits, body),
                                                      selections=(body.record,)),
                    experiments=(Experiment(name="ghz", setting="computational",
                                            observation=ObservationSpec(kind="counts", shots=shots)),),
                    )._bind(blocks=(body,))

    def analyze(self, plan, data, *, settings):
        if settings:
            raise ValueError("GHZMethod has no reanalysis settings")
        (chunk,) = data.observations.chunks
        histogram = chunk.histogram()
        outcomes = zip(histogram.index_list(), histogram.weights.tolist())
        return GHZResult(plan_id=plan.content_id, construction_id=plan.construction.content_id,
                         observation_id=data.observations.content_id, contribution_ids=(chunk.content_id,),
                         counts=tuple((format(index, f"0{histogram.width}b"), count) for index, count in outcomes))


def case():
    """Three qubits, 100 noiseless Aer shots: only 000 and 111, together all returned shots.

    Each outcome must carry the count of its own bin in the saved observation
    (`ObservationChunk.values`, one `CountBin` per bit string), so a Result
    with the two counts exchanged fails as well.

    The wrong Result prefixes one outcome with a 0. It is a valid GHZResult
    record, and only `validate_plan` can see that the Plan measures 3 bits.
    """
    from nwqlib import prepare, submit

    def evaluate(plan):
        prepared = prepare(plan)
        with prepared.run as run:
            submit(prepared)
            return run.wait()

    def accepts(result):
        (chunk,) = result.data.observations.chunks
        saved = {item.bits: item.count for item in chunk.values}
        return (dict(result.counts) == saved and set(saved) <= {"000", "111"}
                and sum(saved.values()) == chunk.returned_shots == 100)

    def invalid_result(result):
        (bits, count), *rest = result.counts
        return result.revise(counts=(("0" + bits, count), *rest))

    return MethodCase(method=GHZMethod(), problem=GHZProblem(qubits=3), evaluate=evaluate, accepts=accepts,
                      invalid_result=invalid_result, shots=100, seed=7)
