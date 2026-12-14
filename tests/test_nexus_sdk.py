"""Local circuit conversion and request validation with the installed Nexus SDK."""

from inspect import signature
import json
from math import pi

import numpy as np
import pytest
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.circuit.library import UnitaryGate
from scipy.linalg import expm

from _preparation_io import IO
from nwqlib.backends.nexus import NexusBackend, _same_association
from nwqlib.core.planning import ObservationSpec, RuntimeOptions
from nwqlib.execution import RegisterMap

qnx = pytest.importorskip("qnexus")
pytest.importorskip("pytket.extensions.qiskit")

from pytket import Circuit  # noqa: E402
from pytket.circuit import OpType  # noqa: E402


@pytest.fixture
def backend():
    return NexusBackend(project="local", device="H2-1LE", max_input_bytes=100_000, max_cost_hqc=0)


def convert(backend, circuit):
    return backend.prepare_local(circuit, observation=ObservationSpec(kind="counts", shots=3),
        runtime=RuntimeOptions(seed=7), position=len(circuit.data), source_definitions=(),
        run=IO(), snapshot="conversion")


def test_new_named_credential_requires_sdk_support_before_remote_work(backend):
    named = backend.revise(credential_name="lab")
    if all("credential_name" in signature(start).parameters
           for start in (qnx.start_compile_job, qnx.start_execute_job)):
        assert named._job_credentials() == {"credential_name": "lab"}
    else:
        with pytest.raises(ValueError, match="cannot submit with credential_name"):
            named.admit_preparation_request()
        with pytest.raises(ValueError, match="cannot submit with credential_name"):
            convert(named, QuantumCircuit(1, 1))


def test_h2_job_association_preserves_shot_order_and_target_across_sdk_schemas(backend):
    # qnexus 0.49 included three disabled options that 0.52 omits.
    # Only equivalent settings may match the original job description.
    actual = backend._association(["first", "second"], [3, 7], IO())
    config = dict(type="QuantinuumConfig", device_name="H2-1LE", simulator="state-vector",
        machine_debug=False, attempt_batching=False, batch_id=None, allow_implicit_swaps=True,
        postprocess=False, noisy_simulation=True, target_2qb_gate=None, user_group=None,
        max_batch_cost=None, compiler_options=None, no_opt=True, allow_2q_gate_rebase=False,
        leakage_detection=False, simplify_initial=False, max_cost=None, error_params=None)
    if "postprocess" in json.loads(actual)["backend_config"]:
        for key in ("postprocess", "user_group", "max_cost"):
            del config[key]
    stored = dict(programs=["first", "second"], shots=[3, 7], project=backend.project,
        backend_config=config, credential_name=None, target_region="us", optimization_level=1, max_cost_hqc=0.0)
    alternate = json.dumps(stored, separators=(",", ":"))
    assert _same_association(alternate, actual)
    assert not _same_association(alternate, backend._association(["first", "second"], [7, 3], IO()))
    assert not _same_association(alternate, backend._association(["second", "first"], [3, 7], IO()))
    assert not _same_association(alternate, backend.revise(device="H2-2LE")._association(
        ["first", "second"], [3, 7], IO()))


def test_real_converter_payload_bit_order_and_round_trip(backend):
    circuit = QuantumCircuit(QuantumRegister(2, "q"), ClassicalRegister(1, "z"), ClassicalRegister(2, "a"))
    circuit.global_phase = pi / 2
    circuit.x(1)
    circuit.cx(1, 0)
    circuit.rz(pi / 2, 1)
    circuit.measure(1, 0)
    circuit.measure(0, 2)
    data = convert(backend, circuit)
    assert backend.restore_preparation(data.model_dump_json().encode(), run=IO()) == data
    native = Circuit.from_dict(json.loads(data.circuit_json))
    # Rz(theta) = exp(-i*theta/2) U(0,0,theta), so lowering Rz(pi/2)
    # subtracts pi/4 from the original pi/2. pytket uses half-turns.
    assert float(native.phase) == 0.25
    commands = native.get_commands()
    cx, = [command for command in commands if command.op.type == OpType.CX]
    assert [qubit.index[0] for qubit in cx.qubits] == [1, 0]
    phase_gate, = [command for command in commands
                   if command.op.type == OpType.U3 and float(command.op.params[0]) == 0]
    assert tuple(float(p) for p in phase_gate.op.params) == (0., 0., 0.5)
    assert phase_gate.qubits[0].index == [1]
    measured = {(command.qubits[0].index[0], command.bits[0].reg_name, command.bits[0].index[0])
                for command in commands if command.op.type == OpType.Measure}
    assert measured == {(1, "z", 0), (0, "a", 1)}
    assert data.bits == (("z", 0), ("a", 0), ("a", 1))
    assert data.classical_layout == (RegisterMap(name="z", bits=(0,)), RegisterMap(name="a", bits=(1, 2)))


def test_local_conversion_lowers_dense_unitaries_exactly(backend):
    rng = np.random.default_rng(3)
    x = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    unitary = expm(-1e-6j * (x + x.conj().T) / 2)
    circuit = QuantumCircuit(2, 1)
    circuit.append(UnitaryGate(unitary), [0, 1])
    data = convert(backend, circuit)
    # pytket orders |q0 q1> and Qiskit orders |q1 q0>. Exchange indices
    # 1 and 2 on both axes. The 4x4 roundoff allowance of 1e-13 separates
    # the exact synthesis from the 1e-6 error of Qiskit's usual lowering.
    order = [0, 2, 1, 3]
    native = Circuit.from_dict(json.loads(data.circuit_json))
    assert np.abs(native.get_unitary()[np.ix_(order, order)] - unitary).max() <= 1e-13
