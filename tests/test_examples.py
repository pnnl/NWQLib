"""Example notebooks and documentation examples: agreement with their sources and execution with scientific checks."""

from __future__ import annotations

import ast
import builtins
import importlib
from pathlib import Path
import re
from runpy import run_path
import subprocess
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = REPO_ROOT / "examples"
BUILDER = EXAMPLES_DIR / "generators" / "build_notebooks.py"
NOTEBOOKS = tuple(sorted(path.stem for path in (EXAMPLES_DIR / "generators").glob("*.py") if path != BUILDER))
# A hang guard for one notebook, not a timing qualification.
NOTEBOOK_TIMEOUT_SECONDS = 900

# Each check runs in the executed notebook's namespace and compares a reported
# quantity with a reference that the notebook computes independently of the
# quantum method (FCI, np.linalg.solve, expm, grid evaluation, Euler formula).
CHECKS = {
    "quantinuum_nexus_run": """
import sys
assert ACCOUNT_ACTION is None and PROJECT_ACTION is None and project is None and not RUN_NEXUS
assert "qnexus" not in sys.modules
assert len(plan.experiments) == 6 and plan.shots == 2000
assert np.all(recorded_counts.sum(axis=2) == plan.shots)
# The independently fitted energy may differ from the continuous fit by half a grid interval.
assert abs(grid_energy - 0.20048832874515776) < (energies[1] - energies[0]) / 2
# These three sampled signals probe exp(-ip*tau*0.2), with mean of +/-1 and 2000 shots per component.
assert np.max(np.abs(means - np.column_stack((np.cos(0.4*powers), -np.sin(0.4*powers))))) < 5 / np.sqrt(2000)
""",
    "ionq_emulator_run": """
import sys
import numpy as _np
# Run All reads the published counts and leaves the live paths unused.
assert ACTION is None and restored is None and "nwqlib.backends.ionq" not in sys.modules
assert len(plan.experiments) == 1 and plan.shots == sum(recorded_counts.values()) == 64
# Outcome energies against the diagonal of H = 0.25 Z(x)I + 0.75 I(x)Z built from Kronecker products, whose left
# factor acts on qubit 1, so the basis index int(key, 2) has qubit 0 as its lowest bit. The state |01> is index 1,
# so the exact energy is that diagonal entry, -0.5, and NWQLib's exact readout gives it within rounding.
_Z = _np.diag([1.0, -1.0])
_diagonal = _np.diag(0.25 * _np.kron(_Z, _np.eye(2)) + 0.75 * _np.kron(_np.eye(2), _Z))
assert all(outcome_energy(key) == _diagonal[int(key, 2)] for key in ("00", "01", "10", "11"))
assert _diagonal[1] == -0.5
assert abs(nwqlib.solve(problem, method=ExpectationMethod(), progress=False).value + 0.5) < 1e-12
# The replay of the recorded counts equals the energy of NWQLib's saved Result of that run, and the exchanged reading
# weights each count by the diagonal entry of its reversed key. Both sides are sums of a few hundred dyadic
# rationals, so 1e-12 covers any difference in the order of summation.
assert abs(energy(recorded_counts) - recorded_value) < 1e-12
assert abs(energy(recorded_counts, exchanged=True) - sum(
    _diagonal[int(key[::-1], 2)] * count for key, count in recorded_counts.items()) / 64) < 1e-12
""",
    "gcim_lanczos_qpe_eigenvalue_intro": """
assert abs(result.eigenvalue - E_FCI) < CHEMICAL_ACCURACY
assert max(abs(lanczos_errors[-1]), abs(qcels_errors[-1])) < MILLIHARTREE * CHEMICAL_ACCURACY
# In the Pauli-sum branch a two-state basis spans the H2 ground state, so both methods reach the
# exact-diagonalization energy.
assert max(abs(my_lanczos.eigenvalue - my_exact), abs(my_adapt.eigenvalue - my_exact)) < 1e-10
# The H2 circuits reproduce the exact evaluation. They are one circuit per pair of the two-state basis,
# whose full-product circuits also give the gradients of both screenings.
assert abs(h2_circuits.eigenvalue - h2_exact.eigenvalue) < 1e-10
assert len({chunk.attempt for chunk in h2_circuits.data.observations.chunks}) == 3
# The commutators of the chain do not depend on the readout, so both plans share one table, and only the plan with
# shots groups its strings for measurement.
assert {k: v for k, v in exact_table.items() if k != "groups"} == {k: v for k, v in sampled_table.items() if k != "groups"}
assert exact_table["groups"] == 0 < sampled_table["groups"]
""",
    "gcim_qfd_shallow_workflows": """
# FCI references: PySCF's CASCI over all orbitals against the lowest eigenvalue of the dense qubit Hamiltonian.
assert abs(E_FCI - np.linalg.eigvalsh(h2.hamiltonian.to_matrix())[0]) < 1e-10
assert abs(E4_FCI - np.linalg.eigvalsh(h4.hamiltonian.to_matrix())[0]) < 1e-10
# The QFD powers 0, 1, 2 and the determinants |1100>, |0011> span the H2 ground state, so exact readout reaches FCI
# with either pair preparation, and the Pauli-sum template reaches the eigvalsh value of my_H.
assert max(abs(run.eigenvalue - E_FCI) for run in (result, controlled, fixed_exact)) < 1e-10
assert abs(my_qfd.eigenvalue - my_exact) < 1e-10
# Prefix preparation: diagonal pairs are uncontrolled and equal, no pair costs more CX than its controlled form,
# and the pair (1, 2) applies V without control and one controlled V, the circuits of pairs (1, 1) and (0, 1).
cx = dict(zip(pair_names, cx_prefix))
assert all(p <= c for p, c in zip(cx_prefix, cx_controlled)) and sum(cx_prefix) < sum(cx_controlled)
assert all(cx[name] == c for name, c in zip(pair_names, cx_controlled) if name in ("pair_1_1", "pair_2_2"))
assert cx["pair_1_2"] == cx["pair_1_1"] + cx["pair_0_1"]
# Every nonidentity H2 term is diagonal in some group basis. With G groups, b = 2 states have b(b+1)G/2 settings
# real-only and b**2 G with both parts, and M = 3 QFD powers M**2 G, each with 4096 shots.
G = len(groups)
labels = [label for label, _ in h2.hamiltonian.to_list() if set(label) != {"I"}]
assert all(any(all(p in ("I", b) for p, b in zip(label, basis)) for basis in groups) for label in labels)
assert [len(planned.experiments) for planned, _ in measured.values()] == [3 * G, 4 * G, 9 * G]
assert [amount(estimate(planned), "shots") for planned, _ in measured.values()] == [4096 * k * G for k in (3, 4, 9)]
# H4 with exact matrix elements: Rayleigh-Ritz values lie at or above FCI up to rounding, bounded chains respect
# max_chain_length, a QFD basis that contains another gives no higher value, and the default and L = 2 bases reach FCI.
values = [run.eigenvalue for run in (*adapt_runs.values(), *qfd_runs.values())]
assert all(value >= E4_FCI - 1e-9 for value in values)
for label, run in adapt_runs.items():
    if run.plan.method.basis_growth is not None:
        assert all(len(chain) <= run.plan.method.basis_growth.max_chain_length for chain in run.basis)
three, five = qfd_runs.values()
assert five.eigenvalue <= three.eigenvalue + 1e-12
assert abs(adapt_runs["default growth, 8 iterations"].eigenvalue - E4_FCI) < 1e-8
assert abs(adapt_runs["BoundedRitzGrowth(max_chain_length=2), 15 rounds"].eigenvalue - E4_FCI) < 1e-8
# 26 qubits, planning only. G = 2 groups: FixedGCIM b(b+1)G/2 = 12 real-only settings, QFD M**2 G = 18. CX per shot:
# FixedGCIM controls both occupation states of each off-diagonal setting, one CX per occupied qubit, 3 pairs x G
# settings. QFD with one order-2 substep applies each word of weight w twice, 4(w-1) CX without control and 4w with
# control, so V costs C_U = 4(sum w - L) and controlled V C_C = 4 sum w for the L = 64 words, and the prefix pairs
# (0,0), (0,1), (0,2), (1,1), (1,2), (2,2) use 0, C_C, 2C_C, C_U, C_U + C_C and 2C_U over 2, 4, 4, 2, 4 and 2 settings.
fixed_large, qfd_large = large_costs.values()
weights = [sum(p != "I" for p in label) for label, _ in chain_terms]
C_U, C_C = 4 * (sum(weights) - len(weights)), 4 * sum(weights)
ones = [sum(bits) for bits in occupations]
assert [len(planned.experiments) for planned in large_plans.values()] == [12, 18]
assert [amount(cost, "shots") for cost in large_costs.values()] == [8192 * 12, 8192 * 18]
assert {amount(cost, "logical_width", "logical_device") for cost in large_costs.values()} == {27}
assert amount(fixed_large, "cx") == 8192 * 2 * sum(ones[i] + ones[j] for i in range(3) for j in range(i + 1, 3))
assert amount(qfd_large, "cx") == 8192 * (2 * (C_U + 2 * C_U) + 4 * (C_C + 2 * C_C + C_U + C_C))
assert large_peak < 2**26
""",
    # The notebook builds its references from the integrals with its own Jordan-Wigner action, without NWQLib.
    "ibm_hardware_run": """
import json as _json
from contextlib import redirect_stdout as _redirect
from io import StringIO as _StringIO
from itertools import combinations as _combinations
from math import atan2 as _atan2, cos as _cos, pi as _pi, sin as _sin, sqrt as _sqrt
from types import SimpleNamespace as _Stub

# Exact sector energy in the site basis, independent of the orbital rotation, the QSCI kernels and the data
# module: hopping t = -1 on the 28 two-electron states of each spin (adjacent sites, so no fermion sign) as a
# Kronecker sum, U = 4 times the doubly occupied sites on the diagonal, one 784 x 784 eigensolve.
_L, _t, _U = 8, -1.0, 4.0
_states = [sum(1 << i for i in pair) for pair in _combinations(range(_L), 2)]
_position = {state: k for k, state in enumerate(_states)}
_hop = np.zeros((len(_states), len(_states)))
for _k, _s in enumerate(_states):
    for _i in range(_L - 1):
        for _a, _b in ((_i, _i + 1), (_i + 1, _i)):
            if _s >> _b & 1 and not _s >> _a & 1:
                _hop[_position[_s ^ 1 << _b ^ 1 << _a], _k] += _t
_eye = np.eye(len(_states))
_onsite = np.array([[_U * bin(a & b).count("1") for b in _states] for a in _states]).ravel()
_exact = np.linalg.eigvalsh(np.kron(_hop, _eye) + np.kron(_eye, _hop) + np.diag(_onsite))[0]
# Eigensolve of a symmetric matrix with entries at most 8 Ha: 1e-10 covers its rounding.
assert abs(_exact - SECTOR_GROUND_ENERGY_HA) < 1e-10
# Closed form of the reference determinant, two electrons of each spin in Hückel orbitals 0 and 1:
# 2 (eps_0 + eps_1) + U sum_j (phi_0(j)^2 + phi_1(j)^2)^2, eps_k = 2 t cos(pi (k+1)/9).
_phi = [[_sqrt(2 / 9) * _sin(_pi * (k + 1) * (j + 1) / 9) for k in range(2)] for j in range(_L)]
_closed = 2 * sum(2 * _t * _cos(_pi * (k + 1) / 9) for k in range(2)) + _U * sum((p0**2 + p1**2)**2 for p0, p1 in _phi)
assert abs(_closed - REFERENCE_DETERMINANT_ENERGY_HA) < 1e-12

# Each energy is the lowest eigenvalue of H on its own determinants. The projection here applies the Problem's
# stored ladder strings to determinants by Jordan-Wigner signs, without the QSCI kernels. Both sides are
# eigensolves of 32 x 32 matrices whose entries carry rounding below 1e-12, within 1e-10. Rayleigh-Ritz puts
# each at or above the exact energy.
_table = problem.H.fermion_terms()
def _projected(labels):
    index = {label: row for row, label in enumerate(labels)}
    matrix = np.zeros((len(labels), len(labels)), dtype=complex)
    for k in range(len(_table)):
        lo, hi = _table.offsets[k], _table.offsets[k + 1]
        ops = list(zip(_table.modes[lo:hi].tolist(), _table.actions[lo:hi].tolist()))
        for column, state in enumerate(labels):
            sign = 1
            for mode, create in reversed(ops):
                bit = 1 << mode
                if bool(state & bit) == bool(create):
                    sign = 0
                    break
                if bin(state & (bit - 1)).count("1") & 1:
                    sign = -sign
                state ^= bit
            if sign and state in index:
                matrix[index[state], column] += sign * _table.coefficients[k]
    return np.linalg.eigvalsh(0.5 * (matrix + matrix.conj().T))[0]
for _selection in (measured, spin_strings, rehearsed, rehearsed_strings):
    assert _selection.dimension == 32
    assert abs(_selection.eigenvalue - _projected(list(_selection.determinants))) < 1e-10
    assert _selection.eigenvalue >= _exact - 1e-10
# The recorded counts give the energies that the original analysis of the ibm_boston run reported, from 3 x 2000
# returned shots, 4896 of them with two electrons of each spin, and neither reanalysis submitted a shot.
# The same eigensolves on another platform agree within 1e-10.
assert abs(measured.eigenvalue - -5.300313431619677) < 1e-10
assert abs(spin_strings.eigenvalue - -5.322749342515924) < 1e-10
assert device_shots == 6000 and recorded_inside == 4896 and new_shots == 0
assert [stratum.setting for stratum in counts.strata] == ["setting_0", "setting_1", "setting_2"]

# The Aer rehearsal: three completed jobs of 2000 shots, the same job IDs and counted work after reopening, a
# Result that reloads with the same energy, and a Run stopped after prepare that reopens with nothing sent.
assert same_jobs and same_work and len(first_jobs) == 3
assert first_exposure["completed"]["shots"] == 6000 and first_exposure["uncertain"]["jobs"] == 0
assert restored.eigenvalue == rehearsed.eigenvalue and restored.determinants == rehearsed.determinants
assert stopped_sent == 0
# The guards of the live cells, exercised on Aer folders: a saved Run is refused against another Plan before
# anything is sent, and a Result folder is accepted again only for the same Plan and Run.
with nwqlib.load_run(stopped_dir, progress=False) as _stopped:
    check_saved_plan(_stopped, selected)
    try:
        check_saved_plan(_stopped, my_plan)
    except ValueError:
        pass
    else:
        raise AssertionError("a saved Run was accepted for another Plan")
    assert len(_stopped.trace.submissions) == 0
assert save_result_once(rehearsed, result_dir).startswith("already in")
try:
    save_result_once(my_result, result_dir)
except FileExistsError:
    pass
else:
    raise AssertionError("a Result of another Plan and Run was accepted in place of the saved one")
# A reanalysis of the same Run with other inference settings has the same Plan and Run but is another Result,
# so it must not pass as the one already saved.
from nwqlib.evidence.binary import BinaryInferenceOptions as _Inference
_other = my_result.analyze(inference=_Inference(method="hoeffding", sampling_model="iid_bernoulli"))
assert (_other.plan.content_id, _other.data.trace.run_id) == (my_result.plan.content_id, my_result.data.trace.run_id)
assert _other.content_id != my_result.content_id
_folder = my_dir.parent / "my-result"
assert save_result_once(my_result, _folder).startswith("saved") and save_result_once(my_result, _folder).startswith("already")
try:
    save_result_once(_other, _folder)
except FileExistsError:
    pass
else:
    raise AssertionError("a reanalysis of the same Run was reported as the saved Result")

# Two-site energy. H built from Kronecker products of Pauli matrices in Qiskit order (left factor on q1, basis
# index 2 q1 + q0), independent of NWQLib's Pauli input. Its energy in the trial state equals the closed form
# -cos(2t)/2 - sin(2t), and the notebook's exact readout agrees, at 0, pi/6, the chosen angle and pi/2. The
# value at pi/6, -sqrt(3)/2 - 1/4, changes when the site order or a relative sign is wrong. Four-dimensional
# products and the exact readout carry rounding far below 1e-12.
_X, _Y, _Z, _I = np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1]), np.eye(2)
_dimer = (np.kron(_X, _X) + np.kron(_Y, _Y)) / 2 + (np.kron(_Z, _I) - np.kron(_I, _Z)) / 4
for _theta in (0.0, _pi / 6, dimer_theta, _pi / 2):
    _psi = np.array(dimer_state(_theta))
    _value = float(np.real(_psi @ _dimer @ _psi))
    assert abs(_value - (-0.5 * _cos(2 * _theta) - _sin(2 * _theta))) < 1e-12
    assert abs(exact_energy(_theta) - _value) < 1e-12
# The chosen angle is the minimum -sqrt(5)/2, the lowest eigenvalue of H, and the best grid angle lies within half
# a grid step of it. The hopping and on-site parts there are -sin(2t*) = -2/sqrt(5) and -cos(2t*)/2 = -1/(2 sqrt(5)).
assert abs(exact_energy(dimer_theta) + _sqrt(5) / 2) < 1e-12 and abs(np.linalg.eigvalsh(_dimer)[0] + _sqrt(5) / 2) < 1e-12
assert abs(grid[np.argmin(grid_energies)] - dimer_theta) <= (grid[1] - grid[0]) / 2
assert abs(hopping + 2 / _sqrt(5)) < 1e-12 and abs(onsite + 1 / (2 * _sqrt(5))) < 1e-12
# The paid Plan: one Estimator setting at precision 0.05, with no raw shots counted by NWQLib.
assert len(dimer_plan.experiments) == 1 and dimer_plan.method.estimate_precision == 0.05
assert amount(nwqlib.estimate(dimer_plan), "shots") == 0 and dimer_limits.max_total_circuits == 1

# Run All sends nothing to IBM: live mode is off, the IBM SDK was never imported, no Run folder was created,
# and the committed outputs hold no instance CRN.
assert LIVE is None and "qiskit_ibm_runtime" not in sys.modules and not RUN_DIR.exists()
_committed = _json.loads(Path("ibm_hardware_run.ipynb").read_text(encoding="utf-8"))
assert "crn:" not in _json.dumps([cell.get("outputs", []) for cell in _committed["cells"]])

# live_setup with fictitious values, which builds a connection without contacting IBM: the placeholders and an
# instance that is no CRN are refused, each choice returns its own Plan, circuit total and options (resilience
# level for the Estimator only), and the IBM SDK stays unimported.
_saved_values = (LIVE, DEVICE, INSTANCE, ACCOUNT_NAME)
LIVE = "sampler"
for _device, _instance in (("YOUR-IBM-DEVICE", "crn:v1:fictitious"), ("fictitious_device", "fictitious-name")):
    DEVICE, INSTANCE, ACCOUNT_NAME = _device, _instance, "fictitious-profile"
    try:
        live_setup()
    except ValueError:
        pass
    else:
        raise AssertionError("live_setup accepted a placeholder or an instance that is no CRN")
DEVICE, INSTANCE = "fictitious_device", "crn:v1:fictitious-instance"
for LIVE, _plan, _circuits, _estimator in (("sampler", selected, 3, False), ("estimator", dimer_plan, 1, True),
                                          ("my_plan", my_plan, None, False)):
    _connection, _live_plan, _live_limits, _live_circuits = live_setup()
    assert _live_plan is _plan and _live_circuits == _circuits and _connection.instance == INSTANCE
    assert ("resilience_level" in _json.loads(_connection.options_json)) == _estimator
LIVE, DEVICE, INSTANCE, ACCOUNT_NAME = _saved_values
assert "qiskit_ibm_runtime" not in sys.modules

# The recorded reading on ibm_fez keeps the angle its job used, arctan(2)/2, and the exact energy there, which the
# Kronecker matrix above gives independently. It differs from that energy by the amount the original analysis
# reported.
assert recorded_dimer["theta"] == _atan2(2, 1) / 2
_psi = np.array(dimer_state(recorded_dimer["theta"]))
assert abs(float(np.real(_psi @ _dimer @ _psi)) - recorded_dimer["exact"]) < 1e-12
assert abs(recorded_difference - 0.1580339887498949) < 1e-12
# A reader who sets dimer_theta = 0 and runs the recorded cell again gets the same recorded comparison, while the
# current exact energy, at the localized state, becomes -1/2.
_recorded_cell = next("".join(cell["source"]) for cell in _committed["cells"]
                      if cell["cell_type"] == "code" and "recorded_dimer = dict(" in "".join(cell["source"]))
_saved_theta, dimer_theta = dimer_theta, 0.0
exec(_recorded_cell)
assert abs(recorded_difference - 0.1580339887498949) < 1e-12 and abs(exact_energy(dimer_theta) + 0.5) < 1e-12
dimer_theta = _saved_theta
# run_status of a Run whose one attempt returned an Estimator value reports zero shots counted by NWQLib and one
# attempt whose sampling IBM chose.
_zero = dict(jobs=0, circuits=0, shots=0, provider_managed_sampling=0)
_estimator_run = _Stub(trace=_Stub(submissions=()), directory=Path("estimator-run"), result=None,
                       exposure=dict(completed=dict(_zero, jobs=1, circuits=1, provider_managed_sampling=1),
                                     reserved=_zero, uncertain=_zero))
with _redirect(_StringIO()) as _shown:
    run_status(_estimator_run, planned=1)
assert "Shots counted by NWQLib: completed 0" in _shown.getvalue()
assert "IBM chooses, as for the Estimator: completed 1" in _shown.getvalue()

# Template: <Z> from 4000 shots of a binary outcome, within five standard deviations sqrt((1 - m^2)/N) of the
# exact cos(2 theta).
assert abs(my_result.value - my_exact) < 5 * _sqrt((1 - my_exact**2) / my_shots)

# A reader who reuses this kernel, edits the angle of the Section 4 template, sets LIVE = "my_plan" and runs the
# notebook again from Section 4 on sends only the edited Plan. A second edit with the same RUN_DIR is refused
# before anything is sent, and that Run keeps its one submission. Local Aer stands in for the IBM connection.
import nwqlib.backends as _backends
from nwqlib.backends import AerBackend as _Aer
from tempfile import mkdtemp as _mkdtemp
_code = ["".join(cell["source"]) for cell in _committed["cells"] if cell["cell_type"] == "code"]
_first = next(k for k, source in enumerate(_code) if "recorded_dimer = dict(" in source) + 1
_last = next(k for k, source in enumerate(_code) if "live_run.wait(timeout=WAIT_SECONDS)" in source) + 1
_angle_line = "my_theta, my_shots = np.pi / 8, 4000"
assert sum(_angle_line in source for source in _code) == 1
def _run_from_section_4(theta, run_dir):
    for source in _code[_first:_last]:
        exec(source.replace(_angle_line, f"my_theta, my_shots = {theta!r}, 4000"), globals())
        if any(line.startswith("LIVE = None") for line in source.splitlines()):  # the reader's parameter cell
            globals().update(LIVE="my_plan", DEVICE="fictitious_device", INSTANCE="crn:v1:fictitious-instance",
                             ACCOUNT_NAME="fictitious-profile", RUN_DIR=run_dir)
_before = my_plan.content_id
_expected = {theta: nwqlib.plan(nwqlib.Expectation(state=[np.cos(theta), np.sin(theta)],
                                                   observable=[[1.0, 0.0], [0.0, -1.0]]),
                                method=ExpectationMethod(), shots=4000, seed=7).content_id
             for theta in (np.pi / 5, np.pi / 3)}
_edited_dir = Path(_mkdtemp(prefix="nwqlib-edited-plan-")) / "ibm-my_plan"
_ibm = _backends.IBMRuntimeBackend
_backends.IBMRuntimeBackend = lambda **options: _Aer()
try:
    _run_from_section_4(np.pi / 5, _edited_dir)
    with nwqlib.load_run(_edited_dir, backend=_Aer(), progress=False) as _sent:
        assert _sent.plan.content_id == my_plan.content_id == _expected[np.pi / 5] != _before
        assert len(_sent.trace.submissions) == 1 and _sent.result is not None
    try:
        _run_from_section_4(np.pi / 3, _edited_dir)
    except ValueError as _error:
        assert "holds a Run of another Plan" in str(_error)
    else:
        raise AssertionError("a Run of the earlier Plan was continued after the problem changed")
    with nwqlib.load_run(_edited_dir, backend=_Aer(), progress=False) as _kept:
        assert _kept.plan.content_id == _expected[np.pi / 5] and len(_kept.trace.submissions) == 1
finally:
    _backends.IBMRuntimeBackend = _ibm
assert "qiskit_ibm_runtime" not in sys.modules
""",
    "qsci_active_space_intro": """
# The orthogonal Hückel rotation leaves the sector spectrum unchanged. Both lowest eigenvalues come from
# eigensolves of 225 x 225 matrices with entries below 5 Ha, so 1e-10 covers their rounding. The reference
# diagonal entry sums a few hundred rounded terms of magnitude at most U = 4 Ha, within 1e-11 of its closed form.
assert abs(lowest(rotated_matrix) - E_exact) < 1e-10
assert abs(E_reference - closed_form) < 1e-11
# Each energy is the lowest eigenvalue of H on its own determinants, the projection that the notebook builds,
# and lies at or above the exact energy (Rayleigh-Ritz). Both sides are eigensolves of at most 64 x 64 matrices.
for selected in (measured, spin_strings):
    assert abs(selected.eigenvalue - projected_energy(selected)) < 1e-10
    assert selected.eigenvalue >= E_exact - 1e-10
# Both rules analyzed one sampled acquisition, and the second analysis submitted no shot. Each admitted fewer
# candidates than the sector holds, so the counts chose the basis. Exact.
assert recorded_shots(measured) == spin_strings.pools.returned_shots == 6 * SHOTS and recorded_shots(spin_strings) == 0
assert max(measured.pools.eligible, spin_strings.pools.eligible) < len(labels)
# Attribution against the raw counts, summed here over the settings. A determinant is labelled measured exactly
# when some shot returned it, its returned count is that sum, and a spin partner is the alpha-beta exchange of a
# returned determinant. Mode k is bit k, alpha in the low 6 bits. Exact integers.
counts = measured.acquisition
observed = {}
for index in range(len(counts.strata)):
    for word, count in zip(*counts.outcomes(index), strict=True):
        observed[int(word[0])] = observed.get(int(word[0]), 0) + int(count)
for selected in (measured, spin_strings):
    for label, code, returned in zip(selected.determinants, selected.membership, selected.returned_counts, strict=True):
        assert (label in observed) == (code == 0) and returned == observed.get(label, 0)
        if code == 1:
            assert (label >> SITES | (label & (1 << SITES) - 1) << SITES) in observed
# Saved counts reproduce the spin-string analysis exactly.
assert again.eigenvalue == spin_strings.eigenvalue
# In the half-filled two-site Hubbard model the even ground-state block has diagonals (U, 0)
# and coupling 2t. In the supplied site basis only one doubly occupied reference contributes
# to the corrected state, with coupling sqrt(2)*t to the symmetric split-site pair.
# For U=2, |t|=1 the two lower eigenvalues below follow to rounding on four determinants.
assert abs(guided.eigenvalue - (1 - np.sqrt(5))) < 1e-12
assert [row.shots for row in guided.settings] == [312, 313, 312, 313] * 320
assert recorded_shots(guided) == amount(preview_cost, "shots") == 400_000
assert [row.shots for row in custom.settings] == [256, 256]
for result in (custom, external):
    assert result.enrichment.measured_energy == 2 and result.enrichment.added == 2
    assert abs(result.eigenvalue - (1 - np.sqrt(3))) < 1e-12
assert external.pools.returned_shots == 100 and recorded_shots(external) == 0
for original, repeated in ((guided, guided_replay), (custom, saved_replay)):
    assert repeated.eigenvalue == original.eigenvalue and recorded_shots(repeated) == 0
# Recorded ibm_boston counts of Section 5. Both rules read the one acquisition that read_boston_counts returned and
# recorded no shot. Counted here from the raw outcomes (mode k is bit k, alpha in the low 8 bits): the shots with two
# electrons of each spin, the distinct measured determinants and their alpha-beta exchanges that no shot returned,
# and, for the default spin-string rule, every two-electron alpha or beta half of any outcome with the reference's
# halves. The measured rule's pool is the measured set, the exchanges and the reference. With spin partners realized,
# the spin-string rule closes its half sets under the exchange, A = B = A | B, and its pool is |A| |B|. A selected
# determinant is labelled measured exactly when some shot returned it. Exact integers.
assert device_measured.acquisition.reference == device_counts.reference == device_strings.acquisition.reference
assert recorded_shots(device_measured) == recorded_shots(device_strings) == 0
_low = (1 << device_sites) - 1
_reference = sum(1 << mode for mode in device_rule.reference)
_returned, _sector = 0, {}
_alphas, _betas = {_reference & _low}, {_reference >> device_sites}
for _index in range(len(device_counts.strata)):
    for _word, _count in zip(*device_counts.outcomes(_index), strict=True):
        _label, _returned = int(_word[0]), _returned + int(_count)
        _alpha, _beta = _label & _low, _label >> device_sites
        _alphas |= {_alpha} if bin(_alpha).count("1") == 2 else set()
        _betas |= {_beta} if bin(_beta).count("1") == 2 else set()
        if bin(_alpha).count("1") == bin(_beta).count("1") == 2:
            _sector[_label] = _sector.get(_label, 0) + int(_count)
_partners = {_label >> device_sites | (_label & _low) << device_sites for _label in _sector} - set(_sector)
assert (_returned, sum(_sector.values()), len(_sector), len(_partners)) == (6000, 4896, 113, 28)
for _selected in (device_measured, device_strings):
    assert (_selected.pools.returned_shots, _selected.pools.sector_shots) == (6000, 4896)
    for _label, _code, _count in zip(_selected.determinants, _selected.membership, _selected.returned_counts,
                                     strict=True):
        assert (_label in _sector) == (_code == 0) and _count == _sector.get(_label, 0)
assert (device_measured.pools.measured_distinct, device_measured.pools.spin_partners) == (113, 28)
assert device_measured.pools.eligible == len(set(_sector) | _partners | {_reference}) == 141
assert device_strings.spin_partners.realized == "on"
assert device_strings.pools.alpha_strings == device_strings.pools.beta_strings == len(_alphas | _betas) == 19
assert device_strings.pools.eligible == len(_alphas | _betas) ** 2 == 361
# Both energies equal those of the same analyses in the IBM hardware notebook, whose check confirms them against its
# own projection of H onto each basis, within that check's 1e-10. Each lies above the exact sector energy.
assert device_measured.dimension == device_strings.dimension == 32
assert abs(device_measured.eigenvalue - -5.300313431619677) < 1e-10
assert abs(device_strings.eigenvalue - -5.322749342515924) < 1e-10
assert min(device_measured.eigenvalue, device_strings.eigenvalue) > SECTOR_GROUND_ENERGY_HA
# The six-site names that the later sections read still hold the six-site run.
assert len(problem.alpha_modes) == SITES == 6 and problem.orbital_basis != device_problem.orbital_basis
""",
    "qls_linear_system_intro": """
assert np.linalg.norm(x - reference) / np.linalg.norm(reference) < 2 * EPSILON
assert 0 < result.algorithm_success_mass <= 1
""",
    "lchs_linear_dynamics_intro": """
assert relative_error < 0.05
assert abs(h * u.sum() - h * reference.sum()) < 0.05 * h * reference.sum()
# The constant-source branch against the Duhamel formula evaluated with expm.
assert np.linalg.norm(my_u - my_reference) < 0.05 * np.linalg.norm(my_reference)
# Go deeper E against expm. The comparison allows the physical covering radius, which already includes model bias,
# plus the conservative allowance delta (2 ||u(T)|| + delta) from the kernel and quadrature vector bound delta.
# The latter relation uses this unit input without a PSD shift or a scalar decay.
atom_rec = atom_plan.reconstruction
assert atom_rec.psd_shift == 0 and atom_rec.scalar_decay == 0
delta = atom_rec.kernel_approximation_bound + atom_rec.quadrature_bound
assert abs(atom_estimate.norm_squared - atom_exact) <= atom_estimate.radius_n + delta * (2 * atom_exact**0.5 + delta)
""",
    "qhd_optimization_intro": """
assert probability[best] > 0.5
assert np.allclose(probability.sum(axis=1), result.marginals.array[0], atol=1e-12, rtol=0)
# The constrained run against an enumeration of its grid x_i = lower + (i + 1) h, h = (upper - lower)/(K + 1),
# written with the operations of grid.OneHotGrid.grid_value and the objective, so the values agree bitwise.
disk_axes = [[lo + (i + 1) * ((hi - lo) / (DISK_POINTS + 1)) for i in range(DISK_POINTS)] for lo, hi in DISK_BOUNDS]
disk_feasible = [(a - 1) ** 2 + (b - 1) ** 2 for a in disk_axes[0] for b in disk_axes[1]
                 if a**2 + b**2 - 1 <= disk.record.feasibility_tolerance]
assert disk_reference.objective == min(disk_feasible)
assert disk.objective == disk_reference.objective
assert disk.best.evaluation.infeasibility <= disk.record.feasibility_tolerance
""",
    "lchs_scientific": """
assert np.isclose(fact_value(verification_facts[0].fact), algorithm_error, rtol=1e-6, atol=0)
""",
    "qls_scientific": """
assert direction_error < no_evolution_error
assert fidelity > 0.99
""",
    # The QHD scientific notebook against its targets, the statements of its text, and two independent computations.
    "qhd_scientific": """
# The settings table of Section 11 tells the reader that the Ackley run uses 10 levels.
assert len(ackley.levels) == 10 and ackley.termination == "level_limit"
assert ackley.objective <= ACKLEY_TARGETS["objective"] and distance(ackley.candidate, SHIFT) <= ACKLEY_TARGETS["distance"]
assert constraint_values(summaries[4]["point"]).max() <= al_options.feasibility_tolerance
# The Z = 4 run, whose selected state Section 3 samples, meets both Rastrigin targets and stops feasible and
# complementary.
assert summaries[4]["gap"] <= RASTRIGIN_TARGETS["gap"] and summaries[4]["distance"] <= RASTRIGIN_TARGETS["distance"]
assert summaries[4]["stop"] == "feasible_complementary"
# The CX law of the 4-qubit binary circuit against its Qiskit compilation at optimization level 0.
assert predicted.quantity("cx").fact.value.numerator == compiled["operations"]["cx"]
# Section 3 samples the kept state of each selected level. Its most probable grid point and that point's
# probability must be the level record's point and point_probability. Owners: refinement.refine_box and
# _outer.grid_point, which read Result.most_probable_indices and most_probable_probability. The index is the
# lexicographically smallest point whose computed probability q = np.abs(z)**2 lies within the Result's tie window
# of the computed maximum (qhd.method._summarize). method._execute_theory reads q before one scalar phase, so the
# kept state gives raw = np.abs(fl(z exp(i phi)))**2 instead. In binary64, u = 2**-53 and
# gamma_n = n u/(1 - n u). With one-ulp phase entries and normal-range arithmetic, the elementwise phase error is
# <= [2u + sqrt(2) gamma_2 (1 + 2u)] |z| < 5u |z|. If complex abs has relative error <= 2u, each abs(z)**2 errs by
# at most gamma_5. Hence |raw - q|/q <= (20u + 25u**2)/(1 - 10u) < 21u, and rtol = 32u leaves room for the
# comparison, whose subtraction is exact for these normal peaks.
# Each raw probability differs from q by <= w q, w = 32u, so the top-two gap changes by <= 2 w max(raw)/(1 - w)
# < 65u max(raw). 128u max(raw) also covers the subtractions and the threshold addition. Above that guard the tie
# set holds only the maximum, and np.argmax of the normalized state finds it.
# A point is reported as x = a + (b - a) i / K rounded once from the exact value, which level_distribution
# reproduces, so the index and coordinate comparisons are exact. The normalization repeats level_distribution's
# operations on the same array, so it is exact as well.
u = 2.0**-53
for level, result, k, p, points in (
        (ackley_level, ackley.results[ackley.best_level - 1], qhd.num_grid_points, p_ackley, points_ackley),
        (rastrigin_level, rastrigin_result, rastrigin_qhd.num_grid_points, p_rastrigin, points_rastrigin)):
    raw = np.abs(np.asarray(result.data.artifact(result.artifact).array)) ** 2
    ordered = np.sort(raw)
    assert ordered[-1] - ordered[-2] > result.most_probable_tie_window + 128 * u * ordered[-1]
    peak = int(np.argmax(p))
    assert divmod(peak, k) == level.point_indices and tuple(points[peak]) == level.point
    assert np.isclose(raw[peak], level.point_probability, rtol=32 * u, atol=0)
    assert p[peak] == raw[peak] / raw.sum()
# No point of the selected Rastrigin grid meets the gap 0.01, so its probability is an empty sum and no shot
# of any draw lands in it.
assert shot_rows[2][2] == 0.0 and shot_rows[2][6] == 0

# Appendix D: the Aer state of the 4-qubit circuit against the dense reference of the notebook, fixed K = 4,
# 8-step physical Ackley product, T = 0.5, gamma = 0.3, binary64, u = 2**-53. The native and readout terms use
# NWQLib's qualified first-order model.
# Owners: _validation.native_state_error, qhd.circuit_errors, and the dense diagonal lowering in
# subroutines._multiplexors. Aer's 613-instruction state budget (G*c/2 + 5)u is 2.3674078121e-10. Angle formation
# adds 8.18e-15, the identity phase 3.83e-14, and the dense lowering and global phase 7.46e-15 + 2.15e-15, from
# exact signed RZ phase sums on all basis addresses and the native phases of this circuit.
# The reference's eight generators X have ||X||_inf < 0.1. A degree-12 Taylor recurrence T_j = T_(j-1) X/j has
# roundoff < 800u and tail < e**0.1 * 0.1**13/13! < 2e-23, each computed expm(X) lies within 1e-13 of it in the
# infinity norm (1.3e-16 observed), and ||M||_2 <= 4||M||_inf for 16-by-16 M, so ||expm(X) - exp(X)||_2 < 1e-12.
# The eight calls with their matrix-vector products and phase and angle formation cost < 1e-11. The different
# formation of the potential (< 3.553e-15) and kinetic matrix (< 5.235e-16) changes the exact product by
# < 2.08e-15, by telescoping and ||exp(-itA) - exp(-itB)|| <= |t| ||A - B|| for Hermitian A, B.
# With 32u for the comparison the total is < 2.5e-10, and the window 1e-9 holds under these premises. The
# physical-phase norm also checks the restored global phase. The circuit without the register transpose gives 0.619.
assert np.linalg.norm(circuit_state - reference_state) <= 1e-9

# The first Ackley level against an independent NumPy split-step loop that reads no NWQLib state: K = 16,
# 2048 midpoint steps, T = 10, gain 8, gamma = 0.3, the uniform start, V = 8 (F - min F)/(max F - min F) of the
# notebook's NumPy Ackley values on the level grid and the spectral eigenvalues 2 pi**2 (q1**2 + q2**2) on the
# unit square, lexicographic order with variable 0 first. The observed-host and readout terms use NWQLib's
# qualified first-order model.
k1, steps1, dt1 = 16, 2048, 10.0 / 2048
axis1 = -5 + 10 * np.arange(k1) / k1
values1 = ackley_value(np.array(list(product(axis1, axis1)))).reshape(k1, k1)
v1 = 8 * (values1 - values1.min()) / (values1.max() - values1.min())
q1 = np.fft.fftfreq(k1, d=1 / k1)
energy1 = 2 * np.pi**2 * (q1[:, None] ** 2 + q1[None, :] ** 2)
psi1 = np.full((k1, k1), 1 / k1, dtype=complex)
for step in range(steps1):
    t = (step + 0.5) * dt1
    a, b = 1 / (1 + 0.3 * t * t), 1 + 0.3 * t * t
    half = np.exp(-0.5j * dt1 * b * v1)
    psi1 = half * np.fft.ifft2(np.exp(-1j * dt1 * a * energy1) * np.fft.fft2(half * psi1))
p_numpy_level1 = (np.abs(psi1) ** 2).ravel()
# Owner of the NWQLib window: qhd.split_step.evolve through method._host_window, 4.59460787775e-11 here. The NumPy
# loop has its own qualification. Each normalized 2-D FFT or inverse FFT costs <= 512u: a 16-point DFT built
# from radicals has matrix error <= 32u, a dense application costs < 216u including the sqrt(2)*gamma_32*4
# inner-product error, two axes cost < 433u, and every transform of this trajectory has residual < 16u against
# that dense calculation (3.7u observed), which covers its 4096 calls. Per step there are two transforms and
# three phase applications of 5u each, and two angle roundings add 2u (sum(dt a) Emax + sum(dt b) 8), with
# sum(dt a) = 2.53816662643, sum(dt b) = 109.999994040 and Emax = 2526.61872668, so delta_B < 2.38e-10.
# The stored step weights agree, and the inputs differ by max|Delta V| < 8.771e-15 and max|Delta E| < 1.881e-13,
# so the two exact products differ by delta_input <= sum(dt a) max|Delta E| + sum(dt b) max|Delta V| < 1.45e-12.
# A probability moves by at most 2 delta + delta**2 for a state at distance delta, so
# |p_A - p_B| <= 4.59e-11 + 2 delta_B + delta_B**2 + 2 delta_input + 32u < 5.3e-10, where 32u covers the
# readout, the kept-state phase multiplication and the comparison. The window 1e-9 holds under these premises
# on raw probabilities. A finite-difference kinetic kernel changes a probability by 0.145.
first = ackley.results[0]
p_level1 = np.abs(np.asarray(first.data.artifact(first.artifact).array)) ** 2
assert np.max(np.abs(p_level1 - p_numpy_level1)) <= 1e-9
# If the NumPy top-two gap exceeds twice that window plus NWQLib's tie window, NWQLib's tie set holds only the
# NumPy maximum. Here the gap is 0.193.
ordered1 = np.sort(p_numpy_level1)
assert ordered1[-1] - ordered1[-2] > 2e-9 + first.most_probable_tie_window
index1 = int(np.argmax(p_numpy_level1))
assert first.most_probable_indices == (index1 // k1, index1 % k1)
""",
    # The resource notebook's references: the analytic Fourier endpoints, elementary operation and CX counts,
    # independent LCHS bounds, exact QLS residuals, an exact-rational commutator census with a commuting
    # counterexample, and the CX counts of the same constructions compiled at 4 to 8 system qubits (basis cx and u,
    # optimization level 0), including every prepared circuit of the two 4-spin QPE plans.
    # The comparison windows use binary64 unit roundoff u = 2**-53. They assume round-to-nearest, ties-to-even basic
    # arithmetic and Fraction-to-float conversion, normal nonzero intermediate values, relative error <= 2u for pow,
    # exp, log, expm1 and complex abs through the platform hypot, and <= 3u for math.fsum of positive terms. The
    # periodic Strang magnitude enclosure also assumes correctly rounded binary64 sqrt and nextafter returning the
    # adjacent representable value. The Strang bound is evaluated exactly after enclosing the stored
    # coefficient magnitudes. QPE uses a scaled outward coefficient checked against an independent exact
    # census within the derived window, then one common step whose exact prefix subtotals are published upward.
    # These windows compare the specified bound evaluations. They do not enclose rounding of the other
    # bound components, coefficient construction or circuit implementation.
    "resource_estimation_at_scale": """
from math import asinh, ceil, isfinite, isqrt, lgamma
from pytest import approx
U = 2.0**-53
assert all((qls[q].reconstruction.sigma_min, qls[q].reconstruction.sigma_max, qls[q].reconstruction.alpha,
            qls[q].reconstruction.kappa_be) == (1.0, 2.0, 2.0, 2.0) for q in SIZES)
# Elementary counts against the folds. Owners: backends/resources.py and algorithms/qls/quantum.py (QLS),
# algorithms/lchs/periodic.py::_construction_law (LCHS) and algorithms/qpe/powers.py::suzuki_step_cx and _make
# (QPE operation and CX laws).
for name, formula, library in qls_cx_checks + lchs_cx_checks + qpe_count_checks:
    assert formula == library, (name, formula, library)
assert len(qpe_count_checks) == 2 * len(qpe)

# The windows below are derived for these LCHS inputs only.
assert (T, L_norm, beta, rule.node_count, rule.interval_count_each_side) == (1.0, 1.0, 0.75, 15, 9)
assert 32 <= K <= 33 and 0.48 < asinh(1.8 / (K / 9)) < 0.49
(_, B_ind, B_lib, _), (_, D_ind, D_lib, _), (_, tail_ind, tail_lib, _), (_, gauss_ind, gauss_lib, _) = lchs_bound_checks
assert all(isfinite(value) and value > 0 for value in (B_ind, B_lib, D_ind, D_lib, tail_ind, tail_lib, gauss_ind, gauss_lib))
# Strang coefficient, recorded by a one-step plan. Owner: algorithms/lchs/periodic.py::select_periodic_parameters,
# which forms B_up = T**3/2 * sum_j M_j (|k_j|/4)**3 exactly with M_j = _numerics.complex_magnitude_upper(c_j) and records
# B_lib = error_budget._upward_float(B_up), the least binary64 number >= B_up. T = 1, diffusion 1/4 and potential 0
# here at q >= 3, and scaling a node by 1/4 and dividing by 2 is exact.
# Magnitude allowance for _numerics.complex_magnitude_upper under the premises above.
# Write |c| = s*sqrt(1+t**2), t = min(|Re c|,|Im c|)/s, and M = s*R.
# Set A=(1+u)(1+2u), the upper factor for a normal RN-plus-nextafter step.
# The final s*R is rational. For t<1 and RN(1+square)<2, sum and root
# errors are <=3u absolute. For t<=1/2, square<=A**3*t**2 gives relative
# excess/u <= (d+12)/10+30/11 < 5, d=(A**3-1)/u, using
# sqrt(1+z)>=1+2*z/5 for z=t**2. For t>1/2, ratio-t<=3u/2 gives
# excess/u <= 9/4+30/11+7u < 5. At RN(1+square)=2, t>=1-5u/2
# and the argument is 2+4u, giving excess/u <= (123/28)/(1-5u/4) < 5.
# Unequal binary64 parts have t<=1-u. At t=1 the argument is 2+12u,
# R=0x1.6a09e667f3bd0p+0, and exact squares give R**2<2*(1+5u)**2.
# At t=0, R=1+2u. Outward monotonicity supplies the lower bound.
# Thus |c| <= M < (1+5u)|c| for each nonzero coefficient here.
# The independent sum has factors (1 +/- 2u)^2 (1 +/- u)^2 (1 +/- 3u), from complex abs,
# pow, multiplication, division and positive fsum. The owner forms the
# rational B_up exactly and rounds upward with relative error < 2u.
# With L = (1-2u)^2(1-u)^2(1-3u) and H = (1+2u)^2(1+u)^2(1+3u) the lower/upper products and
# C = (1 + 5u)(1 + 2u), max(H - 1, 1 - L/C) < 16u(1 - u), so rel=16u covers this comparison,
# including the rounding of approx's own tolerance. The two floats are within a factor of two, so their
# subtraction is exact. No factor grows with the 270 positive summands.
assert one_step.reconstruction.step_counts[0] == 1
assert B_ind == approx(B_lib, rel=16 * U, abs=0.0)
# Selected step count. Owners: select_periodic_parameters and error_budget._smallest_step_count.
# Selection inverts the exact B_up, before its upward display conversion.
# With L and H as above, 1/H <= B_up/B_ind <= (1+5u)/L lies inside 1 +/- 15u.
# Both exact endpoints must select r: upper <= e*r**2 and, for r > 1,
# lower > e*(r-1)**2. This makes the comparison of integer counts valid.
B_exact, e, eta = Fraction(B_ind), Fraction(STRANG_ALLOWANCE), Fraction(15, 2**53)
r = 1 + isqrt(max(0, ceil(B_exact / e) - 1))
assert B_exact * (1 + eta) <= e * r**2
if r > 1:
    assert B_exact * (1 - eta) > e * (r - 1) ** 2
assert r == lchs_steps_independent and lchs[100].reconstruction.step_counts
assert all(step == r for step in lchs[100].reconstruction.step_counts)
# Selected bound B/r**2. Owner: select_periodic_parameters. The independent B_ind/r**2 adds
# one rounding factor, since this integer square is exactly representable.
# The owner divides B_up exactly and rounds that result upward (< 2u).
# With the coefficient factors L, H and C above, the relative difference
# is <= max(H*(1+u)-1, 1-L*(1-u)/C) < 17u(1-u), giving rel=17u.
assert 0.0 < D_lib <= STRANG_ALLOWANCE and r**2 <= 2**53
assert D_ind == approx(D_lib, rel=17 * U, abs=0.0)
# Kernel tail, owner algorithms/lchs/providers.py::eq7_tail_bound. beta = 3/4 and 32 <= K <= 33 give x < 5.3.
# With shared rounded C_beta and cosine, the direct and log-domain evaluations have log-error budgets 32u and
# 128u, so their relative difference is <= exp(160u) - 1 < 256u. Qualifying the owner's fixed lgamma call by
# (0, 1) leaves its alternative ACL Lemma 10 bound larger by a factor > 29, so the direct tail is selected.
assert 0.0 < lgamma(3.0) < 1.0
assert tail_ind == approx(tail_lib, rel=256 * U, abs=0.0)
# Gauss quadrature, owner algorithms/lchs/providers.py::_ellipse_rule. Q = 15, 9 panels per half-axis and
# T*||L|| = 1 share rounded C_beta and s = asinh(1.8/h). For 0.48 < s < 0.49, exp(2s)/(exp(2s) - 1) < 1.65.
# Propagating the <= 2u elementary-function errors, including rho**28, gives log-error budgets 96u for the
# direct formula and 80u for the owner, so their relative difference is <= exp(176u) - 1 < 256u.
assert gauss_ind == approx(gauss_lib, rel=256 * U, abs=0.0)

# QLS residual, bound owner subroutines/qsp/inverse.py::_inverse_chebyshev. Fraction(float)
# represents each stored coefficient and candidate x exactly, and the rational Clenshaw recurrence evaluates
# kappa*x*P(x) - 1 without cancellation roundoff, so the comparison with Fraction(bound) needs zero slack.
# NumPy's roots only choose the candidates. This checks their residuals, not completeness of the extrema or a
# rounding-enclosed supremum.
assert len(residual_checks) == 4
assert all(candidate <= bound <= Fraction(tolerance) for tolerance, candidate, bound in residual_checks)

# Sampled QCELS selects each power independently. Owner: algorithms/qpe/powers.py::_independent_powers, whose
# docstring states the law r_p = max(1, ceil(sqrt(W_up*|t_p|**3/(epsilon_p - |t_p|*d_up)))) and the complete
# bound B_p (docs/algorithms/qpe.md states the per-power selection). The notebook's check_power raised on any
# mismatch of r_p or B_p, so these assertions check only its zero pruning (d_up = 0) and the rows it covered.
assert all(power.pruning_error == 0
           for selected in qpe.values() for power in selected.reconstruction.powers[1:])
assert len(qpe_power_checks) == len(qpe) + 1
assert all(len(rows) == len(qpe[key].reconstruction.powers) - 1 if key in qpe else len(rows) == 32
           for key, rows in qpe_power_checks)

# Quantities that the notebook displays as unavailable stay unavailable.
assert all(number(folded.quantity(metric)) is None for folded in (qls_cx[100], lchs_cx[100])
           for metric in ("logical_depth", "t"))
# Ten periodic constructions (QLS and LCHS at five sizes) and four QPE plans (two chains on 4 and 8 spins).
# prepare(plan, settings="all") builds all 66 circuits of each QPE plan without submission, and their compiled count
# weights each circuit by the shots of its setting. The CX laws are exact integers, compared exactly.
assert [row["settings"] for row in compiled_checks if "settings" in row] == [66] * 4
assert [row["q"] for row in compiled_checks] == [*SMALL_SIZES, *SMALL_SIZES, *SMALL_SPINS, *SMALL_SPINS]
assert len(compiled_checks) == 14 and all(row["law"] == row["compiled"] for row in compiled_checks)

# QHD, Section 4. Widths, CX and rotation laws against the construction counts of Appendix A, as exact integers.
# Owners: the compact program's resource laws in algorithms/qhd/method.py, algorithms/qhd/resources.py::rotation_population
# and the binary synthesis selection in algorithms/qhd/binary.py.
assert set(qhd_plans) == {(k, encoding) for k in (8, 16, 32) for encoding in ("one_hot", "binary")}
for (k, encoding), qhd_p in qhd_plans.items():
    m = k.bit_length() - 1
    cx = qhd_cx[k, encoding].quantity("cx")
    rotations = qhd_logical[k, encoding].quantity("arbitrary_rotations")
    width = qhd_logical[k, encoding].quantity("logical_width", location="logical_device")
    assert rotations.fact.value is not None
    assert cx.interpretation == "upper_bound"
    assert width.interpretation == "exact"
    if encoding == "one_hot":
        assert number(width) == 3 * k
        assert number(cx) == 9 * (k - 1) + 6 * k + 4 * (k - 1)**2
        # The bound also counts the two exact-T rotations of each register's last chain link.
        assert rotations.interpretation == "upper_bound"
        assert number(rotations) == 6 * (k - 1) + 6 * k + 3 * (k - 1) + 6 * (k - 1)**2
    else:
        assert number(width) == 3 * m
        assert number(cx) == 6 * m * (m - 1) + 3 * (k - 2) + 3 * m * (m - 1) + 4 * m*m
        assert rotations.interpretation == "upper_bound"
        assert number(rotations) == 9 * m * (m - 1) + 3 * (k - 1) + 3 * m * (m + 1) // 2 + 2 * (m*m + 2*m)
    # Ledger scope, owner algorithms/qhd/resources.py::circuit_resources. Unavailable sources stay None, distinct
    # from zero and from not_applicable.
    sources = {s.name: s for s in qhd_ledgers[k, encoding].error_sources}
    # kinetic_model compares a spectral kinetic operator with the finite-difference stencil, which both encodings
    # apply here.
    assert sources["kinetic_model"].status == "not_applicable" and sources["kinetic_model"].value is None
    assert sources["rotation_pruning"].value == 0
    assert sources["coefficient_rounding"].status == "bound"
    assert sources["aqft"].status == "not_applicable"
    assert sources["compiler"].status == sources["synthesis"].status == "unavailable"
    assert sources["compiler"].value is sources["synthesis"].value is None
    if encoding == "binary":
        assert sources["diagonal_wrap"].status == "unavailable"
        assert sources["diagonal_wrap"].value is None
        assert sources["state_preparation"].status == "bound"
        assert sources["state_preparation"].value == 0
    else:
        assert sources["diagonal_wrap"].status == "not_applicable"
        assert sources["state_preparation"].status == "estimate"

# QHD small circuits of Appendix E, compiled at optimization level 0, owners algorithms/qhd/native.py (emitter) and
# algorithms/qhd/resources.py::circuit_resources. The CX law equals the compiled count, the census of the emitted
# gate definitions agrees with circuit_resources given a synthesis budget, and the rotation law is an upper bound
# for both encodings. For this one-hot circuit, which has no Clifford angle, it equals the classified arbitrary
# rotations plus the exact T gates.
assert set(qhd_compiled) == {(4, "one_hot"), (4, "binary"), (8, "binary")}
for (k, encoding), row in qhd_compiled.items():
    assert row["width"] == (3*k if encoding == "one_hot" else 3*(k.bit_length() - 1))
    assert row["cx"] == row["cx_law"]
    assert (row["emitted_arbitrary"], row["emitted_exact_t"]) == (row["ledger_arbitrary"], row["ledger_exact_t"])
    assert row["emitted_arbitrary"] <= row["rotation_law"]
    assert row["rotation_interpretation"] == "upper_bound"
    if encoding == "one_hot":
        assert row["emitted_arbitrary"] + row["emitted_exact_t"] == row["rotation_law"]
assert qhd_compiled[4, "binary"]["diagonal_wrap"] == "not_applicable"
assert qhd_compiled[8, "binary"]["diagonal_wrap"] == "unavailable"
# The stored support tables and constant (formed in algorithms/qhd/method.py) equal the quadratic at every grid tuple
# of the three small plans, in exact rational arithmetic.
assert qhd_objective_matches
# Ideal-evolution bound, owner algorithms/qhd/evolution_bounds.py::evolution_bound. The dyadic tables and their
# differences are exact, each nextafter allowance contributes at most 2u, and at most six later upward conversions of
# positive rational expressions are covered by (1 + 2u)**7 - 1 < 32u, so the outward library value lies in
# [B_ref, B_ref(1 + 32u)]. This checks the evaluation of the formulas, not the elementary-function premises.
u_qhd = Fraction(1, 2**53)
assert len(qhd_bound_checks) == 6
assert all(ref <= Fraction(value) <= ref * (1 + 32*u_qhd) for ref, value in qhd_bound_checks)
# At K = 32 the one-hot splitting term exceeds the cap, so the recorded bound is exactly 2.
assert qhd_ledgers[32, "one_hot"].evolution.evolution == 2

# GCiM, Section 5, owner algorithms/gcim/fixed_basis.py. For m = 2 normalized trial states and G = 2
# qubit-wise-commuting groups (Z...Z and X...X) the real Hamiltonian -Z^q - 0.7 X^q and the real product states
# resolve real parts only, so the grouped plan has (M - D)max(1, G) + DG = m(m+1)G/2 = 6 settings
# (fixed_basis.sampled_settings) and 1024 shots each (Appendix A). The preparation laws give 8q CX per
# off-diagonal setting and zero per diagonal setting, hence 16q*1024 for the two off-diagonal settings. Exact
# integers.
from nwqlib.algorithms.gcim.fixed_basis import pencil_pairs, sampled_settings
assert set(gcim) == set(SIZES)
for q, folded in gcim_cx.items():
    rec = gcim[q].reconstruction
    assert (rec.acquisition.quadratures, rec.acquisition.real_proof) == ("real", "proved")
    settings = [s[0] for s in sampled_settings(pencil_pairs(2), len(rec.groups), rec.acquisition.quadratures)]
    assert [g.basis for g in rec.groups] == ["X" * q, "Z" * q]
    assert number(folded.quantity("settings")) == len(gcim[q].experiments) == len(settings) == 2 * 3 // 2 * 2
    assert [e.name for e in gcim[q].experiments] == settings
    assert number(folded.quantity("shots")) == 1024 * len(settings)
    assert number(folded.quantity("logical_width", location="logical_device")) == q + 1
    assert folded.quantity("cx").interpretation == "upper_bound"
    assert number(folded.quantity("cx")) == 16 * q * 1024
# The three-qubit plan's six prepared circuits, compiled at optimization level 0 and weighted by their shots, stay
# within the bound that estimate reports. Only the two off-diagonal settings compile to CX gates. The text states
# the ratio R = 2 of the bound to this compiled count.
assert gcim_compiled["circuits"] == 6 and sum(cx > 0 for cx in gcim_small_cx) == 2
assert gcim_small_cx == [0, 0, 12, 12, 0, 0]
assert sum(gcim_small_cx) == 8 * 3 == 24
assert gcim_compiled["law"] == 16 * 3 * 1024 == 49152
assert gcim_compiled["compiled"] == 1024 * sum(gcim_small_cx) == 24576
assert gcim_compiled["interpretation"] == "upper_bound" and gcim_compiled["law"] == 2 * gcim_compiled["compiled"]
""",
}


def test_guided_ground_state_script_measures_and_lowers_the_reference_energy():
    result = run_path(str(EXAMPLES_DIR / "qsci_ground_state.py"), run_name="__main__")["result"]
    assert result.pools.sector_shots == result.pools.returned_shots == 64
    # The unperturbed minimum is the reference energy 2*(-1 - 0.6) Ha.
    # Each hopping and its adjoint have norm at most their coupling, so
    # the pair hop and four conditional hops lower it by at most 1.36 Ha.
    reference = 2 * (-1.0 - 0.6)
    assert reference - 0.4 - 2 * (0.30 + 0.18) <= result.eigenvalue < reference


def test_notebooks_match_their_sources():
    completed = subprocess.run([sys.executable, str(BUILDER), "--check"], cwd=REPO_ROOT,
                               capture_output=True, text=True, timeout=120)
    assert completed.returncode == 0, completed.stdout + completed.stderr


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_notebook_runs_and_matches_its_references(name):
    nbformat = pytest.importorskip("nbformat")
    nbclient = pytest.importorskip("nbclient")
    pytest.importorskip("matplotlib")
    if name.startswith("gcim"):
        pytest.importorskip("pyscf", reason="the molecular Hamiltonian requires the chemistry extra")
        pytest.importorskip("openfermion", reason="the molecular Hamiltonian requires the chemistry extra")

    document = nbformat.read(EXAMPLES_DIR / f"{name}.ipynb", as_version=4)
    document.cells.append(nbformat.v4.new_code_cell(CHECKS[name]))
    execute_in_fresh_kernel(document, nbformat, nbclient)


def test_ionq_notebook_key_run_reopen_and_device_choices(tmp_path, monkeypatch):
    """Exercise the reader's key sources, first submission, rerun, offline reopen and QPU refusal, with Aer for IonQ."""
    import getpass
    from unittest.mock import Mock
    from nwqlib.backends import AerBackend
    from nwqlib.backends import ionq

    nbformat = pytest.importorskip("nbformat")
    cells = [cell.source for cell in nbformat.read(EXAMPLES_DIR / "ionq_emulator_run.ipynb", as_version=4).cells
             if cell.cell_type == "code"]
    setup = next(cell for cell in cells if "ACTION = None" in cell)
    action = next(cell for cell in cells if "nwqlib.submit(" in cell)
    local_backend = Mock(side_effect=lambda **options: AerBackend())
    monkeypatch.setattr(ionq, "IonQBackend", local_backend)
    monkeypatch.delenv("NWQLIB_IONQ_API_KEY", raising=False)
    namespace = {}
    exec(cells[0], namespace)

    def choose(act, source="environment", device="simulator", state=None):
        exec(setup.replace("ACTION = None", f"ACTION = {act!r}")
             .replace("my_state = [0.0, 1.0, 0.0, 0.0]", f"my_state = {state or [0.0, 1.0, 0.0, 0.0]!r}")
             .replace('KEY_SOURCE = "environment"', f"KEY_SOURCE = {source!r}")
             .replace('DEVICE, NOISE_MODEL = "simulator"', f"DEVICE, NOISE_MODEL = {device!r}")
             .replace('Path.home() / "nwqlib-runs" / "ionq-forte-1-energy"', f"Path({str(tmp_path / 'run')!r})"),
             namespace)

    # Without a key the cell stops before building a connection, and reopening needs a saved Result.
    choose("run")
    with pytest.raises(ValueError, match="No IonQ API key found"):
        exec(action, namespace)
    choose("reopen")
    with pytest.raises(FileNotFoundError, match="No saved Result"):
        exec(action, namespace)
    assert local_backend.call_count == 0

    # With a key typed at the prompt, a QPU device is refused before any connection is built.
    monkeypatch.setattr(getpass, "getpass", lambda prompt: "typed-placeholder")
    choose("run", source="prompt", device="qpu.forte-1")
    with pytest.raises(ValueError, match="only to IonQ's cloud simulator"):
        exec(action, namespace)
    assert local_backend.call_count == 0

    # The first run submits the Plan to the named noise model, and a second run reopens it without submitting.
    choose("run", source="prompt")
    exec(action, namespace)
    assert local_backend.call_args.kwargs["device"] == "simulator"
    assert local_backend.call_args.kwargs["noise_model"] == "forte-1"
    first_id = namespace["restored"].content_id
    with monkeypatch.context() as repeat:
        repeat.setattr(namespace["nwqlib"], "submit", Mock(side_effect=AssertionError("duplicate submission")))
        exec(action, namespace)
    assert namespace["restored"].content_id == first_id

    # Waiting on the current Run timed out while a previous Result directory exists.
    from nwqlib.execution import Run
    with monkeypatch.context() as pending:
        pending.setattr(Run, "wait", Mock(side_effect=TimeoutError))
        pending.setattr(namespace["nwqlib"], "load_result", Mock(side_effect=AssertionError("read stale result")))
        exec(action, namespace)
    assert namespace["restored"] is None

    # Reopening reads the saved Result without a key.
    monkeypatch.delenv("NWQLIB_IONQ_API_KEY")
    choose("reopen")
    calls = local_backend.call_count
    exec(action, namespace)
    assert namespace["restored"].content_id == first_id and local_backend.call_count == calls

    choose("reopen", state=[0.0, 0.0, 1.0, 0.0])
    assert namespace["my_exact"] == 0.5 and namespace["energy"](namespace["recorded_counts"]) == -0.5
    with pytest.raises(ValueError, match="holds another Result"):
        exec(action, namespace)


def test_nexus_notebook_project_and_submission_choices(tmp_path, monkeypatch):
    """Exercise the reader's login, project creation, lookup, first submission and replay offline."""
    from types import SimpleNamespace
    from unittest.mock import Mock
    from nwqlib.backends import AerBackend
    from nwqlib.backends import nexus

    nbformat = pytest.importorskip("nbformat")
    cells = [cell.source for cell in nbformat.read(EXAMPLES_DIR / "quantinuum_nexus_run.ipynb", as_version=4).cells
             if cell.cell_type == "code"]
    account = next(cell for cell in cells if "ACCOUNT_ACTION = None" in cell)
    select = next(cell for cell in cells if "PROJECT_ACTION = None" in cell)
    submit = next(cell for cell in cells if "RUN_NEXUS = False" in cell)
    ref = SimpleNamespace(id="example-uuid", annotations=SimpleNamespace(name="example-project"))
    sdk = Mock()
    sdk.projects.get_all.return_value = []
    sdk.projects.create.return_value = sdk.projects.get.return_value = ref
    monkeypatch.setitem(sys.modules, "qnexus", sdk)
    local_backend = Mock(side_effect=lambda **options: AerBackend())
    monkeypatch.setattr(nexus, "NexusBackend", local_backend)
    namespace = {}
    exec(cells[0], namespace)

    for action in ("login", "switch"):
        exec(account.replace("ACCOUNT_ACTION = None", f"ACCOUNT_ACTION = {action!r}"), namespace)
        sdk.login.assert_called_with(force=action == "switch")
    create = select.replace("PROJECT_ACTION = None", "PROJECT_ACTION = 'create'").replace(
        'PROJECT_NAME = ""', f"PROJECT_NAME = {ref.annotations.name!r}")
    exec(create, namespace)
    sdk.projects.create.assert_called_once_with(name=ref.annotations.name)
    sdk.projects.get_all.return_value = [ref]
    with pytest.raises(ValueError, match="has this name"):
        exec(create, namespace)
    for field, lookup in (("PROJECT_NAME", {"name": ref.annotations.name}), ("PROJECT_ID", {"id": ref.id})):
        existing = select.replace("PROJECT_ACTION = None", "PROJECT_ACTION = 'existing'").replace(
            f'{field} = ""', f"{field} = {next(iter(lookup.values()))!r}")
        exec(existing, namespace)
        sdk.projects.get.assert_called_with(**lookup)
        assert namespace["project"] is ref
    assert sdk.projects.create.call_count == 1

    live = submit.replace("RUN_NEXUS = False", "RUN_NEXUS = True").replace(
        'Path.home() / "nwqlib-runs" / "nexus-qcels"', f"Path({str(tmp_path / 'run')!r})")
    exec(live, namespace)
    first_id = namespace["restored"].content_id
    with monkeypatch.context() as repeat:
        repeat.setattr(namespace["nwqlib"], "submit", Mock(side_effect=AssertionError("duplicate submission")))
        exec(live, namespace)
    assert namespace["restored"].content_id == first_id
    assert local_backend.call_args.kwargs["project"] == ref.id


def test_ibm_notebook_sends_the_readers_plan_from_a_fresh_kernel(tmp_path):
    """With LIVE = "my_plan", a run from the top in a fresh kernel sends the Plan of Section 4, here to local Aer."""
    nbformat = pytest.importorskip("nbformat")
    nbclient = pytest.importorskip("nbclient")
    pytest.importorskip("matplotlib")
    document = nbformat.read(EXAMPLES_DIR / "ibm_hardware_run.ipynb", as_version=4)
    parameters = next(
        cell for cell in document.cells
        if cell.cell_type == "code" and any(line.startswith("LIVE = None") for line in cell.source.splitlines())
    )
    parameters.source += ('\nLIVE, DEVICE, INSTANCE, ACCOUNT_NAME = "my_plan", "fictitious_device", '
                          '"crn:v1:fictitious-instance", "fictitious-profile"\n'
                          f'RUN_DIR = Path({str(tmp_path / "ibm-my_plan")!r})\n')
    document.cells.insert(0, nbformat.v4.new_code_cell(
        "import nwqlib.backends\nfrom nwqlib.backends import AerBackend\n"
        "nwqlib.backends.IBMRuntimeBackend = lambda **options: AerBackend()   # local Aer in place of IBM\n"))
    document.cells.append(nbformat.v4.new_code_cell(
        "with nwqlib.load_run(RUN_DIR, backend=AerBackend(), progress=False) as sent:\n"
        "    assert sent.plan.content_id == my_plan.content_id and len(sent.trace.submissions) == 1\n"
        "assert nwqlib.load_result(RUN_DIR.with_name('ibm-my_plan-result')).content_id == live_result.content_id\n"
        "assert 'qiskit_ibm_runtime' not in sys.modules\n"))
    execute_in_fresh_kernel(document, nbformat, nbclient)


def execute_in_fresh_kernel(document, nbformat, nbclient):
    """Clear the stored outputs and run `document` from the examples folder in a kernel of this interpreter."""
    for cell in document.cells:
        if cell.cell_type == "code":
            cell.outputs = []
    # Bind the kernel to this interpreter and checkout, then verify both inside the kernel.
    document.cells.insert(0, nbformat.v4.new_code_cell(
        "import sys, nwqlib\nfrom pathlib import Path\n"
        f"assert Path(sys.executable).resolve() == Path({sys.executable!r}).resolve()\n"
        f"assert Path(nwqlib.__file__).resolve() == Path({str(REPO_ROOT / 'src/nwqlib/__init__.py')!r}).resolve()\n"))
    client = nbclient.NotebookClient(document, timeout=NOTEBOOK_TIMEOUT_SECONDS,
                                     resources={"metadata": {"path": str(EXAMPLES_DIR)}})
    manager = client.create_kernel_manager()
    manager.kernel_spec.argv = [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"]
    client.execute()


# Documentation examples. The ```python blocks of README.md and docs/**/*.md run in page order in one namespace,
# as a reader who copies the page runs them, in a fresh working directory.
DOCS_DIR = REPO_ROOT / "docs"
FENCE = re.compile(r"^(?P<indent>[ \t]*)```(?P<lang>[\w+-]*)[^\n]*\n(?P<body>.*?)^(?P=indent)```[ \t]*$",
                   re.M | re.S)
# Modules installed only with optional extras. A page that needs an absent one is skipped.
OPTIONAL_MODULES = frozenset({"nwqec", "qdk", "qnexus", "pyscf", "openfermion", "qiskit_ibm_runtime",
                              "qiskit_ionq", "requests", "qiskit_qasm3_import", "openqasm3"})
PROVIDER_BACKENDS = frozenset({"IBMRuntimeBackend", "IonQBackend", "NexusBackend", "NWQSimBackend",
                               "NWQSimSlurmBackend"})
# algorithm_protocol.md calls the reader's Method modules my_methods and my_methods_metadata, and names the
# reference external Method in tests/ as their model.
READER_MODULES = {"my_methods": "_hadamard_method", "my_methods_metadata": "_hadamard_method_metadata"}
# The blocks no reader can run offline, by the start of their text: provider submissions need an account, the
# `backend = ...` template needs a provider, and the fragments act on a Result or Run of the reader's own.
# Listing them keeps a new NameError or provider call on a page from being skipped silently.
EXPECTED_SKIPS = {
    "docs/algorithms/qsci.md": ("import nwqlib\nfrom nwqlib.backends import IBMRuntimeBackend",),
    "docs/backends.md": ("backend = ...",),
    "docs/cli.md": ('result.save("my-result")',),
    "docs/nexus.md": ("from pathlib import Path\nimport nwqlib",),
    "docs/prepared_execution.md": ("from nwqlib.backends import IBMRuntimeBackend",),
    "docs/profiles.md": ("from nwqlib.backends import align_telemetry",),
    "docs/run_archives.md": ("from nwqlib.backends import IBMRuntimeBackend", "with nwqlib.load_run(snapshot"),
    "docs/slurm.md": ("import os\nfrom datetime import datetime, timedelta",
                      "import json\nimport os\nfrom pathlib import Path",
                      "import nwqlib\nfrom nwqlib.backends import NWQSimSlurmBackend"),
}


def python_blocks(path):
    """Return the ```python blocks of a Markdown page in order, without the indentation of list items."""
    blocks = []
    for match in FENCE.finditer(path.read_text(encoding="utf-8")):
        if match.group("lang") == "python":
            indent = match.group("indent")
            blocks.append("\n".join(line.removeprefix(indent) for line in match.group("body").splitlines()))
    return blocks


DOC_PAGES = tuple(str(path.relative_to(REPO_ROOT))
                  for path in (REPO_ROOT / "README.md", *sorted(DOCS_DIR.rglob("*.md"))) if python_blocks(path))


def skip_reason(tree, namespace):
    """Return why a reader cannot run this block offline after the page's earlier blocks, or None."""
    nodes = tuple(ast.walk(tree))
    if any(isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) and node.value.value is Ellipsis
           for node in nodes):
        return "template"
    calls = {node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", None)
             for node in nodes if isinstance(node, ast.Call)}
    if calls & PROVIDER_BACKENDS and calls & {"prepare", "submit", "load_run"}:
        return "provider submission"
    defined = set(dir(builtins)) | set(namespace)
    for node in nodes:
        if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
            defined.add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            defined.add(node.name)
        elif isinstance(node, ast.arg):
            defined.add(node.arg)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            defined.update((alias.asname or alias.name).split(".")[0] for alias in node.names)
    if any(isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id not in defined
           for node in nodes):
        return "fragment on an undefined object"
    return None


def run_page(path, checks, monkeypatch):
    """Run the page's blocks in order, and each check after the first block that contains its anchor.

    Returns the text of the skipped blocks.
    """
    for name, module in READER_MODULES.items():
        monkeypatch.setitem(sys.modules, name, importlib.import_module(module))
    namespace = {"__name__": "__main__"}
    skipped, pending = [], list(checks)
    for index, block in enumerate(python_blocks(path)):
        tree = ast.parse(block)
        if skip_reason(tree, namespace) is not None:
            skipped.append(block)
            continue
        try:
            exec(compile(tree, f"{path.name}, block {index + 1}", "exec"), namespace)
        except ModuleNotFoundError as error:
            if error.name is None or error.name.split(".")[0] not in OPTIONAL_MODULES:
                raise
            pytest.skip(f"{path.name} needs the optional module {error.name}")
        for anchor, check in tuple(pending):
            if anchor in block:
                exec(check, namespace)
                pending.remove((anchor, check))
    assert not pending, f"no block contains the anchors {[anchor for anchor, _ in pending]}"
    return skipped


# Independent values of the quantities the pages print, each checked after the first block that contains its
# anchor. The references are closed forms, SciPy or NumPy linear algebra and Qiskit statevectors. Each tolerance
# names its class from docs/FRAMEWORK.md, "Accuracy and tolerance classes".
LCHS_QUICKSTART = """
import numpy as _np
from scipy.linalg import expm as _expm
_reference = _expm(-0.1 * _np.array([[0.4, 0.15], [0.05, 0.25]])) @ _np.array([1.0, 0.0])
# Method-error-bounded: LCHS splits approx_tol = 0.01 between the dropped k tail and the k
# quadrature. The dense SELECT runs on Aer's exact statevector, which adds only rounding (an imaginary residue of
# 1.5e-12 here), covered by 1e-9.
assert _np.linalg.norm(result.solution - _reference) <= 0.01 + 1e-9
"""
DOC_CHECKS = {
    "README.md": (("LCHS()", LCHS_QUICKSTART),),
    "docs/index.md": (("LCHS()", LCHS_QUICKSTART),),
    "docs/quickstart.md": (
        ("method=LCHS())\nprint", LCHS_QUICKSTART),
        ("approx_tol=0.001", """
# Method-error-bounded: the classical evaluation of the finite sum adds only rounding to the 0.001 budget.
assert _np.linalg.norm(refined.solution - _reference) <= 0.001 + 1e-12
"""),
        ("load_result(", """
# Exact: loading returns the saved array.
assert _np.array_equal(restored.solution, result.solution)
"""),
    ),
    "docs/problems.md": (("QuadraticForm(observable=Z)", """
# Machine precision: for b = (3, 4), <Z> = (9 - 16)/25 and b^T Z b = ||b||^2 <Z> = -7.
assert abs(normalized.value - (-7 / 25)) <= 1e-12 and abs(quadratic.value - (-7)) <= 1e-12
"""),),
    "docs/algorithms/expectation.md": (
        ("physical = solve(", """
# Machine precision: the unit state (1, 1)/sqrt(2) gives <diag(2, 0)> = 1, and b = (2, 2) gives b^T diag(2, 0) b = 8.
assert abs(result.value - 1) <= 1e-12 and abs(physical.value - 8) <= 1e-12
"""),
        ("accuracy=target", """
from math import ceil as _ceil, log as _log
# Exact: by Hoeffding's inequality an estimate in a range of width 2 (the eigenvalues 0 and 2) needs
# n = ceil(ln(2/delta) 2**2/(2 eps**2)) shots for eps = 0.05 at confidence 1 - delta = 0.95.
assert selected.shots == _ceil(_log(2 / 0.05) * 2**2 / (2 * 0.05**2))
"""),
    ),
    "docs/algorithms/lanczos.md": (
        ("krylov_dimension=2)\nresult", """
from math import sqrt as _sqrt
# Machine precision: a two-dimensional Krylov space spans the 2x2 problem, whose lowest eigenvalue is
# 1 - sqrt(5)/2.
assert abs(result.eigenvalue - (1 - _sqrt(5) / 2)) <= 1e-12
"""),
        ("csr_matrix", """
from math import sqrt as _sqrt
# Machine precision: the lowest eigenvalue of [[1, .2], [.2, -1]] is -sqrt(1.04), on both paths.
assert max(abs(classical.eigenvalue + _sqrt(1.04)), abs(quantum.eigenvalue + _sqrt(1.04))) <= 1e-12
"""),
    ),
    "docs/algorithms/qls.md": (
        ("result = solve(problem, method=QLS(), seed=7)", """
import numpy as _np
_A = _np.array([[1.1, .1], [.1, .9]])
_x = _np.linalg.solve(_A, [1., .25])
# Method-error-bounded: for Hermitian A with its spectrum in the polynomial domain, |kappa y P(y) - 1| <= epsilon_inv
# = 0.01 on every eigenvalue bounds the polynomial part of the relative error of x by 0.01. The phases add
# kappa*s*delta/||y|| and the statevector circuit adds rounding, so this assertion is for this input and not a general bound.
assert _np.linalg.norm(x - _x) / _np.linalg.norm(_x) <= 0.01 + 1e-9
"""),
        ("estimate(selected)", """
# Machine precision: kappa_be is alpha divided by the smallest singular value of A.
_sigma_min = _np.linalg.svd(_A, compute_uv=False)[-1]
assert abs(selected.reconstruction.kappa_be - selected.reconstruction.alpha / _sigma_min) <= 1e-12
"""),
    ),
    "docs/algorithms/qsci.md": (
        ("result = solve(problem, method=QSCI(reference=(0, 2))", """
from math import hypot as _hypot
# In the paired subspace H has diagonals -2 and +2 and off-diagonal -0.25 Ha.
assert abs(result.eigenvalue + _hypot(2, 0.25)) <= 1e-12
assert result.pools.sector_shots == result.pools.returned_shots == 64
"""),
        ("print(result.eigenvalue, result.determinants", """
# Exact: the reference |both on site 0> couples to no other measured determinant, so the 1x1 projection is H_ff = U = 2.
assert result.eigenvalue == 2.0 and result.determinants == [5]
"""),
        ("product = spin_strings.analyze_counts", """
from math import sqrt as _sqrt
# Machine precision: the four products span the sector, whose lowest eigenvalue is (U - sqrt(U**2 + 16 t**2))/2 = 1 - sqrt(5).
assert abs(product.eigenvalue - (1 - _sqrt(5))) <= 1e-12 and product.determinants == [5, 6, 9, 10]
# Exact: the circuit prepares (|5> + |10>)/sqrt(2), so only labels 5 and 10 are measured, all 100 shots in the sector.
# Label 5 is also the reference (1 + 16), and 6 and 9 are products of measured halves only (8).
assert product.origins.tolist() == [17, 8, 8, 1]
assert product.returned_counts.tolist()[1:3] == [0, 0] and int(product.returned_counts.sum()) == 100
"""),
        ("group_result = solve(selected)", """
from math import sqrt as _sqrt
# Machine precision: the even-parity ground state of the dimer lies in the span of the two closed-shell determinants.
# The rotated coefficients carry binary64 rounding of order 1e-16 on entries at most 2.
assert abs(group_result.eigenvalue - (1 - _sqrt(5))) <= 1e-12 and group_result.determinants == [5, 10]
"""),
        ("forecast = result.plan.reconstruction", """
# Closed form: K = 6 written strings of H, caps (1, 2, 4) and E = min(sector 4, 2*100 + 1) = 4 give
# u = (1, 1, 2, 4) and the bound K*(1 + (1 + 2) + (2 + 4)) = 60. Label 10 does not couple to the reference 5,
# so the analysis applies the strings to the reference once to project it and once to search: 2K = 12.
assert (forecast.eligible_bound, forecast.max_dimension, forecast.string_applications) == (4, 4, 60)
assert (result.dimension, result.string_applications) == (1, 12)
"""),
    ),
    "docs/algorithms/qfd.md": (
        ("print(result)", """
import numpy as _np
_P = {"I": _np.eye(2), "X": _np.array([[0., 1.], [1., 0.]]), "Z": _np.diag([1., -1.])}
_A = sum(_c * _np.kron(_P[_l[0]], _P[_l[1]]) for _l, _c in terms)
_ground = _np.linalg.eigvalsh(_A)[0]
# Machine precision: the reference energy is the diagonal entry of A at |00>, and with exact H and S the Ritz value
# lies between the ground energy of the 4x4 matrix and the reference energy. The page prints the ground energy to
# 7 decimals and the gap to 2 significant digits.
assert abs(result.reference_energy - _A[0, 0]) <= 1e-12
assert _ground - 1e-12 <= result.eigenvalue <= result.reference_energy + 1e-12
assert abs(_ground + 1.2769679) <= 5e-8 and 0.00905 <= result.eigenvalue - _ground < 0.00915
"""),
        ("shots=1000, seed=7)", """
# Exact: M = 3 powers and the G = 3 qubit-wise commuting groups that the page names give M**2 G settings of 1000
# shots, and the members of each group commute qubit-wise.
_labels = [[sampled.reconstruction.pencil.nonidentity_terms[_k][0] for _k in _g.indices]
           for _g in sampled.reconstruction.pencil.groups]
assert sorted(map(sorted, _labels)) == [["IZ", "XI"], ["XX"], ["ZI", "ZZ"]]
assert all(_a == _b or "I" in (_a, _b) for _g in _labels for _u in _g for _v in _g for _a, _b in zip(_u, _v))
assert len(sampled.experiments) == 3**2 * 3
assert nwqlib.estimate(sampled).quantity("shots").fact.value.numerator == 27 * 1000
"""),
        ("analyze(overlap_cutoff=1e-3)", """
import numpy as _np
_H = _np.array([[complex(_z.real, _z.imag) for _z in _row] for _row in again.pencil.hamiltonian])
_S = _np.array([[complex(_z.real, _z.imag) for _z in _row] for _row in again.pencil.overlap])
_s, _Q = _np.linalg.eigh(_S)
_kept = _s > 1e-3
_X = _Q[:, _kept] / _np.sqrt(_s[_kept])
# Machine precision: NumPy's spectrum of the saved S matches the recorded one, the cutoff 1e-3 keeps the two
# directions above it, and canonical orthogonalization on them gives the reported Ritz value. The kept overlap
# eigenvalues are at least 0.028, so rounding stays far below 1e-10.
assert _np.allclose(sorted(loaded.pencil.overlap_eigenvalues), _s, rtol=0, atol=1e-12)
assert again.pencil.kept_rank == int(_kept.sum()) == 2
assert abs(again.eigenvalue - _np.linalg.eigvalsh(_X.conj().T @ _H @ _X)[0]) <= 1e-10
"""),
        ("chemistry_evolution_terms(data)", """
import numpy as _np
_ground = _np.linalg.eigvalsh(data.hamiltonian.to_matrix())[0]
# Machine precision: the reference energy of the RHF occupation is PySCF's RHF energy, and with exact H and S the
# Ritz value lies between the ground energy of A, from Qiskit's dense matrix, and the reference energy. This checks
# only the page's bound claim for H2, not the printed Ritz value. tests/test_qfd.py checks the fermionic blocks and V
# against independent references.
assert abs(chem.reference_energy - data.rhf_energy) <= 1e-10
assert _ground - 1e-10 <= chem.eigenvalue <= chem.reference_energy + 1e-10
assert "particle-number sector N = 2" in chem.plan.assumptions[2]
"""),
    ),
    "docs/algorithms/qhd.md": (("analysis = result.analyze()", """
from fractions import Fraction as _Fraction
# Machine precision: the interior grid of [-1, 1] with two points is {-1/3, 1/3}. Exact readout gives every point
# positive weight, so the candidate is 1/3, the point nearest 0.2, with objective (1/3 - 1/5)**2 = 4/225.
assert analysis.candidate == (-1 + 2 * (2 / 3),)
assert abs(analysis.objective - float(_Fraction(4, 225))) <= 1e-15 and analysis.valid_probability == 1.0
"""),),
    "docs/algorithms/qpe.md": (("grid_size=8192", """
# Method-error-bounded: the prepared state is the eigenvector of -0.7, so the QCELS signal has one frequency and its
# fit has no model error. 1e-9 covers the fit's convergence on the analysis grid (6e-16 observed).
assert abs(result.eigenvalue + 0.7) <= 1e-9 and abs(refined.eigenvalue + 0.7) <= 1e-9
"""),),
    "docs/own_circuit.md": (
        ('SparsePauliOp.from_list([("ZZ", 1.0), ("XX", 0.5)])', """
from qiskit.quantum_info import Statevector as _Statevector
# Machine precision: the Bell state of the circuit gives <ZZ> + 0.5 <XX> = 1.5, and solve evaluates it exactly.
assert abs(result.value - _Statevector(qc).expectation_value(H).real) <= 1e-12
"""),
        ("controlled.decompose()", """
# Machine precision: the definition of mcp matches its matrix at machine precision (6e-16 in the spectral norm on this
# circuit with Qiskit 2.6.0), so the original circuit is the reference.
assert abs(exact_definition.value - _Statevector(controlled).expectation_value(parity).real) <= 1e-12
import numpy as _np
from qiskit.quantum_info import Operator as _Operator
# The direct difference keeps the global phase.
assert _np.linalg.norm(_Operator(expanded).data - _Operator(controlled).data, 2) <= 1e-12
"""),
        ("evolved.decompose()", """
from nwqlib.problems import prepare_qiskit as _prepare_qiskit, state_input as _state_input
from scipy.linalg import expm as _expm
# First relation, machine precision: this definition is approximate, so the decomposed circuit is the reference. NWQLib's
# copy has that circuit's matrix, and the returned value is that circuit's expectation. This circuit has no global phase,
# so this check cannot see a dropped one. test_semantic_blocks.py::
# test_supplied_selected_preparation_forward_inverse_control_and_unknown_laws keeps that relation.
_held = _prepare_qiskit(_state_input(expanded)).circuit
assert _np.linalg.norm(_Operator(_held).data - _Operator(expanded).data, 2) <= 1e-12
assert abs(approximate_definition.value - _Statevector(expanded).expectation_value(H).real) <= 1e-12
# Second, separate relation: that circuit against the desired propagator, from SciPy after the Bell circuit. The page's
# exact value comes from the same propagator. The 1e-6 only separates a nonzero product-formula error from the 1e-12 of
# the first relation, so the example can tell the two references apart.
_desired = _expm(-0.3j * generator.to_matrix()) @ _Operator(qc).data
assert _np.linalg.norm(_Operator(expanded).data - _desired, 2) > 1e-6
_exact = _desired[:, 0]
_exact_value = (_exact.conj() @ H.to_matrix() @ _exact).real
assert abs(_exact_value - _Statevector(evolved).expectation_value(H).real) <= 1e-12
assert abs(approximate_definition.value - _exact_value) > 1e-6
"""),
        ("reopened.exposure", """
# Exact: the GHZ state has support on 000 and 111 only, all 100 shots are counted, and loading returns the saved
# counts.
assert set(dict(result.counts)) <= {"000", "111"} and sum(dict(result.counts).values()) == 100
assert restored.counts == result.counts
"""),
    ),
    "docs/aer.md": (
        ("backend=AerBackend())\nprint", """
# Exact: |0> is an eigenstate of Z, so every shot gives +1.
assert result.value == 1.0
"""),
        ("from_noise_model(noise)", """
from math import sqrt as _sqrt
# Statistical: reading 1 for 0 with probability 0.05 gives E[Z] = 0.9. With 128 shots the binomial sigma of the
# Z estimate is 2 sqrt(0.05 * 0.95/128), and the assertion allows 5 sigma.
assert abs(noisy.value - 0.9) <= 5 * 2 * _sqrt(0.05 * 0.95 / 128)
"""),
        ("run.wait().value", """
# Exact: |+> is an eigenstate of X, so every shot gives +1.
assert run.result.value == 1.0
"""),
    ),
    "docs/prepared_execution.md": (("limits=limits)", """
from math import sqrt as _sqrt
# Exact: the Run completed the planned shots. Statistical: <I + Z> = 1 for (1, 1)/sqrt(2), the 64-shot binomial
# sigma of 1 + <Z> is 2 sqrt(0.25/64), and the assertion allows 5 sigma.
assert run.exposure["completed"]["shots"] == plan.shots == 64
assert abs(result.value - 1) <= 5 * 2 * _sqrt(0.25 / 64)
"""),),
    "docs/run_archives.md": (("expectation-run", """
# Exact: every shot of the Z eigenstate gives +1. The reopened Run returns the saved Result without measuring
# again, and its completed work stays the planned 64 shots.
assert restored.value == result.value == same_result.value == 1.0
assert same_result.content_id == result.content_id and completed.exposure["completed"]["shots"] == 64
"""), ("direct-run", """
# Exact: every shot of the Z eigenstate gives +1. The Result of the reopened Run uses the directly submitted
# measurement as its only job, with its original attempt and 64 shots.
direct = reopened.result
assert direct.value == 1.0 and direct.data.trace.jobs == 1
assert [(chunk.attempt, chunk.returned_shots) for chunk in direct.data.observations.chunks] == [(attempt, 64)]
"""),),
    "docs/saved_evidence.md": (("analyze(inference=hoeffding)", """
from math import log as _log, sqrt as _sqrt
# Exact: reanalysis keeps the saved estimate. Machine precision: Hoeffding's radius for 256 shots of a value in
# [-1, 1] at failure probability 0.05 is 2 sqrt(ln(2/0.05)/(2*256)). Statistical: <Z> is 0 in (1, 1)/sqrt(2), the
# 256-shot binomial sigma is 2 sqrt(0.25/256), and the assertion allows 5 sigma.
assert revised.value == restored.value == result.value
assert abs(revised.facts[0].fact.value.value - 2 * _sqrt(_log(2 / 0.05) / (2 * 256))) <= 1e-15
assert abs(result.value) <= 5 * 2 * _sqrt(0.25 / 256)
"""),),
    "docs/scientist.md": (
        ("nwqlib.compare(", """
# Exact: the logical width estimated for each row is the qubit count of every circuit that prepare builds for it.
for _row in comparison.rows:
    _prepared = nwqlib.prepare(_row.plan, settings="all")
    _widths = {_prepared.inspect_resources(index=_i)["num_qubits"] for _i in range(len(_prepared.setting_names))}
    _prepared.run.close()
    assert _widths == {_row.estimate.quantity("logical_width", location="logical_device").fact.value.numerator}
"""),
        ("compared-gcim-result", """
from math import sqrt as _sqrt
# Machine precision. Lanczos with m = 2 from |00> spans |00> and (|01> + |10>)/sqrt(2), where H restricts to
# [[1, 1/sqrt(2)], [1/sqrt(2), -1]] with lowest eigenvalue -sqrt(3/2). The GCIM basis spans the exchange-symmetric
# sector, which contains the ground state of H, -sqrt(2).
_found = {_row.method.descriptor.method: nwqlib.solve(_row).eigenvalue for _row in comparison.rows}
assert abs(_found["chebyshev_lanczos"] + _sqrt(3 / 2)) <= 1e-12 and abs(_found["fixed_gcim"] + _sqrt(2)) <= 1e-12
assert restored.eigenvalue == result.eigenvalue
"""),
    ),
    "docs/verification.md": (
        ('LCHSVerification(reference="expm"', """
# Machine precision: the verification fact is the L2 distance to SciPy's expm reference computed here.
assert abs(facts[0].fact.value.value - np.linalg.norm(result.solution - expm(-0.1 * A) @ u0)) <= 1e-15
"""),
        ("stricter = checks.revise", """
# Exact: both comparisons pass because the distance computed here is below the stricter threshold 0.001.
assert np.linalg.norm(result.solution - expm(-0.1 * A) @ u0) < 0.001
assert [check.status for check in certificate.checks] == ["PASS", "PASS"]
"""),
    ),
    "docs/resources.md": (("inspect_resources(index=0)", """
# Exact: the estimated logical width is the width of the prepared circuit.
assert native["num_qubits"] == workload.quantity("logical_width", location="logical_device").fact.value.numerator
"""),),
    "docs/profiles.md": (("forecast = estimate(", """
# Exact in binary64: one invocation, one exact evaluation and the three operations of the h, z, h preparation
# give 0.25 + 0.5 + 3 * 0.125 s. A one-qubit complex128 state holds 2 amplitudes of 16 bytes.
assert assessment.predictions[0].seconds.value == 0.25 + 0.5 + 3 * 0.125
assert state.fact.value.numerator == 2 * 16
"""),),
    "docs/blocks.md": (("encoding_semantics", """
# Exact: the PREP-SELECT normalization is the l1 norm of the Pauli coefficients -2, 1 and 3.
assert construction.encoding_semantics("encoding").alpha == 2 + 1 + 3
"""),),
    "docs/api/subroutines/lcu.md": (("build_lcu_circuit", """
# Machine precision: alpha times the encoded block is 0.75 I - 0.25 Z.
assert np.allclose(alpha * block, np.diag([0.5, 1.0]), rtol=0, atol=1e-12)
"""),),
}


def test_every_page_with_checks_or_skips_is_collected():
    # DOC_PAGES holds only pages with a ```python block, so an entry for a page that lost its
    # blocks, or whose fences changed language, would otherwise never be read.
    assert not (set(DOC_CHECKS) | set(EXPECTED_SKIPS)) - set(DOC_PAGES)


@pytest.mark.parametrize("page", DOC_PAGES)
def test_documentation_page_runs_and_matches_its_references(page, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    skipped = run_page(REPO_ROOT / page, DOC_CHECKS.get(page, ()), monkeypatch)
    expected = EXPECTED_SKIPS.get(page, ())
    assert len(skipped) == len(expected) and all(
        block.startswith(start) for block, start in zip(skipped, expected)), skipped
