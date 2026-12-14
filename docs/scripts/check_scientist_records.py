#!/usr/bin/env python3
"""Compare three energy methods without loading optional SDKs."""

import argparse

import builtins
import importlib.abc
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def child(poison=False):
    """Check that estimates and row selection reuse the original Plans."""
    from docs.scripts.check_core_records import BLOCKED

    forbidden_prefixes = tuple(name for name in BLOCKED if not name.startswith("nwqlib.")) + (
        "nwqlib.backends.qiskit_aer",
        "nwqlib.backends.ibm_runtime",
        "nwqlib.backends.ionq",
        "nwqlib.backends.nexus",
        "nwqlib.backends.nwqsim",
        "nwqlib.backends.nwqec",
        "nwqlib.backends.qre",
        "openfermion",
        "pyscf",
        "qiskit_nature",
        "matplotlib",
        "pandas",
        "IPython",
        "nbformat",
        "jupyter",
    )
    attempts = []

    def forbidden(name):
        return any(name == p or name.startswith(p + ".") for p in forbidden_prefixes)

    def record(name):
        if forbidden(name):
            attempts.append(name)
            raise ImportError("blocked SDK/provider import: " + name)

    original = builtins.__import__

    def guarded(name, globals=None, locals=None, fromlist=(), level=0):
        record(name)
        for item in fromlist or ():
            record(name + "." + item)
        return original(name, globals, locals, fromlist, level)

    class Blocker(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            record(fullname)
            return None

    # Intercept both import entry points and record attempts before raising.
    # The final assertion must also catch forbidden imports swallowed by callers.
    builtins.__import__ = guarded
    sys.meta_path.insert(0, Blocker())
    if poison:
        try:
            __import__("qiskit")
        except ImportError:
            pass
    import nwqlib
    from nwqlib.algorithms import FixedGCIM, Lanczos
    from nwqlib.algorithms.qpe import QCELS
    from nwqlib.core import Scope
    from nwqlib.problems.inputs import ingest_vector
    from nwqlib.resources import ResourceContext

    # Select three energy methods on one fixed matrix whose two supplied
    # preparations span the complete trial space. No reference solve runs.
    initial = ingest_vector([1.0, 0.0])
    planned = nwqlib.compare(
        nwqlib.Eigenproblem(A=[[1.0, 0.25], [0.25, 2.0]], unit="Ha", scope=Scope(domain="fixed energy comparison 1")),
        methods=(
            Lanczos(initial_state=initial, krylov_dimension=2),
            FixedGCIM(basis=(initial, ingest_vector([0.0, 1.0]))),
            QCELS(initial_state=initial),
        ),
        context=ResourceContext(batch_schedule="serial"),
        seed=7,
    )
    assert tuple(row.method.descriptor.method for row in planned.rows) == (
        "chebyshev_lanczos", "fixed_gcim", "qcels")
    assert all(row.plan is not None for row in planned.rows)
    plans = tuple(row.plan for row in planned.rows)
    assert all(plan.problem.content_id == planned.problem.content_id for plan in plans)
    events = []

    def blocked(*args, **kwargs):
        events.append("forbidden repeated work")
        raise AssertionError(events[-1])

    import socket
    import nwqlib.blocks as blocks
    import nwqlib.execution as execution
    from nwqlib.operators.inputs import OperatorInput

    for plan in plans:
        type(plan.method).plan = blocked
    OperatorInput.pauli_terms = blocked
    blocks.lower_qiskit = blocked
    execution.prepare = execution.submit = blocked
    socket.socket = blocked
    for index, plan in enumerate(plans):
        row = planned.select(index)
        assert row.plan is plan
        assert nwqlib.estimate(plan, context=row.estimate.context) == row.estimate
    loaded_modules = [name for name in sys.modules if forbidden(name)]
    if attempts or loaded_modules or events:
        raise AssertionError(
            f"scientist isolation violation: attempts={attempts}, loaded={loaded_modules}, events={events}"
        )
    print("Planning, comparison and estimation passed without SDK imports or repeated planning.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--poison", action="store_true", help="inject a forbidden import; this audit must fail")
    args = parser.parse_args(argv)
    child(args.poison)


if __name__ == "__main__":
    main()
