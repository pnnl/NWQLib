"""Plan resolution memory over long point sequences."""

import nwqlib
from nwqlib.algorithms.expectation import ExpectationMethod
from nwqlib.operators import ingest_pauli
from nwqlib.problems import Expectation


def test_plan_resolution_preserves_bindings_with_bounded_storage():
    import gc
    import tracemalloc

    from nwqlib.core.records import Float64
    from nwqlib.ir import Binding, Expression, Parameter, ParameterRef

    problem = Expectation(state=[2.0, 2.0], observable=ingest_pauli((("I", 1.0), ("Z", 1.0)), num_qubits=1))
    base = nwqlib.plan(problem, method=ExpectationMethod(), seed=7)
    program = base.construction.program
    program = program.revise(
        parameters=program.parameters + (Parameter(name="a", domain="real"), Parameter(name="k", domain="integer")),
        expressions=program.expressions + (Expression(id="a", value=ParameterRef(parameter="a")),))
    construction = base.construction.revise(program=program)
    plan = base.revise(construction=construction,
                       error_model=base.error_model.revise(construction_id=construction.content_id))
    name = plan.experiments[0].name
    def bindings(i, k=1):
        return Binding(parameter="a", value=Float64(value=0.123 + 1e-3 * i)), Binding(parameter="k", value=k)

    def point(i, target=plan):
        realization = target.resolve(name, bindings=bindings(i))
        return realization, realization.selected_construction(target)

    first = point(0)
    # Memo-owned storage and the Plan's private cache stay constant over a
    # long sequence of distinct points: 300 and 3,000 points hold the same.
    gc.collect()
    tracemalloc.start()
    try:
        for i in range(1, 301):
            point(i)
        gc.collect()
        after_300, entries = tracemalloc.get_traced_memory()[0], len(plan._cache)
        for i in range(301, 3001):
            point(i)
        gc.collect()
        growth = tracemalloc.get_traced_memory()[0] - after_300
    finally:
        tracemalloc.stop()
    assert len(plan._cache) == entries and growth < 65536
    last, _ = point(3000)
    assert plan.resolve(name, bindings=bindings(3000)[::-1]) == last
    assert point(0) == first
    changed = plan.revise(shots=100)
    realization, _ = point(0, changed)
    assert realization.plan_id == changed.content_id != plan.content_id
