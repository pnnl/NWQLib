"""Resource estimates of complete Plans and individual queries."""


def test_adapt_query_cost_and_whole_run_estimate():
    """Each sampled query uses eight shots. The outcomes determine how many queries run."""
    from nwqlib import Eigenproblem, estimate, plan, prepare
    from nwqlib.algorithms import ADAPT
    from nwqlib.core.records import Rational
    from nwqlib.operators import ingest_pauli
    from nwqlib.resources import estimate as fold
    from nwqlib.resources.records import GATES

    adaptive = plan(
        Eigenproblem(A=ingest_pauli((("Z", 1.0),), num_qubits=1)),
        method=ADAPT(
            initial_state=[1.0, 1.0],
            pool=(ingest_pauli((("Y", 1j),), num_qubits=1),),
            max_iterations=1,
        ),
        shots=8,
        seed=7,
    )
    problem, method = adaptive.problem, adaptive.method
    reason = method.query_catalog_reason()
    routes = {
        "sampled": (adaptive, {"exact_evaluations"}),
        "exact": (plan(problem, method=method, seed=7), {"shots"}),
        "classical": (plan(problem, method=method, execution="classical", seed=7),
                      {*GATES, "calls", "measurements", "resets", "settings", "unique_settings",
                       "preparation_components", "shots", "exact_evaluations"}),
    }
    for route, (selected_plan, zeros) in routes.items():
        workload, own = estimate(selected_plan), fold(selected_plan.construction)
        assert reason in workload.assumptions and reason not in own.assumptions
        for quantity in workload.quantities:
            fact = quantity.fact
            if quantity.metric == "statevector_bytes":
                assert quantity.interpretation == "unavailable"
            elif quantity.location is not None:
                twin = own.quantity(quantity.metric, location=quantity.location)
                assert quantity.population == fact.scope.domain
                assert "declared footprint" in quantity.population and "whole-workload" not in quantity.population
                assert (fact.availability, fact.value, fact.symbol, fact.evidence, quantity.interpretation,
                        quantity.required_schedule) == (twin.fact.availability, twin.fact.value, twin.fact.symbol,
                                                        twin.fact.evidence, twin.interpretation,
                                                        twin.required_schedule)
            elif quantity.metric in zeros:
                assert fact.value == Rational(numerator=0, denominator=1) and quantity.interpretation == "exact"
            else:
                assert fact.availability == "unknown" and fact.reason == reason
        if route == "classical":
            continue
        width = workload.quantity("logical_width", location="logical_device")
        assert width.fact.availability == "symbolic"
        assert width.required_schedule == ("serial_acquisitions" if route == "sampled" else None)
        # One prepared query is a fully bound point. Its own construction
        # requests one setting of eight shots, or one exact evaluation, and
        # keeps the gate counts that no law gives unavailable.
        with prepare(selected_plan, progress=False).run as run:
            (receipt,) = run.data.receipts
        point = fold(receipt.realization.selected_construction(selected_plan))
        metric, requested = ("shots", 8) if route == "sampled" else ("exact_evaluations", 1)
        assert point.quantity("settings").fact.value == Rational(numerator=1, denominator=1)
        assert point.quantity(metric).fact.value == Rational(numerator=requested, denominator=1)
        assert point.quantity("cx").fact.availability == "unknown" and reason not in point.assumptions
