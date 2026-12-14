"""Finite classical LCHS evaluation and exact initial-condition identities."""

from nwqlib._limits import ResourceLimitError, exceeds
from math import fsum
from dataclasses import replace
from typing import NamedTuple
import numpy as np

from nwqlib.artifacts import ArrayOutput, UnavailableOutput
from nwqlib.blocks.kernels import BoundKernel, KernelOutput
from nwqlib.blocks.records import SelectedConstruction, SelectedKernel
from nwqlib.core.planning import Plan, Experiment, ObservationSpec
from nwqlib.core.records import Float64, InputRef
from nwqlib.evidence.error_model import exact_readout_sampling
from nwqlib.execution import KernelApplication, ScalarValue
from nwqlib.evidence.records import Evidence
from nwqlib.ir import Binding, ClassicalStage, Definition, Program, Sequence
from nwqlib.operators.access import _check_bytes
from nwqlib.problems.records import Solution, StateVector, NormSquared, NormalizedExpectation, QuadraticForm, Samples
from nwqlib.problems.inputs import compose_recovery
from nwqlib.problems.scalars import physical_scalar, physical_vector_statistics
from nwqlib._run_journal import _json_bound
from nwqlib.resources.records import ResourceLaw, Workspace
from .primary_records import METHOD, LCHSReconstruction, LCHSAnalysis
from .analysis import error_model, fact, result_fields
from .solution_error_budget import (application_weight, psd_recovery, psd_recovery_exponent, psd_recovery_part,
                                    psd_recovery_scale)


def initial_accuracy_shots(method,problem,*,output,accuracy):
    """Return the shots per measurement setting of a sampling-accuracy request on the no-evolution route, or None when it acquires nothing.

    ``plan_initial`` answers a NormSquared and a zero physical quadratic form
    from the input, with no data collection, so no count is selected. A
    nonzero initial QuadraticForm measures the initial-state PREP in the
    qubit-wise commuting groups of ``quantum.lchs_readout``, with no success
    qubits and the recovery ``Gamma = ||u0||``, the input's PhysicalScale
    (``_initial_acquisition``), so its count is the quadratic-form law of
    ``analysis.sufficient_counts`` at that recovery
    (``quantum.sampling_readout``).
    """
    return _initial_accuracy(method,problem,output=output,accuracy=accuracy)[0]


def _initial_accuracy(method,problem,*,output,accuracy):
    """Return ``(shots, readout)`` of `initial_accuracy_shots`, ``(None, None)`` when nothing is acquired.

    ``readout`` is the ``(terms, settings, groups, comparisons)`` grouping of
    ``quantum.sampling_readout``, on the same system qubits as
    ``_initial_acquisition``, so the plan pass emits it without grouping again.
    """
    from nwqlib.algorithms.protocol import ApplicabilityError
    from .quantum import sampling_readout
    scale = problem.initial_state.preparation.physical_scale
    if not isinstance(output,QuadraticForm) or scale.mantissa==0:
        return None,None
    q = max(1,(problem.dimension-1).bit_length())
    target,readout = sampling_readout(problem,output,accuracy,num_qubits=q,method=method)
    shots = target.shots(compose_recovery(scale))
    if shots is None:
        raise ApplicabilityError("the initial-state counts for this sampling radius exceed the shots per setting that a saved Plan can hold")
    return shots,readout


def plan_initial(method,problem,*,output,execution,shots,rng,zero,accuracy=None):
    """Plan the no-evolution case, zero elapsed time or all physical inputs zero.

    The solution is the initial vector itself, so no quadrature, eigensolve
    or SELECT is planned. A known vector and its norm are answered from the
    input without data collection. A classical observable of an explicit
    vector uses one recorded classical computation. Samples, quantum
    observables and compact states use the initial-state PREP followed by
    the requested amplitude, exact scalar or sampled readout. A compact zero state has no normalized PREP, so a requested physical
    zero array is formed once and unit outputs are undefined. With an
    ``accuracy`` request, ``shots`` must be its count
    (``initial_accuracy_shots``), the readout uses the grouping that count
    was computed from, and the Plan records the request.
    """
    readout = None
    if accuracy is not None:
        selected,readout = _initial_accuracy(method,problem,output=output,accuracy=accuracy)
        if shots!=selected:
            raise ValueError("actual shots differ from the accuracy-selected allocation of the initial-state readout")
    state = problem.initial_state
    scale = state.preparation.physical_scale
    if isinstance(output,Samples) and scale.mantissa==0:
        raise ValueError('normalized samples are undefined for a zero initial condition')
    rec = LCHSReconstruction(elapsed_time=problem.elapsed_time,dimension=problem.dimension,encoded_dimension=problem.dimension,
        mode='zero' if zero else 'initial',has_source=problem.source is not None,initial_scale=scale,
        source_scale=None if problem.source is None else problem.source.preparation.physical_scale,
        selected_backend='initial_condition',selected_select='no_evolution')
    vector=isinstance(output,(Solution,StateVector))
    observable=isinstance(output,(NormalizedExpectation,QuadraticForm))
    if scale.mantissa==0:
        # A compact zero has no normalized PREP. Materialize its physical
        # vector only when that actual array output was requested.
        if vector and not (isinstance(output,StateVector) and output.normalization=='unit') and state.reference.representation!='vector':
            return _plan_initial_host(method,problem,rec,output=output,execution=execution,shots=shots,rng=rng,
                kind='initial_zero_vector')
        acquire=False
    elif observable and execution=='classical' and state.reference.representation=='vector':
        return _plan_initial_host(method,problem,rec,output=output,execution=execution,shots=shots,rng=rng,
            kind='initial_observable')
    else:
        acquire=isinstance(output,Samples) or observable or (state.reference.representation!='vector' and not isinstance(output,NormSquared))
    if acquire:
        if execution != 'quantum':
            from nwqlib.algorithms.protocol import ApplicabilityError
            raise ApplicabilityError('classical initial-condition output needs an explicit vector; select quantum execution to acquire a prepared state')
        return _initial_acquisition(method,problem,rec,output=output,shots=shots,rng=rng,accuracy=accuracy,
            readout=readout)
    construction = SelectedConstruction(program=Program(root='initial',definitions=(Definition(id='initial',node=Sequence()),)),selections=())
    plan = Plan(problem=problem,method=method,output=output,execution=execution,shots=shots,randomness=rng.snapshot(),
        selection_accuracy=accuracy,construction=construction,experiments=(),reconstruction=rec,error_model=error_model(problem,output,construction,shots=None),
        assumptions=('initial-condition identity; no evolution or circuit acquisition',))
    return plan._bind()


def _initial_acquisition(method,problem,rec,*,output,shots,rng,accuracy=None,readout=None):
    """Plan readout of the prepared initial state, with recovery by its physical norm.

    ``readout`` is the accuracy pass's grouping from ``_initial_accuracy``,
    or None to group here.
    """
    from nwqlib.blocks import select_preparation
    from nwqlib.ir import BlockCall, PortMap
    from nwqlib.problems.inputs import compose_recovery
    from .quantum import finish_quantum_plan, observable_terms, select_vector_preparation
    state = problem.initial_state
    q = max(1,(problem.dimension-1).bit_length())
    if state.reference.representation=='vector':
        from .selection import _pad_vector
        target = _pad_vector(state._direction,1<<q)
        block = select_vector_preparation('initial_prep',target,method=method)
    else:
        block = select_preparation('initial_prep',state,per_bit=True)
    coordinates = tuple(range(q))
    terms = observable_terms(problem,output,max_bytes=method.max_bytes) if readout is None else readout[0]
    rec = rec.revise(encoded_dimension=1<<q,system_bits=coordinates,recovery=compose_recovery(state.preparation.physical_scale),
        terms=terms,selected_backend='initial_preparation_readout')
    definition = Definition(id='initial_prep',node=BlockCall(signature='initial_prep',
        ports=tuple(PortMap(port=f'system_{j}',wire=f'bit_{j}') for j in range(q))))
    return finish_quantum_plan(method,problem,rec,output=output,shots=shots,rng=rng,blocks=[block],
        definitions=[definition],calls=['initial_prep'],selection_accuracy=accuracy,
        readout=None if readout is None else readout[1:])


def analyze_initial(plan,data):
    """Interpret a no-evolution Plan from its readout data or its input.

    Without observation chunks, the requested scalar comes from the input's
    physical scale, and the algorithmic_approximation and sampling facts are
    exact zero because no approximation or sampling took place.
    """
    if data.observations.chunks:
        from .analysis import _chunks, analyze_quantum
        chunks=_chunks(plan,data)
        if plan.construction.kernels:
            return analyze_classical(plan,data,chunks)
        return analyze_quantum(plan,data,chunks)
    state,output = plan.problem.initial_state,plan.output
    scale = state.preparation.physical_scale
    norm = scale.squared_as_float()
    numerator = None
    frame = None
    unavailable = None
    if isinstance(output,(NormalizedExpectation,QuadraticForm)):
        frame = 'unit' if isinstance(output,NormalizedExpectation) else 'physical'
        if scale.mantissa==0:
            numerator = 0. if frame=='physical' else None
        else:
            raise ValueError('a nonzero initial observable requires its selected acquisition')
    scalar = isinstance(output,(NormSquared,NormalizedExpectation,QuadraticForm))
    value,unavailable = physical_scalar(output.kind,norm_squared=norm,scale=scale,numerator=numerator,
        numerator_frame=frame or 'physical') if scalar else (None,None)
    if isinstance(output,StateVector) and output.normalization=='unit' and scale.mantissa==0:
        unavailable = 'unit vector is undefined for a zero physical vector'
    return LCHSAnalysis(**result_fields(plan,data),value=value,unavailable=unavailable,norm_squared=norm,physical_scale=scale,
        numerator=numerator,numerator_frame=frame,facts=(fact('algorithmic_approximation',plan.error_model.frame,0.),
            *exact_readout_sampling(plan,data.observations, available=unavailable is None,
                                    random_draws=False)))


def _initial_kernel(method,problem,output,kind):
    """Declare the work of the initial output from input metadata, without evaluating it.

    ``kind`` is ``initial_observable`` or ``initial_zero_vector``. For
    ``initial_zero_vector``, ``plan_initial`` has checked that the initial
    state's physical scale has zero mantissa, its representation is not
    ``vector``, and the output is ``Solution`` or
    ``StateVector(normalization="physical")``.
    """
    state=problem.initial_state
    dimension=problem.dimension
    outputs=()
    if kind=='initial_observable':
        # Fails early when the vector data is missing. The call returns the
        # existing immutable array without a copy.
        state.physical_vector()
        # The allowance includes the exceptional scaled operator copy, which
        # ordinary observable scales do not make.
        from nwqlib.operators.inputs import _scaled_observable_requirements
        workspace,products=_scaled_observable_requirements(output.observable)
        # Norm/subnormal refinement and the original binary vector frame.
        work=products+8*dimension+2
        workspace+=48*dimension
        inputs=(state.reference,output.observable.reference)
        labels=('norm_squared','numerator')
        frames=('physical','unit' if isinstance(output,NormalizedExpectation) else 'physical')
        dependencies=('numpy','scipy') if output.observable.reference.representation in ('csr','csc') else ('numpy',)
    else:
        work,workspace=dimension,32*dimension
        inputs,labels,frames,dependencies=(state.reference,),('norm_squared',),('physical',),('numpy',)
        outputs=(ArrayOutput(name='solution' if isinstance(output,Solution) else 'state_vector',kind='vector',
            basis=problem.basis,frame='physical',global_phase='physical' if isinstance(output,Solution) else output.global_phase),)
    if exceeds(work,method.max_select_work):
        raise ResourceLimitError(f'initial output computation exceeds max_select_work: it needs {work} work units, '
                                 f'max_select_work={method.max_select_work}')
    _check_bytes(workspace,method.max_bytes,'initial output arrays')
    receipt = _initial_application(kind,dimension,work)
    return SelectedKernel(name=kind,implementation=METHOD,inputs=inputs,scalars=labels,scalar_frames=frames,
        outputs=outputs,construction_work=0,invocation_work=work,dependencies=dependencies,
        application_bytes=_json_bound((receipt,),method.max_bytes),
        resource_laws=(ResourceLaw(metric='classical_work',basis='selected_logical',value=work,
            interpretation='upper_bound',evidence=Evidence(kind='proved_relation',source=METHOD),
            assumptions=('actual matrix-vector products and vector scans, or zero-array entries; CPU/RSS unknown',)),),
        workspace=(Workspace(location='host',purpose='workspace',bytes=workspace,source=METHOD),
            Workspace(location='host',purpose='workspace',bytes=None,source=METHOD)))


def _initial_application(kind,dimension,work):
    """Return the one record of a no-evolution classical routine, with its dimension and declared work.

    It is fixed at planning, so the routine declares its bytes among the
    bytes that the Run sets aside for outputs.
    """
    return KernelApplication(name=kind,implementation=METHOD,
        arguments=(Binding(parameter='dimension',value=dimension),Binding(parameter='size_units',value=work)))


def _plan_initial_host(method,problem,rec,*,output,execution,shots,rng,kind):
    """Plan one classical computation for a no-evolution output of the given kind.

    kind is ``initial_observable`` (an observable of the supplied vector) or
    ``initial_zero_vector`` (a requested physical zero array).
    """
    kernel=_initial_kernel(method,problem,output,kind)
    rec=rec.revise(selected_backend=kind,selected_select='no_evolution',
        classical_work=(('size_units',kernel.invocation_work),))
    program=Program(root=kind,definitions=(Definition(id=kind,node=ClassicalStage(implementation=METHOD,boundary='host',kernel=kind)),))
    construction=SelectedConstruction(program=program,selections=(),kernels=(kernel,))
    chosen=Plan(problem=problem,method=method,output=output,execution=execution,shots=shots,randomness=rng.snapshot(),
        construction=construction,experiments=(Experiment(name='initial_output',setting='initial_output',
            observation=ObservationSpec(kind='host_scalars',labels=kernel.scalars)),),reconstruction=rec,
        error_model=error_model(problem,output,construction),
        assumptions=('initial-condition identity; one actual host output computation, no evolution or reference',))
    return chosen._bind(blocks=(bind_host(chosen,None),))


def _execute_initial_output(plan,kernel):
    """Run the declared no-evolution classical routine and return its KernelOutput.

    Because u(T) = u(0), the physical norm squared comes directly from the
    input scale of u(0). ``initial_observable`` adds the requested
    observable moment of the supplied vector in the declared frame.
    ``initial_zero_vector`` returns the zero array of the original dimension.
    The recorded application states the dimension and the declared work.
    """
    state,output=plan.problem.initial_state,plan.output
    scale=state.preparation.physical_scale
    norm=scale.squared_as_float()
    values=[ScalarValue(label='norm_squared',value=norm,
        unavailable=None if norm is not None else 'physical norm squared is not representable in binary64')]
    arrays=()
    if kernel.name=='initial_observable':
        _,_,statistics=physical_vector_statistics(state.physical_vector(),observable=output.observable,
            numerator_frame=kernel.scalar_frames[-1])
        # The ingested state supplies the norm and scale. Only the requested
        # observable moment comes from this invocation's framed reduction.
        values.append(statistics[-1])
    else:
        arrays=((kernel.outputs[0].name,np.zeros(plan.problem.dimension,dtype=complex)),)
    application=_initial_application(kernel.name,plan.problem.dimension,kernel.invocation_work)
    return KernelOutput(plan_id=plan.content_id,selected_kernel_id=kernel.content_id,scalars=tuple(values),
        physical_scale=scale,arrays=arrays,applications=(application,))


def plan_classical(method,problem,data,*,output,rng):
    """Declare the bounded finite LCHS/Duhamel classical action and requested physical outputs.

    Classical execution evaluates the same planned finite sum that the
    quantum route would, not an exact reference. Dense nodes form one
    Hermitian eigensystem per node and reuse it for every application
    (time_independent_terms.spectral_lchs_sum). Product-formula nodes use the
    Pauli actions chosen once by host_pf.select_actions. The whole repeated
    work and workspace are checked against the limits before the classical
    routine is declared, and the routine input includes selected_identity
    (the content hash of the planned data), so a saved classical Plan is tied
    to these exact numbers. The Plan's kernel, k-quadrature and product-formula facts
    are the application sums that execution later records, computed from
    the same planned records (_planned_applications) without a classical action.
    Unlike a quantum Plan, it has no preparation or QSP stages.
    """
    from .inhomogeneous_theory import duhamel_quadrature
    source_scale = None if problem.source is None else problem.source.preparation.physical_scale
    source_nodes = source_weights = ()
    if source_scale is not None and source_scale.mantissa!=0:
        # The tridiagonal Legendre rule uses linear arrays and quadratic work.
        _check_bytes(128*method.duhamel_nodes,method.max_bytes,'Duhamel quadrature')
        if exceeds(method.duhamel_nodes**2,method.max_quadrature_work):
            raise ResourceLimitError(
                f'Duhamel quadrature exceeds max_quadrature_work: it needs {method.duhamel_nodes**2} work units '
                f'(duhamel_nodes**2), LCHS.max_quadrature_work={method.max_quadrature_work}. '
                f'Raise LCHS.max_quadrature_work to at least {method.duhamel_nodes**2}.')
        source_nodes,source_weights = duhamel_quadrature(problem.elapsed_time,method.duhamel_nodes)
    rec = LCHSReconstruction(elapsed_time=problem.elapsed_time,dimension=problem.dimension,encoded_dimension=data.generator.encoded_dimension,
        has_source=problem.source is not None,initial_scale=problem.initial_state.preparation.physical_scale,source_scale=source_scale,
        coefficient_l1_norm=data.coefficient_plan.coefficient_l1_norm,physical_branches=len(data.coefficient_plan.coefficients),
        padded_branches=1<<(len(data.coefficient_plan.coefficients)-1).bit_length(),
        selected_backend=data.backend,selected_select='finite_classical_quadrature',
        psd_premise='numerical' if data.quadrature.psd_premise_satisfied else 'unavailable',
        psd_shift=data.quadrature.conversion['psd_shift'],l_norm=data.quadrature.l_norm,
        source_nodes=tuple(map(float,source_nodes)),source_weights=tuple(map(float,source_weights)),
        kernel_approximation_bound=data.quadrature.coefficient_plan.quadrature.approximate_lchs_error_bound,
        quadrature_bound=data.quadrature.coefficient_plan.quadrature.quadrature_error_bound)
    observable = isinstance(output,(NormalizedExpectation,QuadraticForm))
    labels = ('norm_squared','numerator') if observable else ('norm_squared',)
    frames = ('physical','unit' if isinstance(output,NormalizedExpectation) else 'physical') if observable else ('physical',)
    outputs = ()
    if isinstance(output,(Solution,StateVector)):
        outputs = (ArrayOutput(name='solution' if isinstance(output,Solution) else 'state_vector',kind='vector',basis=problem.basis,
            frame='physical' if isinstance(output,Solution) else output.normalization,
            global_phase='physical' if isinstance(output,Solution) else output.global_phase),)
    # Count repeated dense-kernel work across all coefficient and source nodes
    # before admitting the host invocation, not only the size of one matrix.
    if data.backend != 'dense_exact':
        from .host_pf import select_actions
        from .parameters import freeze_selected
        actions,counts,workspace = select_actions(data,elapsed=problem.elapsed_time,
            source_nodes=source_nodes,source_weights=source_weights,has_initial=rec.initial_scale.mantissa!=0)
        data = replace(data,host_actions=freeze_selected(actions,max_bytes=method.max_bytes))
    else:
        # Dense host workspace: the live L and H (32*D**2 bytes) and eight
        # complex128 D-vectors, plus the phase bytes of the streamed spectral
        # sum (_spectral_host_requirements).
        starts = ((0.,) if rec.initial_scale.mantissa!=0 else ())+tuple(map(float,source_nodes))
        counts,phase_bytes = _classical_work(data,problem.elapsed_time,starts)
        workspace = 32*data.generator.encoded_dimension**2+128*data.generator.encoded_dimension+phase_bytes
    work = counts['size_units']
    if observable:
        # The allowance includes the exceptional scaled operator copy, which
        # ordinary observable scales do not make.
        from nwqlib.operators.inputs import _scaled_observable_requirements
        observable_bytes,observable_work = _scaled_observable_requirements(output.observable)
        work += observable_work
        counts['size_units'] = work
        counts['observable_actions'] = 1
        workspace += observable_bytes
    rec = rec.revise(classical_work=tuple(counts.items()))
    if exceeds(work,method.max_select_work):
        raise ResourceLimitError(f'selected classical LCHS dense-kernel work exceeds max_select_work: it needs {work} '
                                 f'work units, max_select_work={method.max_select_work}')
    _check_bytes(workspace,method.max_bytes,'classical LCHS arrays')
    # Every component input and application receipt is selected by now. The
    # Plan publishes the same application sums that execution records, and
    # the kernel declares the receipts' JSON size bound, which the Run
    # reserves with the outputs before the invocation runs.
    receipts = tuple(_application(method,problem,rec,index,planned)
        for index,planned in enumerate(_planned_applications(method,problem,rec,data)))
    components = _summed_components(rec.selected_backend,problem,[receipt.facts for receipt in receipts])+_duhamel_component(problem,rec)
    from .parameters import selected_identity
    selection = InputRef(identity=selected_identity(data,problem,method),representation='selected_lchs_parameters',source=METHOD)
    kernel = SelectedKernel(name='lchs',implementation=METHOD,
        inputs=tuple({state.reference.identity: state.reference
            for state in (problem.A,problem.initial_state,problem.source) if state is not None}.values())+(selection,),
        scalars=labels,scalar_frames=frames,outputs=outputs,construction_work=counts.get('selection_work',0),
        invocation_work=work-counts.get('selection_work',0),dependencies=('numpy','scipy'),
        application_bytes=_json_bound(receipts,method.max_bytes),
        resource_laws=(ResourceLaw(metric='classical_work',basis='selected_logical',value=work-counts.get('selection_work',0),interpretation='upper_bound',
            evidence=Evidence(kind='proved_relation',source=METHOD),assumptions=('selected vector/rotation/dense-kernel size proxy; CPU and opaque library workspaces are not bounded',)),),
        workspace=(Workspace(location='host',purpose='workspace',bytes=workspace,source=METHOD),
                   Workspace(location='host',purpose='workspace',bytes=None,source=METHOD)))
    program = Program(root='lchs',definitions=(Definition(id='lchs',node=ClassicalStage(implementation=METHOD,boundary='host',kernel='lchs')),))
    construction = SelectedConstruction(program=program,selections=(),kernels=(kernel,))
    plan = Plan(problem=problem,method=method,output=output,execution='classical',shots=None,randomness=rng.snapshot(),construction=construction,
        experiments=(Experiment(name='solution',setting='solution',observation=ObservationSpec(kind='host_scalars',labels=labels)),),
        reconstruction=rec,error_model=error_model(problem,output,construction,components),facts=components)
    return plan._bind(blocks=(bind_host(plan,data),),native_data=data,coefficient_plan=data.coefficient_plan if problem.source is None else None)


def _classical_work(data,elapsed,starts):
    """Size formula of the classical dense-exact spectral sum, evaluated node by node.

    starts holds the start time s of each application, 0 for the initial
    state and the Duhamel node for a source application, each applied over
    its elapsed time T - s. time_independent_terms.spectral_lchs_sum forms
    one Hermitian eigensystem per k node (one for an exactly zero L, none for
    identity actions), projects each of the r distinct input vectors once per
    node and makes one final eigenvector action per node. Its work and phase
    bytes are _spectral_host_requirements. 4*D covers the final vector scans.

    Returns:
        The counts recorded in the reconstruction, whose size_units is the
        work, and the phase bytes of the sum beyond its inputs in memory.
    """
    from .time_independent_terms import _spectral_host_requirements
    dimension,nodes = data.generator.encoded_dimension,data.quadrature.k_nodes
    identity = data.generator.zero_evolution or not any(elapsed-start for start in starts)
    eigensystems = 0 if identity else (1 if not np.any(data.dense_inputs().l_part) else len(nodes))
    # The initial and the source vector are the distinct inputs.
    inputs = len({start==0. for start in starts}) if data.source_state is not None else 1
    work,phase_bytes = _spectral_host_requirements(dimension,nodes=len(nodes),applications=len(starts),
        inputs=inputs,eigensystems=eigensystems)
    matvecs = 0 if identity else len(nodes)*(inputs+1)
    return dict(dimension=dimension,operator_applications=len(starts),evolution_calls=len(starts)*len(nodes),
        dense_expm_calls=0,eigh_calls=eigensystems,matvecs=matvecs,branch_matrix_products=0,
        size_units=work+4*dimension),phase_bytes


def bind_host(plan,data):
    """Attach the Plan's single classical routine to its executor.

    A no-evolution Plan runs its declared initial-output routine. Otherwise the
    executor evaluates the planned finite LCHS sum from data.
    """
    kernel, = plan.construction.kernels
    if plan.reconstruction.mode in ('initial','zero'):
        return BoundKernel._bind(plan,kernel,lambda:_execute_initial_output(plan,kernel))
    return BoundKernel._bind(plan,kernel,lambda:_execute(plan,kernel,data))


class _HostApplication(NamedTuple):
    """One application of the planned finite propagator in classical evaluation.

    Attributes:
        start: Time at which the input enters, 0 for the initial state.
        weight: Signed Duhamel quadrature weight, 1 for the initial state.
        source: Whether the input is the constant source b.
        norm: Physical input norm ||u0|| or ||b||, None when it is not
            representable in binary64.
        raw: Quadrature record holding the operator-level bounds that this
            application's facts weight by |weight|*norm and exp(shift*elapsed).
            For a product formula it also holds the per-node step counts and
            the coefficient-weighted synthesis bound.
    """

    start: float
    weight: float
    source: bool
    norm: float | None
    raw: dict


def _planned_applications(method,problem,rec,data):
    """Yield the planned classical applications in execution order, without evolving anything.

    The initial state comes first when it is nonzero, then one application
    per Duhamel node, the order of host_pf.select_actions and
    selected_grid._specifications. Every record comes from planning, namely
    the kernel-quadrature bounds and PSD shift in lchs_quadrature_summary
    and, for a product formula, each node's saved step record, summed by
    _trotter_budget_quadrature_terms. Planning reports its component facts
    from these, and execution records the same ones. Yielding one
    application at a time keeps one set of node records in memory.
    """
    from .time_independent_terms import lchs_quadrature_summary, _trotter_budget_quadrature_terms, _trotter_pruning_bound
    elapsed = problem.elapsed_time
    norms = (rec.initial_scale.as_float(),None if rec.source_scale is None else rec.source_scale.as_float())
    if data.host_actions is not None:
        raw_base = lchs_quadrature_summary(data.quadrature,method=data.method,he_backend=rec.selected_backend,
            final_time=elapsed)
        for action in data.host_actions["applications"]:
            raw = dict(raw_base)
            records = [position["record"] for position in action["positions"]]
            raw.update(_trotter_budget_quadrature_terms(records,coefficients=data.quadrature.coefficients,method=data.method))
            if rec.selected_backend=='trotter':
                raw['trotter_pruning_error_bound'] = _trotter_pruning_bound([record.pruned_l1_mass for record in records],
                    coefficients=data.quadrature.coefficients,elapsed_time=elapsed-action['start'])
            yield _HostApplication(action['start'],action['weight'],action['source'],norms[int(action['source'])],raw)
        return
    # The shared quadrature record, without any node evolution.
    raw = lchs_quadrature_summary(data.quadrature,method=data.method,he_backend='dense_exact',
        final_time=elapsed)
    if data.source_state is None:
        yield _HostApplication(0.,1.,False,norms[0],raw)
        return
    if rec.initial_scale.mantissa!=0:
        yield _HostApplication(0.,1.,False,norms[0],raw)
    for node,weight in zip(rec.source_nodes,rec.source_weights,strict=True):
        yield _HostApplication(float(node),float(weight),True,norms[1],raw)


def _component_names(backend):
    """Return the application-weighted component stages of the resolved backend (`LCHSReconstruction.selected_backend`).

    A fixed step count also reports its known trotter_pruning part. The
    budgeted bound already holds it in trotter_synthesis.
    """
    return (('kernel_approximation','k_quadrature')+(('trotter_synthesis',) if backend!='dense_exact' else ())
            +(('trotter_pruning',) if backend=='trotter' else ()))


def _application_facts(method,problem,rec,planned):
    """Return the physical component facts of one classical application.

    application_stage_bounds multiplies each recorded operator-level bound by
    the input weight |w|*||u|| and the PSD recovery exp(shift*elapsed). |w|
    and ||u|| are passed separately, so their product is composed with the
    other factors before the one binary64 conversion of each stage, even
    when the product alone underflows. A stage without a usable value is
    unknown with its stage reason, for example
    missing_stage:trotter_synthesis for a fixed step count.
    """
    from .solution_error_budget import _build_lchs_application_record,application_stage_bounds,pruning_stage
    from .time_independent_terms import _unusable_kernel_stage_names
    names = _component_names(rec.selected_backend)
    frame = Solution().frame(problem)
    raw = planned.raw
    if planned.norm is None:
        return tuple(fact(name,frame,reason='physical application scale is not representable') for name in names)
    record = _build_lchs_application_record(raw,final_time=problem.elapsed_time,start_time=planned.start,
        weight=abs(planned.weight),input_norm=planned.norm,backend=rec.selected_backend,
        synthesis_error_bound=raw.get('trotter_synthesis_error_bound'))
    values = application_stage_bounds(raw,applications=(record,),backend=rec.selected_backend,
        psd_premise_satisfied=rec.psd_premise=='numerical',unusable_stages=_unusable_kernel_stage_names(raw))
    if 'trotter_pruning' in names:
        values['trotter_pruning'] = pruning_stage((record,),(raw['trotter_pruning_error_bound'],),
            psd_premise_satisfied=rec.psd_premise=='numerical')
    return tuple(fact(name,frame,values[name][0],reason=values[name][1] or 'unavailable component') for name in names)


def _summed_components(backend,problem,application_facts):
    """Sum each component over all applications.

    plan_classical passes the facts of the planned applications, and
    analyze_classical passes those of the evaluated ones, so both records use
    one rule. A component is concrete only when every application reports a concrete
    value for it. Otherwise it is unknown with the first unknown
    application's reason, since a missing term is not zero.
    """
    frame = Solution().frame(problem)
    components = []
    for name in _component_names(backend):
        facts = [item for application in application_facts for item in application if item.fact.quantity==name]
        missing = next((item.fact.reason for item in facts if not isinstance(item.fact.value,Float64)),None)
        if len(facts)!=len(application_facts):
            missing = 'an application did not report this component'
        components.append(fact(name,frame,reason=missing) if missing is not None
                          else fact(name,frame,fsum(item.fact.value.value for item in facts)))
    return tuple(components)


def _duhamel_component(problem,rec):
    """Return the Duhamel-quadrature fact of a constant-source Plan, or nothing.

    A zero source contributes nothing, so the stage is exactly zero. For a
    nonzero source the Gauss-Legendre remainder needs spectral norms of A,
    which only an explicit LCHSRefinement(components=("duhamel",)) evaluates.
    The stage stays unknown with the same reason as the quantum route.
    """
    if problem.source is None:
        return ()
    frame = Solution().frame(problem)
    if rec.source_scale.mantissa==0:
        return (fact('duhamel_quadrature',frame,0.),)
    return (fact('duhamel_quadrature',frame,reason='missing_stage:duhamel_quadrature'),)


def _application(method,problem,rec,index,planned):
    """Return the record of one classical application, with its schedule and component facts.

    The arguments (start and elapsed time, source role, weight and recovery
    scale) are the schedule that selected_grid checks against the Plan. The
    weight |w|*||u|| (``solution_error_budget.application_weight``) is
    composed from the Plan's input PhysicalScale and bound only when binary64
    represents it, so a positive weight is never recorded as zero; the
    application, its schedule and its facts are kept either way. The
    per-node step records and routes are in the Plan's classical actions,
    beside the saved node table from which rotations are formed at
    application time. Execution applies them there, and selected_grid and
    refinement read the step counts there, so the record does not grow with
    the k-node count. Planning builds the same records to
    declare their bytes (SelectedKernel.application_bytes).
    """
    raw,start = planned.raw,planned.start
    facts = _application_facts(method,problem,rec,planned)
    arguments = (Binding(parameter='start_time',value=Float64(value=start)),
                 Binding(parameter='elapsed_time',value=Float64(value=problem.elapsed_time-start)),
                 Binding(parameter='source_application',value=int(planned.source)))
    # A recovery exp(shift*elapsed) beyond binary64 has no Float64 value and
    # is omitted, like an unrepresentable weight.
    recovery = psd_recovery(raw['psd_shift'],problem.elapsed_time-start)
    if recovery is not None:
        arguments += (Binding(parameter='recovery_scale',value=Float64(value=recovery)),)
    weight = application_weight(planned.weight,rec.source_scale if planned.source else rec.initial_scale)
    if weight is not None:
        arguments += (Binding(parameter='weight',value=Float64(value=weight)),)
    return KernelApplication(name=f'application_{index}',implementation=METHOD,arguments=arguments,facts=facts)


def _carried_recovery(recovery,shift,elapsed):
    """Compose into recovery the power of two 2**e that the classical arrays omit.

    The arrays hold each PSD recovery exp(shift*elapsed_a) divided by 2**e,
    with e = psd_recovery_exponent(shift, elapsed), which is zero while
    exp(shift*elapsed) is representable. recovery is the initial-state norm
    (homogeneous) or None (constant source), and comes back unchanged when
    e is zero. A carried 2**e keeps a representable physical solution
    available when the growth factor alone overflows.
    """
    growth = psd_recovery_scale(psd_recovery_exponent(shift,elapsed))
    if growth is None:
        return recovery
    return growth if recovery is None else compose_recovery(recovery,growth)


def _evolve(plan,data):
    """Evaluate the planned finite LCHS/Duhamel sum on the padded classical vector.

    Returns the evolved unit initial direction (homogeneous) or the physical
    vector (constant source), the recovery still to apply, and one
    KernelApplication per physical application. The recovery is the initial
    norm (homogeneous) or None (constant source), composed with any carried
    power of two 2**e of the PSD recovery, which with a constant source is
    2**e alone (_carried_recovery).
    """
    if data.host_actions is not None:
        return _evolve_pauli_actions(plan,data)
    # Planning selects Pauli actions for every product-formula backend. The
    # remaining host path applies the dense exact node evolutions to vectors
    # from one Hermitian eigensystem per node (spectral_lchs_sum).
    from .time_independent_terms import spectral_lchs_sum
    elapsed = plan.problem.elapsed_time
    shift = plan.reconstruction.psd_shift
    exponent = psd_recovery_exponent(shift,elapsed)
    quad = data.quadrature
    planned_applications = _planned_applications(plan.method,plan.problem,plan.reconstruction,data)
    if data.source_state is None:
        planned, = planned_applications
        application = _application(plan.method,plan.problem,plan.reconstruction,0,planned)
        recovery = _carried_recovery(plan.reconstruction.initial_scale,shift,elapsed)
        scale = psd_recovery_part(shift,elapsed,exponent) if shift > 0 else 1.
        solution = spectral_lchs_sum(data.dense.l_part,data.dense.h_part,quad.k_nodes,quad.coefficients,
            ((elapsed,scale,data.dense.initial_direction),))
        return solution,recovery,(application,)
    specifications,applications = [],[]
    for index,planned in enumerate(planned_applications):
        if planned.norm is None:
            raise ValueError('constant-source classical LCHS needs representable application norms')
        duration = elapsed-planned.start
        specifications.append((duration,planned.weight*psd_recovery_part(shift,duration,exponent),
            data.dense.source if planned.source else data.dense.initial))
        applications.append(_application(plan.method,plan.problem,plan.reconstruction,index,planned))
    solution = spectral_lchs_sum(data.dense.l_part,data.dense.h_part,quad.k_nodes,quad.coefficients,tuple(specifications))
    return solution,_carried_recovery(None,shift,elapsed),tuple(applications)


def _evolve_pauli_actions(plan,data):
    """Apply each planned node action in turn and keep its source-time recovery.

    Each application's rotations are formed from the saved node table at
    its elapsed time, one position at a time (host_pf.application_actions).
    """
    from .host_pf import application_actions, apply_node
    elapsed = plan.problem.elapsed_time
    shift = plan.reconstruction.psd_shift
    exponent = psd_recovery_exponent(shift,elapsed)
    planned_applications = _planned_applications(plan.method,plan.problem,plan.reconstruction,data)
    solution = np.zeros(data.generator.encoded_dimension,dtype=complex)
    applications = []
    table = data.host_actions['nodes']
    for index,(action,planned) in enumerate(zip(data.host_actions['applications'],planned_applications,strict=True)):
        if data.source_state is None:
            vector = data.dense.initial_direction
        else:
            vector = data.dense.source if planned.source else data.dense.initial
            if planned.norm is None:
                raise ValueError('constant-source classical LCHS needs representable application norms')
        branch = np.zeros_like(solution)
        for coefficient,(_,sequence,phase,steps,route) in zip(data.quadrature.coefficients,
                application_actions(table,action,elapsed=elapsed,
                                    order=data.method.ham_evo.order),strict=True):
            branch += coefficient*apply_node(sequence,phase,steps,route,vector)
        branch *= psd_recovery_part(shift,elapsed-action['start'],exponent)
        solution += action['weight']*branch
        applications.append(_application(plan.method,plan.problem,plan.reconstruction,index,planned))
    recovery = _carried_recovery(plan.reconstruction.initial_scale if data.source_state is None else None,shift,elapsed)
    return solution,recovery,tuple(applications)


def _execute(plan,kernel,data):
    """Run the declared classical routine and return only the requested outputs.

    The padded vector is cut to the original coordinates before any statistic
    is formed, so dummy coordinates never enter a norm or observable.
    """
    solution,recovery,applications = _evolve(plan,data)
    solution = solution[:plan.problem.dimension]
    observable = plan.output.observable if isinstance(plan.output,(NormalizedExpectation,QuadraticForm)) else None
    scale,direction,statistics = physical_vector_statistics(solution,observable=observable,
        numerator_frame=kernel.scalar_frames[-1] if observable is not None else 'physical',
        need_direction=any(output.frame=='unit' for output in kernel.outputs),recovery=recovery)
    arrays,unavailable = [],[]
    for output in kernel.outputs:
        array = direction if output.frame=='unit' else recovery.apply_vector(solution) if recovery is not None else solution
        if array is None:
            unavailable.append(UnavailableOutput(output=output,reason='requested vector is undefined or unrepresentable in its selected normalization'))
        else:
            arrays.append((output.name,np.asarray(array,dtype=complex)))
    return KernelOutput(plan_id=plan.content_id,selected_kernel_id=kernel.content_id,scalars=statistics,
        physical_scale=scale,arrays=tuple(arrays),applications=applications,unavailable=tuple(unavailable))


def analyze_classical(plan,data,chunks):
    """Interpret one classical evaluation and sum its per-application component facts.

    Each listed component is the sum of the evaluated applications' own
    facts (_summed_components, the rule planning used), and is unknown unless
    every application supplied a concrete value. The Duhamel component does
    not depend on the evaluation, so the planned fact is kept: exact zero
    for a zero source and otherwise unknown until explicit refinement.
    """
    chunk, = chunks.values()
    values = {entry.label:entry for entry in chunk.values}
    norm = values['norm_squared'].value
    numerator = values.get('numerator')
    scalar = isinstance(plan.output,(NormSquared,NormalizedExpectation,QuadraticForm))
    value,unavailable = physical_scalar(plan.output.kind,norm_squared=norm,scale=chunk.physical_scale,
        numerator=None if numerator is None else numerator.value,numerator_frame='physical' if numerator is None else numerator.frame) if scalar else (None,None)
    if not scalar and chunk.unavailable:
        # A requested vector that is unrepresentable in its frame, as in analyze_quantum.
        unavailable = chunk.unavailable[0].reason
    listed = tuple(term for term in plan.error_model.terms if term.role=='listed_only')
    summed = {}
    if listed:
        summed = {item.fact.quantity:item for item in _summed_components(plan.reconstruction.selected_backend,plan.problem,
            [application.facts for application in chunk.applications])}
    components = []
    for term in listed:
        if term.name!='duhamel_quadrature' and term.name not in summed:
            raise ValueError(f'classical LCHS Plan lists component {term.name!r} that its applications do not report')
        components.append(term.fact if term.name=='duhamel_quadrature' else summed[term.name])
    from .analysis import adds_to_total
    from .solution_error_budget import propagate_physical_error
    bound = propagate_physical_error(plan.output,(item.fact.value.value if isinstance(item.fact.value,Float64) else None
        for item in components if adds_to_total(item.fact.quantity)),
        radius=chunk.physical_scale.as_float(),observable_norm=None)
    facts = tuple(components)+(fact('algorithmic_approximation',plan.error_model.frame,bound),
        *exact_readout_sampling(plan,data.observations, available=unavailable is None,
                                random_draws=False))
    return LCHSAnalysis(**result_fields(plan,data),value=value,unavailable=unavailable,norm_squared=norm,
        numerator=None if numerator is None else numerator.value,numerator_frame=None if numerator is None else numerator.frame,
        physical_scale=chunk.physical_scale,artifact=chunk.artifacts[0] if chunk.artifacts else None,
        applications=chunk.applications,facts=facts)
