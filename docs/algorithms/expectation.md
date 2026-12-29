# Finite Pauli expectation

Use `ExpectationMethod` to evaluate a Hermitian observable $O$ in a state $\psi$. Choose the output by asking whether doubling the state amplitudes should change the answer. The normalized expectation stays the same. The quadratic form is multiplied by four.

[Plan shots](#budget-the-measurements) · [Reuse counts](#reanalyze-one-set-of-counts) · <span class="section-links"><a id="expectation-and-quadratic-form"></a><a id="inputs"></a><a id="readout"></a><a id="measurement-groups"></a><a id="reading-the-result"></a><a id="selecting-measured-inference"></a><a id="selecting-absolute-sampling-accuracy"></a><a id="derivation-from-hoeffdings-inequality"></a><a id="radius-after-measurement"></a><a id="reused-sampling-streams-and-identity-only-observables"></a><a id="what-the-statistical-fields-mean"></a><a id="fixed-time-and-anytime-intervals"></a><a id="accumulated-and-imported-data"></a><a id="provider-estimates"></a><a id="saved-data-reanalysis-and-numerical-scope"></a><a id="limits"></a><a id="numerical-scope-and-planning-limits"></a><a id="source-and-code-map"></a><a id="references"></a></span>[Full expectation guide](expectation_guide.md) · [API](../api/algorithms/expectation.md)

## Evaluate both quantities

Run this example locally with [Aer](../quickstart.md#install). Replace the state and observable together so their dimensions match.

```python
from nwqlib import Expectation, QuadraticForm, solve
from nwqlib.algorithms import ExpectationMethod

problem = Expectation(state=[2., 2.], observable=[[2., 0.], [0., 0.]])
method = ExpectationMethod()
normalized = solve(problem, method=method)
physical = solve(problem, method=method,
                 output=QuadraticForm(observable=problem.observable))
print(round(normalized.value, 6), round(physical.value, 6))
```

```text
1.0 8.0
```

Here $O$ doubles the first component and zeros the second. The inner product $\psi^\dagger O\psi$ is 8. Dividing by $\psi^\dagger\psi=8$ gives the normalized expectation 1. For a zero state only the quadratic form is defined, and it is zero.

Both calls use exact readout. The simulator computes the Pauli expectations without shot sampling, subject to numerical rounding. For a classical matrix-vector evaluation, pass `execution="classical"` to `solve`.

## Budget the measurements

With `shots=N`, nonidentity Pauli terms that commute qubit by qubit can share a measurement basis. For $G$ groups the request is $GN$ shots. The example has $O=I+Z$, so only $Z$ needs a measurement. A pure identity term costs no shots.

For a sampling tolerance, let `plan` choose the count before you run anything.

```python
from nwqlib import Accuracy, plan

target = Accuracy(absolute_tolerance=0.05, confidence=0.95,
                  component="sampling")
selected = plan(problem, method=method, accuracy=target)
print(selected.shots)
```

The request is **2,952 shots** for this one group. Here the measured score ranges from 0 to 2. The Hoeffding prescription gives $\lceil 2\log(2/0.05)/0.05^2\rceil=2952$. The [calculation](expectation_guide.md#selecting-absolute-sampling-accuracy) uses the Pauli coefficients and the requested confidence. Device bias lies outside that sampling allowance. Call `solve(selected)` to take the measurements.

## Reanalyze one set of counts

For a smaller experiment, take 256 shots on Aer. The [Hoeffding interval](expectation_guide.md#selecting-measured-inference) uses the same observations. If you have already saved such a Result, use `from nwqlib import load_result` and `sampled = load_result(path)` and skip the call to `solve`.

```python
from nwqlib.evidence.binary import BinaryInferenceOptions

sampled = solve(problem, method=method, shots=256, seed=3)
options = BinaryInferenceOptions(
    method="hoeffding", failure_probability=0.05,
    sampling_model="iid_bernoulli", independent_populations=True,
)
revised = sampled.analyze(inference=options)
print(sampled.value, revised.value)
print(revised.assess(absolute_tolerance=0.2, component="sampling").status)
```

The point estimate stays the same. For the 256 shots here the Hoeffding radius is $\sqrt{2\log(40)/256}\approx0.170$ under the stated assumption of independent, identically distributed shots. The assessment is `INCONCLUSIVE` even though 0.170 is below 0.2. The computed radius is a numerical estimate under that model, and its floating-point evaluation does not provide a proven enclosure.

If you decide whether to stop after inspecting the counts, the [fixed-time and anytime intervals](expectation_guide.md#fixed-time-and-anytime-intervals) have different assumptions. An anytime interval needs the complete sequence of fresh measurements up to the stopping point. Selecting only favorable batches invalidates that interpretation.

## Use your own data

| If you have | Choice |
| --- | --- |
| A Pauli sum or dense matrix | Quantum execution needs a power-of-two dimension. Dense input is limited to dimension 16. [Input forms](expectation_guide.md#inputs) |
| A sparse matrix in CSR or CSC form | Classical execution uses the original matrix and dimension. |
| Counts already attached to a Result | [Change the inference](expectation_guide.md#selecting-measured-inference) with `result.analyze(inference=...)` without taking more shots. |
| A provider estimate | [Read its precision](expectation_guide.md#provider-estimates) in the provider's convention. The underlying shot count can be unknown. |

If `result.value` is `None`, inspect `result.missing` and `result.unavailable`. For measured data, [the statistical fields](expectation_guide.md#what-the-statistical-fields-mean) distinguish a point estimate, its variance and an interval under the declared sampling assumptions.

To [add observations](expectation_guide.md#accumulated-and-imported-data), keep the Run folder. Choose a counts record from the original Result as `source`. The call `extra = run.measure_extra(source)` takes a new measurement. `run.analyze(additional=[extra])` uses the chosen data without another submission. The original Result keeps its original data.

## Check a measurement or an interval

| Task | Where to start |
| --- | --- |
| Recover the sign of a Pauli term from a bitstring | [Basis rotations and parity](expectation_guide.md#measurement-groups) |
| Find the raw mean or explain a missing variance | [Result fields and covariance assumptions](expectation_guide.md#reading-the-result) |
| A device returned fewer shots than requested | [When the sampling radius is available](expectation_guide.md#radius-after-measurement) |
| Reopen the measurements in another session | [Saving a Result and reanalyzing it](../saved_evidence.md#save-load-and-reanalyze) |
| Check the inference formulas | [Derivations and code](expectation_guide.md#source-and-code-map) |
