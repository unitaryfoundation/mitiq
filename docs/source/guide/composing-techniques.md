# Composing techniques

To combine two techniques, check **what the first wrapper returns**.
For example, readout error mitigation (REM) returns corrected bitstrings.
You can pass those to digital dynamical decoupling (DDD) with an observable.
In the reverse order, DDD has already reduced the bitstrings to an
expectation value, so REM no longer has the counts it needs.

## Which techniques can you combine?

Start with the return type of your {doc}`executor <executors>`. Choose a
row with a ✅ in that column. For the next technique, use the return type
in the last column of the row you chose.

Annotate your executor's return type so Mitiq can identify the result.
Use `MeasurementResult` for bitstrings, `numpy.ndarray` for a density
matrix, or `float` for an expectation value. Without an annotation,
Mitiq assumes a single expectation value.

The table shows the default return annotations for `mitigate_executor`
with a callable executor. You still need the technique's other inputs,
such as a rule or a noise representation.

| Technique | Bitstrings | Density matrix | Expectation value | Output per circuit |
|---|:---:|:---:|:---:|---|
| {doc}`Readout error mitigation (REM) <rem>` | ✅ | ❌ | ❌ | `MeasurementResult` |
| {doc}`Digital dynamical decoupling (DDD) <ddd>` | ✅ | ✅ | ✅ | `float` |
| {doc}`Zero-noise extrapolation (ZNE) <zne>` | ✅ | ✅ | ✅ | `float` |
| {doc}`Layerwise Richardson extrapolation (LRE) <lre>` | ✅ | ✅ | ✅ | `float` |
| {doc}`Probabilistic error cancellation (PEC) <pec>` | ✅ | ✅ | ✅ | `float` |
| {doc}`Clifford data regression (CDR) <cdr>` | ✅ | ✅ | ✅ | `float` |
| {doc}`Quantum subspace expansion (QSE) <qse>` | ❌ | ✅ | ❌ | `float` |
| Twirled readout error extinction (TREX, experimental) | ✅ | ❌ | ❌ | `float` |

**Where does the observable go?** Pass an {doc}`observable <observables>`
to the wrapper that converts a `MeasurementResult` or a density matrix
(`numpy.ndarray`) into an expectation value. Omit `observable` from any
wrapper that receives a `float`. For CDR, the training simulator must also
work with the same choice of `observable`.

For example, if DDD returns a `float`, you can wrap it with ZNE and omit
`observable`. You cannot wrap that same DDD executor with REM.

QSE evaluates several Pauli operators, so a single expectation value
cannot supply all its inputs. Use a density matrix executor. The current
bitstring path can fail when the overlap calculation tries to measure an
identity term with no qubits.

## In what order do the wrappers run?

Suppose `sample` returns a `MeasurementResult` and you have calibrated an
inverse confusion matrix for the qubits you measure. Wrap `sample` with
REM, then pass that wrapper to DDD.

```{code-block} python
from mitiq import Observable, PauliString, ddd, rem

corrected = rem.mitigate_executor(
    sample, inverse_confusion_matrix=inverse_confusion_matrix
)
estimate = ddd.mitigate_executor(
    corrected, observable=Observable(PauliString("Z")), rule=ddd.rules.xx
)
value = estimate(circuit)
```

The **outer** wrapper, DDD, acts on the circuit first. It inserts decoupling
sequences and requests measurements for the observable. The **inner**
wrapper, REM, corrects the samples before DDD computes the expectation
value. With decorators, put `@ddd.ddd_decorator(...)` above
`@rem.rem_decorator(...)` so Python applies REM to `sample` first.

For a batched executor, annotate the return type with the result for the
whole batch, such as `list[MeasurementResult]`. In this example, pass a
list of circuits to `estimate` and expect a list of values in the same
order. Leave `full_output=False` on inner wrappers that offer it.
With `full_output=True`, the next wrapper receives a pair containing a
value and metadata where it expects a number.

## When should you construct circuits yourself?

Use the circuit-level functions when you need to control where a
transformation happens. For example, to apply Pauli twirling (PT) at each
ZNE scale factor, generate the scaled circuits with `zne.construct_circuits`.
Call `pt.generate_pauli_twirl_variants` on each one, average the expectation
values **within each scale factor**, then pass the scale factors, averages, and
extrapolation method to `zne.combine_results`. See
{doc}`../examples/pt_zne` for a worked example.

## How much work does a combination add?

An outer wrapper can invoke the inner technique many times. For example,
three ZNE scale factors and ten PT variants per scale factor give 30
circuits before accounting for measurement groups. Batching can reduce
the number of submissions, but each circuit still needs shots.

Compare the combination with each technique alone at the same total shot
budget. Check whether the improvement justifies the extra work and how
much the estimate varies across runs. See {doc}`resource-requirements` for
ways to estimate the cost.

## Worked examples

- {doc}`../examples/combine_rem_zne`
- {doc}`../examples/combine_ddd_zne`
- {doc}`../examples/advanced_error_mitigation_pipeline`
