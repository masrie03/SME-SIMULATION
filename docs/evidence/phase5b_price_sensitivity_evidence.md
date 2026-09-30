# Phase 5B price-sensitivity evidence decision

## Decision and evidence boundary

The researcher-approved Phase 5B review concludes that direct numerical transfer is not defensible and bounded transfer is defensible. The
nonzero values below are discrete, literature-informed scenario assumptions.
They are not Malaysian estimates, Olist coefficients, confidence bounds,
posterior estimates, calibrated coefficients, probabilities, or ordinary
sales elasticities.

The external evidence review remains the citation authority and is not copied
wholesale into this repository. No new literature search was performed for
this implementation, and no citation or DOI absent from the supplied review
is inferred here. Repository evidence supporting the non-transferability
boundary is recorded in `configs/behavioural_parameter_policy.yaml` and
`outputs/reports/olist_phase3d_parameter_evidence.md`.

## Approved registry

| ID | theta_price | provenance_class | interpretation | Phase 5 role |
| --- | ---: | --- | --- | --- |
| `zero_reference` | 0.0 | `scenario_controlled` | no price response / ablation reference | separate ablation |
| `low` | -1.0 | `literature_informed_assumption` | weak-to-moderate price sensitivity | uncertainty level |
| `central` | -2.5 | `literature_informed_assumption` | central exploratory price sensitivity | primary Tier 1 binding and uncertainty level |
| `high` | -4.0 | `literature_informed_assumption` | strong but bounded price sensitivity | uncertainty level |

No weights or probabilities are attached. The registry is a finite structured
sensitivity set, not a sampling distribution. `zero_reference` remains
distinct from the low/central/high uncertainty set.

## Mathematical interpretation

For proportional price change `c`, the production input transformation is

`PriceExposure = log(1 + c) = log(P1 / P0)`.

The price utility contribution is

`DeltaUtility = theta_price * PriceExposure`.

Within this simulation, `theta_price` is the slope of log conditional purchase
odds with respect to log relative price. Alpha remains fixed when price changes.

The exact equation gives these deterministic sanity checks:

| Assumption | -10% odds multiplier | +10% odds multiplier |
| --- | ---: | ---: |
| low (-1.0) | 1.1111111111 | 0.9090909091 |
| central (-2.5) | 1.3013488313 | 0.7879856109 |
| high (-4.0) | 1.5241579028 | 0.6830134554 |

At zero price change, exposure and utility contribution are zero for low,
central, and high. With `zero_reference`, the price utility contribution is
zero for every approved price change.

## Experiment binding and deferred execution

The five primary scenario price inputs remain -10%, -5%, 0%, +5%, and +10%.
The frozen 13-cell primary scenario design is unchanged and now binds its later
Tier 1 price assumption to `central`. The price-uncertainty tier contains the
exact nine metadata-only cells formed by low/central/high crossed with -10%,
0%, and +10%, with delivery shift fixed at zero and the primary opportunity
regime. No cell is executed in Phase 5B.

Phase 5C seed stability, Phase 5D primary experiments, and Phase 5E robustness
experiments remain disabled. Phase 5B performs no alpha calibration, behavioural
refit, Olist price refit, scenario execution, coefficient sampling, or result
generation.

## Configuration transition

The approved Phase 5B update intentionally changes
`configs/phase5_experiment.yaml` from the Phase 5A hash
`7f33df2c3e1e59900a7274ede2c5ab3e87b3891596847adaa9418306a42b6d02`
to the Phase 5B hash
`ba2f5142374e40bba8df47363ea6bc05accda5d285434b58da2a0fc5103fd1c6`.
The generated Phase 5A research population remains unchanged at SHA-256
`22dfbeed3e0c8b4fa864ab168c9c789f7db768247bdbdc54344da86a93bcbee9`.
