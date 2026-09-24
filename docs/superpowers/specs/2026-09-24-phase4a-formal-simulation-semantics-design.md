# Phase 4A Formal Simulation Semantics and Behavioural Decision Design

## Status and scope

This specification defines what one persistent customer does through simulated time and what every opportunity, probability, event, state transition, and output means. It is the conceptual contract for later calibration and implementation. It does not implement a `CustomerAgent`, simulation engine, configuration, event queue, test, or experiment. It does not fit or refit a model, convert the 180-day outcome into another time scale, or create a numerical simulator coefficient.

The intended artefact remains a lightweight behavioural microsimulation for transparent scenario comparison among existing customers. It is not a Malaysian sales forecast, a causal policy model, or an acquisition model.

## Repository instruction layer and frozen evidence

The repository-root `AGENTS.md` applies to this repository. No more-specific instruction file governs Phase 4A. The design therefore preserves temporal validity, reproducibility, minimal dependencies, explicit evidence boundaries, previous methodology, and the user's staged `AGENTS.md` modification without editing it.

The following upstream decisions are frozen:

- persistent empirical identity is `customer_unique_id`;
- a realised historical purchase is a delivered order, grouped into the frozen five-minute purchase episode;
- the empirical index occurs at completed delivery, and predictors use only information observable by that index;
- the primary empirical outcome is a qualifying repeat purchase episode starting within 180 days, with right-censored observations never labelled negative;
- history state is structurally `first_purchase` or `returning`, but its behavioural coefficient is excluded;
- price sensitivity is scenario-controlled and is not calibrated from Olist;
- signed delivery difference in days is an uncertainty-bounded proxy parameterization;
- the population-wide 180-day baseline is proxy-calibrated but not simulator-ready; and
- no numerical simulator parameter, probability distribution, or full-data refit has been approved.

The Brazilian Olist data supply associative proxy and methodological evidence only. They do not establish Malaysian opportunity frequency, baseline retention, price sensitivity, delivery sensitivity, causal effects, or predictive validity.

## Evidence informing the design

Phase 1 diagnostics found that observed purchase timing is sparse and highly skewed. Among delivered-order repeaters, the raw first-to-second median was about 29 days. Under the frozen five-minute episode rule, the first-to-second median was about 66.6 days, with an interquartile range of roughly 17.6 to 168.3 days. These distributions are conditional on customers who successfully purchased again; they do not observe occasions when a customer considered purchasing and declined.

Phase 1B found 420 completed episodes with a later purchase beginning before delivery completion, about 0.44% of delivery-complete episodes. The primary historical index excluded those episodes, but the evidence shows that the future simulator must not silently assume that a customer can never purchase while another delivery is pending.

Phase 3B and Phase 3C found weak later-period discrimination and uncertain price and delivery effects. Phase 3D therefore classified the baseline as conditionally proxy-calibrated, price as scenario-controlled, delivery as uncertainty-bounded, and the history-state coefficient as excluded. Phase 4A preserves these classifications rather than making the simulator more complex to improve empirical metrics.

## Architecture alternatives

| Architecture | Semantics | Strengths | Principal limitations |
| --- | --- | --- | --- |
| A. Fixed weekly decision step | Every week advances state; eligible customers may receive an opportunity and then decide. | Very simple, transparent, and easy to report over 52 weeks. | Easily collapses eligibility, opportunity, and purchase into one weekly probability; delivery is forced onto period boundaries; invites an invalid conversion of the 180-day outcome. |
| B. Pure event-driven | Opportunity, purchase, and delivery events occur at continuous timestamps. | Natural irregular timing and precise delivery ordering. | Harder to explain and audit; period outputs require separate aggregation; a fully general event engine exceeds the lightweight need. |
| C. Hybrid event calendar with weekly reporting | Opportunities and deliveries occur at continuous timestamps in a deterministic priority queue; weekly boundaries only aggregate state and outputs. | Separates the opportunity process from conditional choice, represents delayed delivery exactly, retains transparent 52-week reporting, and remains computationally light. | Requires explicit event priorities, stable tie-breaking, and a separately justified opportunity generator. |

### Recommended architecture

Use option C: a bounded hybrid discrete-event microsimulation with a continuous calendar measured in days and fixed weekly reporting boundaries. Weekly periods are reporting intervals, not automatic purchase decisions. The primary experiment horizon is 52 weekly reporting intervals, equivalent to 364 simulated days, because this preserves the proposal's interpretable one-year comparison while avoiding any weekly-probability claim. Both the horizon and reporting interval must remain explicit configuration values when implementation is later approved.

The event engine should remain narrow: only initialization, purchase-opportunity, purchase, and delivery-realization events are required. A standard priority queue and focused Python modules are sufficient; no heavyweight ABM platform is justified.

## Opportunity semantics

The model distinguishes five concepts:

1. **Population presence:** the customer exists in the fixed baseline population.
2. **Eligibility:** current observable state permits an opportunity event to be considered.
3. **Opportunity realization:** the opportunity process emits a dated occasion on which the customer may decide.
4. **Repeat-purchase decision:** an eligible opportunity invokes the behavioural equation and one Bernoulli draw.
5. **Qualifying purchase:** a successful draw creates one purchase event and one associated delivery event.

Eligibility alone does not create a decision. Presence alone does not imply eligibility. An opportunity received while ineligible is invalid and must be rejected by verification, not silently converted into a decision.

### Opportunity-process alternatives

| Approach | Interpretation | Evidence limitation |
| --- | --- | --- |
| Empirical interpurchase renewal | Schedule opportunities using a distribution derived from observed interpurchase intervals. | Observed intervals end in successful purchases and do not identify unobserved declined opportunities; treating them directly as opportunity waits conflates exposure and choice. |
| Period exposure probability | At each reporting or decision epoch, draw an opportunity with probability `q`. | Olist contains no exposure denominator from which `q` and the conditional purchase probability can be separately identified. |
| Deterministic cooldown plus stochastic dated opportunity | After initialization or a purchase, eligibility begins after a configured cooldown; a separate process schedules the next opportunity. | The cooldown and scheduling distribution require external evidence, local exposure data, or an explicitly declared assumption. |

### Recommended opportunity policy

Use a two-stage, event-timed design:

- a deterministic eligibility gate prevents decisions before an agent's `eligibility_not_before` time; and
- a separately configured opportunity generator schedules at most one next opportunity event per agent at a strictly later timestamp.

The opportunity generator may later be empirical, stochastic, or assumption-controlled, but Phase 4A does not select its numerical distribution. Phase 1 interpurchase evidence may constrain plausibility and support sensitivity analysis, but it cannot by itself identify opportunity timing because failed or absent opportunities are unobserved.

The primary model must not use history state to change opportunity timing unless a later, separately approved design supplies evidence. This prevents the excluded history-state behavioural effect from re-entering covertly through eligibility.

## Probability semantics and behavioural equation

For an opportunity event at time `t`, the behavioural probability is conditional on both eligibility and opportunity realization:

```text
U(i,t) = alpha_opportunity
       + theta_price * price_exposure(i,t)
       + theta_delivery * delivery_state_for_decision(i,t)

p(i,t) = logistic(U(i,t))

purchase(i,t) ~ Bernoulli(p(i,t))
```

`p(i,t)` is the probability of purchasing at one realised eligible opportunity. It is not a daily probability, weekly probability, constant hazard, or unconditional 180-day repeat probability. Each opportunity produces exactly one probability calculation and at most one purchase.

The primary equation contains no history-state coefficient, interactions, recency coefficient, cumulative-frequency coefficient, competitor term, psychological-promotion term, or hidden nonlinear transformation. Such terms require a later approved evidence and design path.

The numerical intercept and both numerical sensitivities remain unset. The 180-day prevalence and Phase 3B intercept cannot be inserted directly into `alpha_opportunity`.

## Baseline and identifiability semantics

Three quantities must remain separate:

- `P180`: the empirical probability of a repeat episode within a fully observable 180-day window;
- the opportunity process: the number and timing of eligible opportunities during a horizon; and
- `p(i,t)`: conditional purchase probability at one realised eligible opportunity.

Olist purchase records alone do not jointly identify opportunity frequency and conditional purchase probability. Phase 4B should therefore follow this order:

1. define and justify an opportunity process;
2. determine whether exposure/local data identify a conditional baseline;
3. if not, calibrate a population-wide proxy intercept only conditional on the frozen opportunity process, for example by matching a simulated 180-day repeat probability to the empirical proxy target; and
4. if that mapping remains non-identifiable or assumption-dominated, use a clearly labelled scenario-controlled conditional baseline.

Any later mapping must be an explicit model-based calibration under documented assumptions. Division by 180 or 26, annualisation, and constant-hazard transformations are prohibited by this design.

## CustomerAgent state model

The future implementation should use a minimal state object and keep engine, scenario, and event data outside it.

### Persisted agent state

| Field | Meaning | Update rule |
| --- | --- | --- |
| `agent_id` | Unique simulation identity. | Immutable. |
| `history_state` | `first_purchase` or `returning`. | Irreversibly becomes `returning` after the first simulated repeat purchase. |
| `simulated_repeat_count` | Number of qualifying simulated repeat purchases. | Increments once per successful opportunity; never decreases. |
| `last_purchase_time` | Time of the latest historical or simulated qualifying purchase. | Replaced on purchase. |
| `eligibility_not_before` | Earliest timestamp at which an opportunity may be valid. | Set by the frozen opportunity policy after initialization or purchase. |
| `next_opportunity_sequence` | Monotonic per-agent opportunity counter used for event identity and RNG keys. | Increments when an opportunity is scheduled. |
| `lagged_delivery_difference_days` | Latest realised signed delivery experience. | Replaced only by a delivery-realization event. |
| `has_lagged_delivery_experience` | Distinguishes unavailable experience from an observed on-time value of zero. | Becomes true on initialization with valid history or on first realised delivery. |

### Derived state

`time_since_last_purchase`, `is_eligible`, `is_retained`, pending-delivery membership and count, and reporting-period labels are derived from the calendar, persisted fields, and event queue. They must not be independently mutable copies that can drift out of synchronization.

### Scenario inputs

Scenario identifier, price adjustment, delivery-process parameters, horizon, reporting interval, and behavioural parameter set are immutable run-level inputs. They are not agent state.

### Event metadata

Each event carries an event identifier, event type, event time, agent identifier, per-agent sequence, and deterministic tie-break sequence. A delivery event additionally references its originating purchase and carries the as-yet-unobserved delivery outcome. Internal event payload is not customer-observable state until the event is processed.

No agent stores an uncontrolled random generator. Randomness is owned by the run-level RNG architecture.

## History-state semantics

All primary agents represent existing customers with at least one historical qualifying episode. An empirical initialization row with `prior_episode_count == 0` starts as `first_purchase`; one with at least one prior episode starts as `returning`.

A successful first simulated repeat purchase changes `first_purchase` to `returning` immediately after the purchase event. `returning` is absorbing and never changes back. The state supports reporting and transparent state progression but does not alter primary purchase utility or primary opportunity timing under the frozen evidence policy.

## Delivery-state semantics

Signed delivery difference is:

```text
actual delivery time - estimated delivery time
```

Negative values mean early delivery, zero means on time, and positive values mean late delivery.

A purchase schedules a delivery-realization event at a strictly later timestamp. The event queue may contain the signed outcome internally, but the agent cannot observe or use it before realization. At realization, that delivery replaces the agent's latest lagged delivery state and the event leaves the pending set. If several deliveries are pending, each is realised independently in timestamp order; the most recently realised delivery becomes the state for later decisions.

Before any valid experience is available, `has_lagged_delivery_experience` is false. The primary equation uses a neutral delivery contribution of zero while preserving the missing-state flag. This is a computational reference contribution, not an invented on-time observation. No missing experience is imputed as a measured zero.

### Delivery initialization

Three alternatives were considered:

- observed historical lagged delivery for empirical reference agents;
- unavailable/neutral state; and
- a draw from an empirical distribution.

The primary proxy-demonstration initialization should retain the valid observed lagged delivery state where available and retain explicit unavailability otherwise. Distributional initialization may be a later sensitivity for synthetic populations, but it must preserve provenance and joint-state relationships. It is not selected in Phase 4A.

## Price scenario semantics

Price input and price behavioural sensitivity are different configuration concepts.

For a proportional scenario adjustment `a > -1`, the primary price exposure is the log-relative shift:

```text
price_exposure(i,t) = log(1 + a)
```

The baseline scenario has `a = 0` and exposure zero. Values such as -10%, -5%, 0%, +5%, and +10% are transparent controlled inputs. This representation is compatible with the log-relative scale evaluated in Phase 2C while avoiding a claim that a larger historical basket is a higher market-relative scenario price.

`theta_price` is a separately configured behavioural assumption. Olist does not supply its value or sign. The positive Olist estimate is neither used nor reversed. Price scenarios change effective relative exposure only; without a separate order-value mechanism, they do not create a revenue forecast.

## Delivery scenario semantics

Delivery scenarios act through the delivery process:

```text
delivery scenario
-> scheduled realization time and signed delivery difference
-> delivery-realization event
-> updated lagged delivery state
-> possible effect at a later eligible opportunity
```

The primary architecture does not add an immediate delivery utility offset when the scenario changes. This mediation preserves the event sequence and makes it impossible for an unrealised delivery to affect an earlier decision. It remains a scenario mechanism informed by associative evidence, not proof that operational delivery changes causally determine repurchase.

Phase 4B must define a coherent joint process for delivery duration and signed difference so that scheduled realization time and performance relative to estimate cannot contradict each other.

## Within-time ordering

The event queue is ordered by `(event_time, priority, agent_id, event_sequence)`. At the same timestamp, priority is:

1. realise deliveries that originated from strictly earlier purchases;
2. update affected agents' lagged delivery and pending-delivery state;
3. process scheduled opportunity events;
4. validate eligibility;
5. read immutable scenario inputs;
6. calculate the finite conditional purchase probability;
7. draw one purchase result;
8. on purchase, increment purchase state and transition history state;
9. schedule the new delivery and next opportunity at strictly later times;
10. record the event trace; and
11. at a weekly boundary, aggregate outputs after all events at that boundary have been processed.

A newly created delivery can never be processed before or during the decision that created it. Delivery duration must therefore be strictly positive. Stable event priority and sequence values make identical inputs and seeds reproduce identical ordering.

## Pending deliveries and repeated purchases

The primary design allows another eligible opportunity while an earlier purchase is still in transit, because Phase 1B observed such behaviour. Multiple pending deliveries are permitted. An opportunity remains a single decision and can produce at most one purchase, but an agent may receive more than one opportunity in one weekly reporting interval if the approved opportunity process schedules distinct timestamps.

The opportunity policy, not the existence of a pending delivery, controls eligibility. A later implementation may evaluate a no-purchase-while-pending sensitivity only if explicitly approved; it is not the primary rule.

## Initial population

The primary model has a closed population of existing customers. No acquisition, removal, or replacement occurs.

Initialization must distinguish:

- **empirical reference state:** a frozen, leakage-safe customer snapshot used for the Olist proxy demonstration;
- **scenario assumption:** run-level price and delivery settings; and
- **simulated state:** all changes after time zero.

An empirical initializer must produce one starting state per simulation agent, assign a new unique `agent_id`, preserve the joint relationships among history state, last-purchase timing, and delivery availability, and record source provenance without treating Olist identities as Malaysian customers. The exact snapshot date, sampling rule, and treatment of multiple eligible rows per source customer remain Phase 4B design inputs.

All scenarios in a comparison reuse the same initialized baseline population. Scenario execution receives independent copies so no scenario can mutate another's starting state.

## Heterogeneity boundary

Structurally supported heterogeneity includes individual purchase history, last-purchase time, delivery availability and experience, pending events, and the irreversible history-state transition. Empirically supported behavioural coefficient heterogeneity is absent under the current evidence policy.

Phase 4A creates no coefficient distribution, segment interaction, or agent-specific sensitivity. Later sensitivity bands or external distributions must be explicitly assumption-labelled and must not overwrite empirical Olist uncertainty.

## Randomness and reproducibility

The future engine must extend the existing `numpy.random.SeedSequence` policy rather than use global randomness. The RNG service owns a master seed and deterministically derives run and component streams. Random draws are keyed by stable identifiers such as `(run, agent_id, opportunity_sequence, draw_type)` so branch-dependent event counts do not silently desynchronise comparable scenarios.

Required draw domains are initialization, opportunity scheduling, conditional purchase, and delivery realization. Same configuration plus same master seed must reproduce the same initialized population, event order, decisions, and outputs.

For scenario comparisons, baseline population draws and scenario-invariant opportunity and purchase uniforms should use common random numbers where semantically comparable. Scenario-specific delivery draws may share underlying uniforms transformed by each scenario's declared distribution. Common random numbers are a variance-reduction and isolation device, not a source of evidence.

## Scenario isolation

One-at-a-time scenario comparison requires:

- identical initial agent states;
- identical master and keyed random sources for comparable events;
- immutable scenario configurations;
- independent mutable state copies;
- explicit declaration of the single changed input; and
- output metadata recording scenario, seed, and configuration hash.

If scenario changes alter subsequent event existence, keyed streams preserve the alignment of events that remain semantically comparable without forcing divergent trajectories to have identical outcomes.

## State machine

The agent is always an `active_existing_customer`; eligibility, opportunity, pending delivery, and retention are attributes or events rather than mutually exclusive lifecycle states.

| Current condition | Event | Guard | Transition and output |
| --- | --- | --- | --- |
| Active, any history state | Delivery realization | Originating purchase exists and delivery is pending | Replace lagged delivery; remove the event from the pending set; record delivery event. |
| Active, ineligible | Opportunity event | `event_time < eligibility_not_before` | Reject as invariant violation; no probability or draw. |
| Active, eligible | Opportunity event | Opportunity identity is current and unique | Calculate conditional probability and draw once. |
| Eligible opportunity | No purchase | Draw exceeds probability | Purchase state unchanged; schedule next opportunity; record no-purchase event. |
| Eligible opportunity | Purchase | Draw is within probability | Increment repeat count, set last-purchase time, set `returning`, schedule delivery and next opportunity, record purchase. |
| Active | Weekly reporting boundary | All same-time events already processed | Aggregate period outputs without changing behavioural state. |
| Any | Horizon end | Calendar reaches configured end | Derive retention and outstanding-delivery diagnostics; stop scheduling in-horizon decisions. |

## Output and retention semantics

The following measures are distinct:

- **opportunity repeat-purchase rate:** purchases divided by realised eligible opportunities;
- **customer retention:** proportion of baseline existing customers with at least one qualifying simulated repeat purchase initiated within the horizon;
- **operational churn proxy:** proportion with no qualifying repeat purchase by the declared horizon or after a separately declared number of opportunities;
- **repeat-purchase count:** number of qualifying simulated repeat purchases per customer or aggregate; and
- **opportunity count:** realised eligible opportunities, including those ending in no purchase.

The primary retention event is the successful purchase decision timestamp. Delivery is a later service event and may remain pending beyond the horizon. This matches the historical outcome's episode-start timing while retaining delivery completion as a prerequisite for the historical source population. All simulated purchases are assumed to be qualifying orders under the narrow primary model; cancellation and non-delivery mechanisms are out of scope.

`retained_by_horizon` is an absorbing derived output once the first simulated repeat purchase occurs. It must not be used as a behavioural predictor.

## Formal invariants

Later implementation must enforce at least these invariants:

1. Agent identities are unique and immutable.
2. No customer acquisition occurs in the primary model.
3. Only a realised opportunity passing the eligibility guard can invoke the behavioural equation.
4. One opportunity invokes one probability calculation, one Bernoulli draw, and at most one purchase.
5. Purchase probability is finite and lies in `[0, 1]`.
6. The 180-day empirical probability is never divided, annualised, hazard-converted, or treated as a period probability.
7. `simulated_repeat_count` never decreases.
8. `returning` never transitions to `first_purchase`.
9. History state does not enter primary utility or primary opportunity timing.
10. A delivery event references exactly one earlier purchase.
11. A delivery outcome is unavailable to the agent before realization.
12. A newly scheduled delivery cannot affect the purchase that created it.
13. Pending delivery count equals scheduled minus realised delivery events for that agent.
14. Multiple pending deliveries resolve in deterministic chronological order.
15. Event timestamps for an agent are non-decreasing, and newly scheduled agent events are strictly later than the triggering event.
16. At most one live next-opportunity event exists per agent; stale or duplicate events are invalid.
17. Missing delivery history remains explicitly unavailable even though its utility contribution is neutral.
18. Scenario input is immutable and cannot mutate baseline or another scenario's agent state.
19. Same configuration and seed reproduce the complete trajectory and outputs.
20. Price and delivery scenario changes act only through their declared interfaces.
21. Retention, opportunity rate, churn proxy, purchase count, and opportunity count reconcile but are never treated as interchangeable.
22. Events outside the configured horizon cannot create in-horizon purchases or alter in-horizon reports.

## Future verification catalogue

The implementation plan for a later approved phase must include deterministic tests for:

- eligibility gating and rejection of ineligible opportunities;
- absence of purchases without an opportunity;
- one draw and at most one purchase per opportunity;
- logistic probability boundaries and non-finite utility rejection;
- first-purchase to returning transition and returning-state irreversibility;
- no history-state term in primary utility;
- delivery realization ordering and no future-delivery leakage;
- same-time delivery-before-opportunity priority;
- newly created delivery exclusion from its originating decision;
- multiple pending deliveries and correct latest-realised state;
- purchases while another delivery is pending;
- explicit missing delivery state and neutral contribution;
- log-relative price transformation and adjustment greater than -100%;
- zero price-sensitivity invariance;
- zero delivery-sensitivity invariance;
- mediated delivery scenario effects rather than direct offsets;
- monotonic purchase count and pending-event conservation;
- retention, churn, opportunity-rate, and repeat-count definitions;
- horizon boundary inclusion and exclusion;
- same configuration and seed trajectory reproducibility;
- deterministic keyed RNG and common-random-number scenario isolation;
- independent scenario state copies;
- unique identity and closed-population conservation;
- deterministic event tie-breaking;
- invalid, stale, duplicated, or backward-time events failing clearly; and
- absence of automatic empirical coefficient insertion or baseline time conversion.

No real Olist files should be used in automated unit tests.

## Phase 4B calibration bridge

Phase 4B must remain narrow and must not reopen feature or model selection.

| Quantity | Current status | Required Phase 4B action |
| --- | --- | --- |
| Simulation clock and reporting | Defined | Retain continuous-day event time and 52 weekly reporting intervals; no coefficient calibration. |
| Eligibility rule | Form defined, numeric rule absent | Freeze cooldown/state guards after reviewing empirical plausibility and scenario intent. |
| Opportunity timing process | Not identified by Olist purchases alone | Conduct an identifiability and plausibility analysis; use local/external exposure evidence if available, otherwise declare and sensitivity-test the process. |
| Conditional baseline intercept | Conditionally eligible for proxy mapping | Only after opportunity semantics are frozen, estimate or solve a population-wide Olist proxy anchor consistent with the simulated 180-day repeat probability; otherwise make it scenario-controlled. |
| Price exposure transform | Defined | Use `log(1 + adjustment)`; no empirical behavioural refit. |
| Price sensitivity | Scenario-controlled | Obtain separately justified external evidence or researcher-declared assumptions; do not derive from Olist estimates. |
| Delivery behavioural sensitivity | Eligible bounded proxy | If equation semantics remain signed-days compatible, perform the approved central full-data proxy refit and construct a same-scale sweep retaining zero and positive values. |
| Delivery realization process | Requires new empirical process derivation | Estimate or declare a coherent baseline joint process for delivery duration and signed difference, then define scenario shifts without causal claims. |
| History-state coefficient | Excluded | No behavioural refit and no interaction. |
| Initial empirical population | Method defined, sampling rule absent | Freeze a leakage-safe one-row-per-agent reference snapshot, provenance, duplicate-customer handling, and missing delivery policy. |
| Heterogeneity distributions | Not identified | Do not create unless separately supported; retain scenario sweeps instead. |

The opportunity process, baseline intercept, and delivery-event process are coupled for calibration purposes but must remain separate conceptual components. Phase 4B must report non-identifiability rather than manufacture precision.

## Thesis traceability

The methodology chapter should describe the hybrid event-calendar architecture, conditional opportunity probability, eligibility and opportunity separation, minimal agent state, event priority, delivery mediation, price transformation, RNG policy, state machine, invariants, and evidence boundary.

Later implementation/results chapters should report verification that code matches these semantics, along with configuration, runtime, memory, event reconciliation, scenario isolation, and repeated-seed behavior.

The discussion should explain how weak proxy evidence moves parameters toward explicit assumptions and uncertainty sweeps without invalidating the framework. It should also discuss opportunity non-identifiability, Olist-to-Malaysia transfer limits, and why transparent scenario control is preferable to false precision.

## Explicitly deferred decisions

Phase 4A deliberately defers:

- the numerical eligibility cooldown and opportunity-time distribution;
- the numerical conditional baseline and its mapping to 180-day prevalence;
- the final delivery central coefficient and uncertainty sweep;
- all numerical price-sensitivity assumptions;
- the joint baseline delivery-realization distribution and scenario shifts;
- the empirical initialization snapshot and sampling algorithm;
- any coefficient or agent-level sensitivity distribution;
- the final experiment seed count and its pilot stability rule;
- any optional fixed competitor benchmark;
- operational churn threshold by opportunity count;
- simulator implementation, interface, scenario execution, and evaluation; and
- all Phase 4B and later numerical work.

## Acceptance criteria

Phase 4A is acceptable only if:

1. Weekly intervals are reporting intervals, not automatic purchase decisions.
2. Opportunity generation and conditional purchase decisions are separate.
3. The primary probability is explicitly conditional on a realised eligible opportunity.
4. No numerical conversion of the 180-day outcome is performed or authorized.
5. The recommended hybrid architecture supports asynchronous delivery and deterministic event order.
6. Delivery cannot influence any earlier decision.
7. Multiple pending deliveries and in-transit repurchase are explicitly supported.
8. History state remains structural, transitions irreversibly, and has no primary behavioural coefficient.
9. Price input uses a transparent log-relative shift while price sensitivity remains assumption-driven.
10. Delivery scenarios act through the delivery process and lagged state rather than an immediate utility offset.
11. Baseline, opportunity frequency, and conditional probability remain distinct.
12. Customer state, derived state, scenario input, and event metadata are separated.
13. Retention and other output measures have non-overlapping operational definitions.
14. RNG and scenario-isolation policies support exact reproducibility and common random numbers without global state.
15. The specification defines a state machine, invariants, and future verification catalogue.
16. Phase 4B requirements are explicit and preserve Phase 3D refit eligibility.
17. Olist evidence remains a Brazilian associative proxy and no causal or Malaysian coefficient claim is made.
18. No implementation, model fit, coefficient calculation, or later-phase artifact is created.

## Unresolved methodological questions for researcher review

1. Should Phase 4B treat the opportunity process as a researcher-declared scenario assumption unless independent exposure data are obtained, or should it attempt a bounded latent-process calibration to Olist purchase timing with explicit non-identifiability warnings?
2. Should the conditional baseline be simulation-calibrated to reproduce the 180-day Olist proxy prevalence after the opportunity process is frozen, or remain entirely scenario-controlled?
3. Which leakage-safe historical snapshot should initialize the proxy demonstration population when one customer has multiple eligible index rows?
4. Should a later primary delivery process model actual duration and promised duration jointly, or model realization time and signed difference through another coherence-preserving parameterization?
These questions do not authorize implementation. They require researcher approval before an implementation plan or Phase 4B numerical work proceeds.
