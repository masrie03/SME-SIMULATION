# AGENTS.md

## Project

This repository contains the implementation for the research project:

**Development of a Lightweight Agent-Based Behavioural Microsimulation Framework for Repeat-Purchase and Retention Scenario Analysis in Malaysian E-Commerce SMEs**

The software is a research artefact supporting a Master's degree project.

All implementation work must preserve methodological traceability, temporal validity, reproducibility, and clear evidence boundaries.

---

# 1. Evidence Boundary

The Brazilian Olist e-commerce dataset is used only as:

- proxy calibration data;
- methodological demonstration data;
- reproducibility evidence for the framework.

The Olist dataset does **not** establish:

- Malaysian consumer behaviour;
- Malaysian behavioural coefficients;
- Malaysian price sensitivity;
- Malaysian delivery sensitivity;
- Malaysian predictive validity;
- causal price effects;
- causal delivery effects;
- universal behavioural laws.

Estimated coefficients derived from Olist must be described as:

**associative proxy calibration parameters**

unless a later approved research phase explicitly establishes a stronger interpretation.

Do not silently strengthen research claims.

---

# 2. Preserve Frozen Methodology

Previously approved methodological decisions must not be changed silently.

If a task appears to require changing an established rule:

1. stop;
2. identify the conflicting rule;
3. identify the affected phase, files, tests, and outputs;
4. explain why the existing rule appears insufficient or incorrect;
5. wait for explicit approval before changing methodology.

Do not rewrite previous research decisions merely to make later implementation easier.

If a genuine prior-phase bug is discovered, report it explicitly rather than silently correcting it inside the current phase.

---

# 3. Phase Boundaries

Work only within the currently approved research phase.

Do not automatically implement functionality belonging to a later phase.

At the end of each phase:

- run all required tests;
- generate only the approved outputs;
- report exact results;
- stop for review.

Examples:

If working on Phase 3B, do not implement Phase 3C.

If working on calibration, do not begin simulation development unless explicitly approved.

Scope creep must be treated as a methodological risk.

---

# 4. Temporal Leakage Is a Hard Constraint

No future information may enter an earlier predictor, state, feature, or calibration record.

For an observation at time T:

Only information observable at or before T may contribute to predictors.

Future information must not influence:

- customer history;
- price references;
- category references;
- delivery experience;
- segmentation/state;
- eligibility;
- historical feature values;
- model predictors.

Future outcome windows may only be used to construct the outcome after the index point.

Any temporal leakage discovered during implementation is a hard issue and must be reported immediately.

Do not silently repair leakage by changing definitions.

---

# 5. Persistent Customer Identity

For longitudinal Olist customer identity, use:

`customer_unique_id`

Do not use:

`customer_id`

as the persistent identity across purchases.

`customer_id` may still be used where required for source-table joins.

---

# 6. Test-Driven Development

Use test-driven development for new behaviour.

Preferred workflow:

1. add a focused deterministic test;
2. run it and confirm RED for the expected reason;
3. implement the minimum required functionality;
4. rerun and confirm GREEN;
5. run the relevant regression tests;
6. run the full test suite before declaring the task complete.

Do not manufacture unrelated test failures.

Do not weaken tests merely to make implementation pass.

Pathological statistical fixtures must test one intended failure mode at a time where practical.

---

# 7. Existing Tests Are Research Safeguards

Existing tests encode previously approved engineering and methodological decisions.

Do not remove, weaken, or bypass existing tests unless explicitly approved.

When new functionality causes an old test to fail:

- investigate the conflict;
- determine whether it represents a genuine regression or a methodology change;
- do not automatically update the old test.

All previous tests should continue passing unless an approved methodology change explicitly requires otherwise.

---

# 8. Python Environment

Preferred local interpreter:

`.\.venv\Scripts\python.exe`

Preferred validation command:

`.\.venv\Scripts\python.exe -m pytest -v`

If the Codex sandbox cannot access the project-local interpreter because the embedded host Python path is unavailable:

- use a compatible available Python runtime;
- report the exact runtime used;
- do not claim the user's `.venv` is broken solely because the sandbox cannot launch it.

Do not unnecessarily recreate the user's environment.

---

# 9. Dependency Discipline

Keep dependencies minimal and research-justified.

Only add a dependency when it materially improves correctness, reproducibility, or reliability.

Do not add large frameworks merely for convenience.

When adding a dependency:

- update `pyproject.toml`;
- update `requirements.txt` if maintained;
- keep declarations consistent;
- document the reason.

Avoid duplicate libraries providing the same role unless explicitly justified.

---

# 10. Statistical Modelling Discipline

Calibration exists to estimate interpretable proxy relationships, not to optimize leaderboard classification performance.

Do not introduce the following unless explicitly approved for the current phase:

- SMOTE;
- oversampling;
- undersampling;
- class weighting;
- random train/test splitting;
- threshold optimization;
- automatic feature selection;
- automatic model selection;
- regularization;
- alternative estimators;
- hyperparameter search.

If ordinary statistical estimation fails because of:

- separation;
- singularity;
- non-convergence;
- unstable covariance;
- non-finite estimates;

surface the problem clearly.

Do not silently switch estimators.

---

# 11. Holdout Integrity

When a temporal holdout is frozen:

- training rows may enter estimation;
- holdout rows may enter prediction/evaluation only;
- purged rows remain excluded from primary fitting and evaluation unless explicitly approved.

Holdout outcomes must not influence:

- feature selection;
- coefficient estimation;
- model specification;
- thresholds;
- preprocessing decisions;
- estimator choice.

Do not refit on holdout.

---

# 12. Generated Artifacts

Generated research artifacts should remain Git-ignored unless explicitly designated as version-controlled.

Examples include:

- processed datasets;
- audit reports;
- model results;
- coefficient tables;
- metrics tables;
- calibration tables;
- simulation outputs;
- experiment outputs.

Version-controlled artifacts generally include:

- source code;
- tests;
- configuration files;
- documentation;
- design specifications;
- implementation plans.

Never silently overwrite protected upstream research artifacts.

When a phase requires read-only protection, verify file integrity using hashes where appropriate.

---

# 13. Configuration Over Hard-Coding

Research decisions that must be reproducible should be stored in configuration where practical.

Examples:

- temporal horizons;
- episode thresholds;
- model specifications;
- scenario settings;
- seeds;
- experiment settings.

Do not duplicate research constants across multiple modules.

Configuration files should contain specifications, not generated results such as fitted coefficients unless a later approved phase explicitly defines such an artifact.

---

# 14. Reproducibility

Deterministic operations should remain deterministic.

Where randomness is used:

- use explicit seeds;
- use the repository seed utilities where applicable;
- ensure the same configuration and seed reproduce the same result.

Do not introduce unseeded randomness into research experiments.

---

# 15. Documentation Discipline

Documentation must describe only functionality that is actually implemented and verified.

Do not document future functionality as complete.

Update relevant documentation after implementation verification.

Maintain clear distinctions between:

- source fields;
- audit-derived fields;
- temporal-design fields;
- historical features;
- calibration features;
- simulation states;
- outcomes.

Do not hide methodological limitations.

---

# 16. Research Claim Discipline

Use careful language in reports and documentation.

Prefer:

- "associated with";
- "proxy calibration";
- "descriptive relationship";
- "temporal holdout performance";
- "scenario assumption";
- "exploratory decision support".

Avoid unsupported wording such as:

- "causes";
- "proves";
- "Malaysian consumers behave";
- "optimal business strategy";
- "accurately predicts Malaysian sales";
- "validated Malaysian coefficient".

Unexpected or weak findings must be reported rather than forced into expected directions.

---

# 17. Code Structure

Prefer focused modules following the existing phase-oriented architecture.

Avoid:

- unnecessary abstraction layers;
- premature framework design;
- large refactors unrelated to the current phase;
- duplicated implementations of previously tested logic.

Reuse tested helpers from earlier phases where appropriate.

If reuse would change the semantics of an approved earlier phase, stop and report the issue.

---

# 18. Data Mutation

Raw source data should never be modified.

Previously generated protected datasets should not be modified unless the current approved phase explicitly creates a replacement artifact.

Prefer:

input artifact
→ read
→ derive new artifact

rather than modifying previous-phase outputs in place.

---

# 19. Git Discipline

Preserve existing user changes.

Do not discard or overwrite unrelated modifications.

Before destructive or broad Git operations:

- inspect status;
- identify unrelated changes;
- stop if an operation risks losing user work.

Do not use destructive commands such as:

`git reset --hard`

unless explicitly requested.

Generated Git-ignored artifacts do not need to be committed.

---

# 20. Completion Standard

Do not claim a phase or task is complete until verification has actually been run.

Before completion, verify as appropriate:

- relevant focused tests;
- full pytest suite;
- required real-data execution;
- required generated artifacts;
- required schema checks;
- Git-ignore status;
- protected-file integrity;
- methodological invariants.

Completion reports should contain exact observed results rather than expected results.

---

# 21. Current Research Architecture

The project follows this broad separation:

Data audit
→ temporal design
→ leakage-controlled historical features
→ segmentation / feature diagnostics
→ calibration dataset
→ statistical calibration
→ simulator parameter mapping
→ agent-based behavioural microsimulation
→ scenario experiments
→ robustness / uncertainty / evaluation

Do not collapse these stages unless explicitly approved.

---

# 22. Simulation Scope

The planned artefact is a lightweight behavioural microsimulation focused on:

- existing customers;
- repeat-purchase behaviour;
- relative/effective price scenarios;
- lagged delivery-experience scenarios;
- stochastic customer-level decisions;
- repeated seeded experiments.

Do not silently expand the core model to include:

- customer acquisition;
- autonomous competitor behaviour;
- psychological promotion effects;
- causal strategy recommendations;
- predictive revenue forecasting;

unless a later approved specification explicitly introduces them.

---

# 23. Stop Conditions

Stop and request review if any of the following occur:

- a frozen population invariant fails;
- an earlier methodology appears incorrect;
- leakage is detected;
- protected artifacts change unexpectedly;
- results require redefining the approved research design;
- statistical estimation becomes unusable;
- a requested implementation conflicts with the approved specification;
- completing the task requires functionality from a later phase.

Report the issue with concrete evidence.

Do not improvise a new research methodology automatically.

---

# 24. Instruction Precedence Within This Repository

Use the following hierarchy when implementing work:

1. explicit current user instruction;
2. repository `AGENTS.md`;
3. approved phase design specification;
4. approved phase implementation plan;
5. version-controlled configuration;
6. existing tested implementation.

If two approved project artifacts conflict, do not guess which one is correct.

Stop and report the conflict.

---

# 25. Default Working Principle

When uncertain, prefer:

- transparent over clever;
- reproducible over convenient;
- leakage-safe over larger sample size;
- explicit limitations over hidden assumptions;
- simple interpretable models over unnecessary complexity;
- evidence-driven methodology over forcing the original proposal;
- preserving previous verified work over opportunistic refactoring.
## Periodic Repository Audits

At major research milestones, a read-only repository audit may be requested.

During an audit:
- do not modify files;
- do not refactor;
- do not change methodology;
- do not fix findings automatically;
- report findings with severity and evidence;
- stop for review before any corrective work.