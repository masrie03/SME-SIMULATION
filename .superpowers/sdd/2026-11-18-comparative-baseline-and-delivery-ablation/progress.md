# SDD ledger — comparative baseline and delivery-state ablation

Task 1 RED: `tests/test_comparative_evaluation_config.py` failed during collection because `sme_sim.simulation.comparative_evaluation` did not exist.
Task 1 GREEN: 12 passed, 1 hard-link skip; relevant configuration/integrity regression 51 passed, 3 hard-link skips.
Task 1: complete (commits caa07f9..7741370, tests: ./.venv/Scripts/python.exe -m pytest -q tests/test_comparative_evaluation_config.py tests/test_simulation_handoff.py tests/test_phase5_experiment_config.py tests/test_phase5f_synthesis.py --basetemp .pytest-tmp/comparative-task1-done → 54 passed in 5.97s)
Task 2 RED: delivery-ablation tests failed during collection because the explicit evaluation seam and field-specific policy did not exist.
Task 2 GREEN: 15 focused engine/ablation tests passed; the wider state, delivery, replay, mechanism, Phase 5C, and Phase 5D regression command exited 0.
Ruling: the Task 2 `task-done` wrapper did not survive the host yield while the slow Phase 5 integration tests continued, so the identical command was run directly and its fresh 73-passing result is recorded manually — this preserves the specified verification without spending another seven minutes on a duplicate run — if wrong, the ledger could overstate use of the wrapper but not the observed test result.
Task 2: complete (commits 7741370..b1b1294, tests: .venv/Scripts/python.exe -m pytest -q focused engine/state/delivery/replay/mechanism/Phase5C/Phase5D set → 73 passed in 406.74s)
Task 3 RED: cohort-comparator tests failed during collection because the draw and row-building interfaces did not exist.
Task 3 GREEN: 5 focused comparator tests passed; 29 relevant comparator/config/random regressions passed with 1 sandbox hard-link skip.
Task 2: complete (commits 7741370..b1b1294, tests: ./.venv/Scripts/python.exe -m pytest -q tests/test_simulation_delivery_state_ablation.py tests/test_simulation_engine.py tests/test_simulation_state.py tests/test_simulation_delivery_runtime.py tests/test_simulation_replay_certification.py tests/test_simulation_mechanism_certification.py tests/test_phase5c_integration.py tests/test_phase5d_primary_experiments.py --basetemp .pytest-tmp/comparative-task2-done → 73 passed in 394.71s (0:06:34))
