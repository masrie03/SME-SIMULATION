# SDD ledger — comparative baseline and delivery-state ablation

Task 1 RED: `tests/test_comparative_evaluation_config.py` failed during collection because `sme_sim.simulation.comparative_evaluation` did not exist.
Task 1 GREEN: 12 passed, 1 hard-link skip; relevant configuration/integrity regression 51 passed, 3 hard-link skips.
Task 1: complete (commits caa07f9..7741370, tests: ./.venv/Scripts/python.exe -m pytest -q tests/test_comparative_evaluation_config.py tests/test_simulation_handoff.py tests/test_phase5_experiment_config.py tests/test_phase5f_synthesis.py --basetemp .pytest-tmp/comparative-task1-done → 54 passed in 5.97s)
Task 2 RED: delivery-ablation tests failed during collection because the explicit evaluation seam and field-specific policy did not exist.
Task 2 GREEN: 15 focused engine/ablation tests passed; the wider state, delivery, replay, mechanism, Phase 5C, and Phase 5D regression command exited 0.
Task 2: complete (commits 7741370..b1b1294, tests: ./.venv/Scripts/python.exe -m pytest -q tests/test_simulation_delivery_state_ablation.py tests/test_simulation_engine.py tests/test_simulation_state.py tests/test_simulation_delivery_runtime.py tests/test_simulation_replay_certification.py tests/test_simulation_mechanism_certification.py tests/test_phase5c_integration.py tests/test_phase5d_primary_experiments.py --basetemp .pytest-tmp/comparative-task2-done → 73 passed in 394.71s (0:06:34))
Task 3 RED: cohort-comparator tests failed during collection because the draw and row-building interfaces did not exist.
Task 3 GREEN: 5 focused comparator tests passed; 29 relevant comparator/config/random regressions passed with 1 sandbox hard-link skip.
Task 3: complete (commits b1b1294..8780e68, tests: ./.venv/Scripts/python.exe -m pytest -q tests/test_comparative_cohort_baseline.py tests/test_comparative_evaluation_config.py tests/test_random_utils.py --basetemp .pytest-tmp/comparative-task3-done → 30 passed in 3.62s)
Task 4 RED: Phase 5D reuse tests failed during collection because protected-load and reconciliation interfaces did not exist.
Task 4 GREEN: 12 focused reuse tests passed; Phase 5D/5F regression verification passed 26 tests with 1 sandbox hard-link skip.
Task 4: complete (commits 8780e68..5d9291c, tests: ./.venv/Scripts/python.exe -m pytest -q tests/test_comparative_phase5d_reuse.py tests/test_phase5d_primary_experiments.py tests/test_phase5f_synthesis.py --basetemp .pytest-tmp/comparative-task4-done → 27 passed in 77.66s (0:01:17))
Task 5 RED: ablation-runner tests failed during collection because execution identity, payload validation, and resumable campaign interfaces did not exist.
Task 5 GREEN: 5 focused runner tests passed; 47 atomic I/O, Phase 5C analysis, engine, and memory-harness regressions passed.
Task 5: complete (commits 5d9291c..b8e12bb, tests: ./.venv/Scripts/python.exe -m pytest -q tests/test_comparative_ablation_runner.py tests/test_simulation_atomic_io.py tests/test_phase5c_seed_stability.py tests/test_simulation_engine.py tests/test_simulation_performance_verification.py --basetemp .pytest-tmp/comparative-task5-done → 47 passed in 8.58s)
Task 6 RED: reporting tests failed during collection because summary, capability, report, and top-level runner interfaces did not exist.
Task 6 GREEN: 5 focused reporting tests passed; all 44 comparative tests passed with 1 sandbox hard-link skip.
Task 6: complete (commits b8e12bb..0696168, tests: ./.venv/Scripts/python.exe -m pytest -q tests/test_comparative_evaluation_config.py tests/test_simulation_delivery_state_ablation.py tests/test_comparative_cohort_baseline.py tests/test_comparative_phase5d_reuse.py tests/test_comparative_ablation_runner.py tests/test_comparative_evaluation_reporting.py --basetemp .pytest-tmp/comparative-task6-done → 45 passed in 8.74s)
Task 7 RED: canonical assembly failed after validating all 150 atomic ablation payloads because the dataframe atomic writer was not imported; a focused end-to-end output test reproduced the NameError.
Task 7 GREEN: all 150 valid ablation payloads resumed with zero simulator reruns and zero failures; 150 protected Phase 5D rows reconciled with zero reruns; canonical summaries, capability table, manifest, and report generated atomically; protected before/after hashes matched.
Task 7 verification: focused comparative suite → 45 passed, 1 sandbox hard-link skip in 9.90s; unrestricted complete suite → 899 passed, 98 warnings in 476.13s.
