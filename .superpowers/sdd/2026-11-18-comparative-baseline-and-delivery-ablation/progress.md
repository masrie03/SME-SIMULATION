# SDD ledger — comparative baseline and delivery-state ablation

Task 1 RED: `tests/test_comparative_evaluation_config.py` failed during collection because `sme_sim.simulation.comparative_evaluation` did not exist.
Task 1 GREEN: 12 passed, 1 hard-link skip; relevant configuration/integrity regression 51 passed, 3 hard-link skips.
Task 1: complete (commits caa07f9..7741370, tests: ./.venv/Scripts/python.exe -m pytest -q tests/test_comparative_evaluation_config.py tests/test_simulation_handoff.py tests/test_phase5_experiment_config.py tests/test_phase5f_synthesis.py --basetemp .pytest-tmp/comparative-task1-done → 54 passed in 5.97s)
Task 2 RED: delivery-ablation tests failed during collection because the explicit evaluation seam and field-specific policy did not exist.
Task 2 GREEN: 15 focused engine/ablation tests passed; the wider state, delivery, replay, mechanism, Phase 5C, and Phase 5D regression command exited 0.
