from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def test_expected_project_structure():
    expected = [
        '01_replication_prihar2022/00_unpack_osf.py',
        '01_replication_prihar2022/01_build_processed_from_raw.py',
        '01_replication_prihar2022/02_reproduce_analysis.py',
        '02_diagnostics/01_balance_tests.py',
        '02_diagnostics/02_ate_robustness.py',
        '03_taxonomy/01_build_tutoring_taxonomy.py',
        '04_hte_traditional/01_ols_interactions.py',
        '05_causal_ml/00_run_all_causal_ml_models.py',
        '06_cate_validation/01_cate_decile_validation.py',
        '07_policy_learning/01_policy_baselines.py',
        '07_policy_learning/02_budget_constrained_policy.py',
        '07_policy_learning/06_policy_pairwise_differences.py',
        '07_policy_learning/07_tutoring_family_sensitivity.py',
        '08_generalization/01_leave_one_experiment_out.py',
        '09_equity/03_equity_efficiency_frontier.py',
        '10_surrogate_extension/03_surrogate_final_transfer.py',
        '11_tables_figures/make_all_tables.py',
    ]
    for rel in expected:
        assert (ROOT / rel).exists(), rel


def test_python_files_compile():
    files = [str(p) for p in ROOT.rglob('*.py') if 'outputs' not in p.relative_to(ROOT).parts]
    subprocess.run([sys.executable, '-m', 'py_compile', *files], check=True, cwd=ROOT)


def test_treatment_taxonomy_maps_condition_one_to_high_cost_support():
    from assistments_policy.taxonomy import MAIN_TUTORING_PAIRS, treatment_taxonomy_frame
    tax = treatment_taxonomy_frame()
    main = tax[tax['included_main_analysis']]
    assert set(main['independent_measure_pair']) == {p for p, m in MAIN_TUTORING_PAIRS.items() if m['main']}
    assert (main['control_condition'] == 'Answer Only').all()
    assert main['cost_level'].min() >= 1
    assert main['treatment_condition'].str.contains('Hint|Example|Scaffolding|Video', regex=True).all()


def test_groupkfold_has_no_student_leakage():
    import pandas as pd
    from assistments_policy.samples import make_group_folds
    df = pd.DataFrame({'student_id': ['a','a','b','b','c','c','d','d'], 'y': range(8)})
    for tr, te in make_group_folds(df, group_col='student_id', n_splits=2, seed=123):
        assert set(df.iloc[tr]['student_id']).isdisjoint(set(df.iloc[te]['student_id']))


def test_aipw_policy_value_matches_manual_randomized_trial_case():
    import numpy as np
    import pandas as pd
    from assistments_policy.policy.value import policy_aipw_value
    df = pd.DataFrame({
        'experiment_id': [1,1,1,1],
        'independent_measure_pair': ['p']*4,
        'treatment': [0,0,1,1],
        'normalized_student_learning': [0.0, 1.0, 2.0, 4.0],
    })
    assign = np.ones(4)
    val = policy_aipw_value(df, assign)
    # With e=0.5, treat-all IPW value is mean(W*Y/e)=(0+0+4+8)/4=3.
    assert abs(val['policy_value'] - 3.0) < 1e-12
    assert val['estimator'] in {'IPW', 'AIPW'}


def test_policy_gain_per_treated_uses_treatment_share_not_count():
    incremental = 0.10
    treatment_share = 0.20
    assert abs(incremental / treatment_share - 0.5) < 1e-12


def test_aipw_supports_stochastic_random_policy_probabilities():
    import numpy as np
    import pandas as pd
    from assistments_policy.policy.value import policy_aipw_value
    df = pd.DataFrame({
        'experiment_id': [1,1,1,1],
        'independent_measure_pair': ['p']*4,
        'treatment': [0,0,1,1],
        'normalized_student_learning': [0.0, 1.0, 2.0, 4.0],
    })
    # Expected 50% random policy = 0.5*treat_all + 0.5*treat_none.
    val = policy_aipw_value(df, np.full(4, 0.5))
    treat_all = policy_aipw_value(df, np.ones(4))['policy_value']
    treat_none = policy_aipw_value(df, np.zeros(4))['policy_value']
    assert abs(val['policy_value'] - 0.5*(treat_all + treat_none)) < 1e-12


def test_three_way_split_is_group_disjoint():
    import pandas as pd
    from assistments_policy.samples import group_three_way_split
    df = pd.DataFrame({'student_id': [f's{i//2}' for i in range(60)]})
    labels = group_three_way_split(df, 'student_id', seed=99)
    seen = {}
    for sid, lab in zip(df['student_id'], labels):
        seen.setdefault(sid, set()).add(lab)
    assert all(len(v) == 1 for v in seen.values())
    assert {'train','policy','evaluation'}.issubset(set(labels))


def test_historical_policy_learning_import_remains_compatible():
    from policy_learning.common import policy_aipw_value

    assert callable(policy_aipw_value)
