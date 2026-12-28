import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import wilcoxon, rankdata, spearmanr
from statsmodels.stats.multitest import multipletests

# Path Configuration - Robust management of relative paths
# This script is located in src/statistical_analysis/
# The project's base path is two levels above.
SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR = SCRIPT_DIR.parent.parent
RESULTS_DIR = BASE_DIR / "results" / "revision"
# Results and ranking of the first version of the paper, only for comparison
ORIGINAL_RESULTS = BASE_DIR / "results" / "results.csv"
ORIGINAL_ANALYSIS = BASE_DIR / "results" / "fade_analysis.csv"

MAIN_SEED = 42
THRESHOLDS = [10, 20, 30]  # "fragile" = top X% of each dataset; the paper uses 20
CONFIG = ['dataset', 'column', 'mutation_type']

# Only these symptoms enter the CFS. The distributional ones (Gini, entropy, Simpson, imbalance
# ratio, kurtosis, skewness) change by construction when a feature is mutated.
FAIRNESS_SYMPTOMS = ['Mutual Information', 'Kendall Tau', 'Data Statistical Parity',
                     'Unprivileged Positive Probability', 'Privileged Positive Probability',
                     'Unprivileged Group Unbalance', 'Privileged Group Unbalance']


def load_results():
    """Load results/revision/seed_<seed>/results_*.csv for every seed."""
    frames = []
    for path in sorted(RESULTS_DIR.glob("seed_*/results_*.csv")):
        frames.append(pd.read_csv(path).assign(seed=int(path.parent.name.removeprefix("seed_"))))
    if not frames:
        raise SystemExit(f"No results in {RESULTS_DIR}. Run `python main.py --paper` first.")
    return pd.concat(frames, ignore_index=True)


def compute_scores(df):
    """One row per seed and configuration, with the CFS and the values used to study it."""
    keys = ['seed'] + CONFIG
    df = df.assign(abs_pct_change=df['symptom_percent_change'].abs())
    fairness = df[df['symptom_name'].isin(FAIRNESS_SYMPTOMS)]
    baseline = df.pivot_table(index=keys, columns='symptom_name', values='pre_symptom_value')
    scores = pd.DataFrame({
        # Composite Fragility Score: mean absolute change of the fairness symptoms
        'CFS_Score': fairness.groupby(keys)['symptom_abs_difference'].mean(),
        # First version of the score: mean percentage change of all symptoms
        'CFS_Original': df.groupby(keys)['abs_pct_change'].mean(),
        'Baseline_IR': baseline['Imbalance Ratio'],
        'Baseline_DSP': baseline['Data Statistical Parity'],
    })
    # Without two groups of at least 30 rows there is no fairness to measure
    return scores.dropna(subset=['Baseline_DSP']).reset_index()


def in_top(scores, column, percent):
    """True for the configurations in the top `percent`% of their dataset, within each seed."""
    limit = scores.groupby(['seed', 'dataset'])[column].transform(lambda x: x.quantile(1 - percent / 100))
    return scores[column] > limit


def main():
    print("="*80)
    print("   FADE - FRAGILITY ANALYSIS (RQ1)")
    print("="*80)

    # 1. Data Loading
    all_runs = load_results()
    seeds = sorted(all_runs['seed'].unique())
    if MAIN_SEED not in seeds:
        raise SystemExit(f"The run with the main seed ({MAIN_SEED}) is missing.")
    configurations = all_runs.drop_duplicates(['seed'] + CONFIG).groupby('seed').size()
    print(f"Configurations per seed: {configurations.to_dict()}")
    if configurations.nunique() > 1:
        print("WARNING: the seeds do not cover the same configurations. Some runs are incomplete.")

    # 2. Composite Fragility Score (CFS) and fragile configurations
    scores = compute_scores(all_runs)
    for percent in THRESHOLDS:
        scores[f'Top_{percent}'] = in_top(scores, 'CFS_Score', percent)
    scores['Top_20_Original_CFS'] = in_top(scores, 'CFS_Original', 20)

    # 3. The paper uses the main seed. The other seeds tell how often each configuration comes back.
    ranking = scores[scores['seed'] == MAIN_SEED].set_index(CONFIG).drop(columns='seed')
    checks = scores[scores['seed'] != MAIN_SEED]
    ranking['Check_Runs_In_Top_20'] = checks.groupby(CONFIG)['Top_20'].sum()
    ranking = ranking.sort_values(['dataset', 'CFS_Score'], ascending=[True, False])

    # 4. Output and Saving
    def features(mask):
        return set(ranking[mask].index.droplevel('mutation_type'))

    fragile = ranking[ranking['Top_20']]
    print(f"\n>>> {len(ranking)} configurations, {len(fragile)} fragile (top 20%)")
    print(fragile[['CFS_Score', 'Check_Runs_In_Top_20']].round(4).to_string())

    print("\n[Thresholds]")
    for percent in THRESHOLDS:
        mask = ranking[f'Top_{percent}']
        print(f"  top {percent}%: {mask.sum()} configurations, {len(features(mask))} features")

    n_checks = len(seeds) - 1
    print(f"\n[Stability] fragile configurations by number of check runs (out of {n_checks}) that confirm them:")
    print("  ", fragile['Check_Runs_In_Top_20'].value_counts().sort_index(ascending=False).to_dict())

    by_seed = scores.pivot_table(index=CONFIG, columns='seed', values='CFS_Score')
    rho = by_seed.corr(method='spearman')[MAIN_SEED].drop(MAIN_SEED)
    print(f"  Spearman correlation of the CFS with the main run: mean {rho.mean():.2f}, by seed {rho.round(2).to_dict()}")

    print("\n[New vs first CFS]")
    same_run = features(ranking['Top_20_Original_CFS'])
    print(f"  first CFS on these runs: {len(same_run & features(ranking['Top_20']))} "
          f"of its {len(same_run)} features stay fragile")
    if ORIGINAL_ANALYSIS.exists():
        original = pd.read_csv(ORIGINAL_ANALYSIS)
        original = original[original['Is_High_Risk']]
        original = set(zip(original['Dataset'], original['Feature']))
        print(f"  first version of the paper: {len(original & features(ranking['Top_20']))} "
              f"of its {len(original)} features stay fragile")

    print("\n[Spearman correlation with the baseline]")
    for score in ['CFS_Score', 'CFS_Original']:
        for base in ['Baseline_IR', 'Baseline_DSP']:
            r = spearmanr(ranking[score], ranking[base])
            print(f"  {score} ~ {base}: rho={r.statistic:.2f}, p={r.pvalue:.3g}")
    if ORIGINAL_RESULTS.exists():
        first = pd.read_csv(ORIGINAL_RESULTS)
        first_cfs = first['symptom_percent_change'].abs().groupby([first[c] for c in CONFIG]).mean()
        own = first[first['column'] == first['sensitive_attr_analyzed']]
        for symptom in ['Imbalance Ratio', 'Data Statistical Parity']:
            base = own[own['symptom_name'] == symptom].set_index(CONFIG)['pre_symptom_value']
            r = spearmanr(first_cfs, base.reindex(first_cfs.index))
            print(f"  first version of the paper, CFS ~ {symptom}: rho={r.statistic:.2f}, p={r.pvalue:.3g}")

    analysis_output = RESULTS_DIR / 'fade_analysis.csv'
    ranking.reset_index().to_csv(analysis_output, index=False)
    print(f"\n>>> Saved '{analysis_output}'")

    # Symptom sensitivity, on the main seed
    df = all_runs[all_runs['seed'] == MAIN_SEED]

    # -------------------------------------------------------------------------
    # 5. Symptom Sensitivity Analysis (RQ1 Part A)
    # -------------------------------------------------------------------------
    print("\n[Analysis] Running Symptom Sensitivity Analysis (Wilcoxon + Effect Size)...")
    
    def calculate_rank_biserial(pre, post):
        diffs = np.array(post) - np.array(pre)
        diffs = diffs[diffs != 0]
        if len(diffs) == 0: return 0.0
        n = len(diffs)
        ranks = rankdata(np.abs(diffs))
        pos_sum = np.sum(ranks[diffs > 0])
        neg_sum = np.sum(ranks[diffs < 0])
        return (pos_sum - neg_sum) / (n * (n + 1) / 2)

    symptom_stats = []
    unique_symptoms = df['symptom_name'].unique()

    for sym in unique_symptoms:
        sub_df = df[df['symptom_name'] == sym].copy()
        pre = sub_df['pre_symptom_value'].values
        post = sub_df['post_symptom_value'].values
        
        if np.any(pre != post):
            w_stat, p_val = wilcoxon(pre, post)
            effect_size = calculate_rank_biserial(pre, post)
            diffs = post - pre
            pos_count = np.sum(diffs > 1e-9)
            neg_count = np.sum(diffs < -1e-9)
            
            if pos_count > neg_count * 1.5: trend = "Increase"
            elif neg_count > pos_count * 1.5: trend = "Decrease"
            else: trend = "Mixed"
        else:
            p_val, effect_size, trend = 1.0, 0.0, "Stable"

        symptom_stats.append({
            'Symptom': sym,
            'Wilcoxon_p': p_val,
            'Effect_Size_r': effect_size,
            'Trend': trend,
            'Non_Zero_Count': np.sum(pre != post)
        })

    sym_df = pd.DataFrame(symptom_stats)
    
    if not sym_df.empty:
        reject, p_adj, _, _ = multipletests(sym_df['Wilcoxon_p'], alpha=0.05, method='fdr_bh')
        sym_df['p_adj'] = p_adj
        sym_df['Significant'] = p_adj < 0.05
    
    sym_df = sym_df.sort_values(by='p_adj')

    # Saving to RESULTS_DIR
    symptom_output = RESULTS_DIR / 'symptom_sensitivity_results.csv'
    sym_df.to_csv(symptom_output, index=False)
    print(f">>> Saved '{symptom_output}'")
    
    print("\nTop 10 Symptom Sensitivity Results:")
    print(sym_df[['Symptom', 'p_adj', 'Effect_Size_r', 'Trend']].head(10).to_string())
    print("-" * 80)

if __name__ == "__main__":
    main()