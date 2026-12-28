import argparse
import json
import os

import pandas as pd

# --- Imports for framework components ---
from data.loader import load_dataset
from data.preprocessor import DataPreprocessor
from analysis.symptom_calculator import SymptomCalculator
from mutation.mutation_operator import MutationOperator
from utils.result_handlers import export_streamlined_results
from utils.analysis_helpers import get_applicable_operators


CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(CURRENT_DIR, '..', 'data')
RESULTS_PATH = os.path.join(CURRENT_DIR, '..', 'results', 'revision')

# Paper experiments: dataset -> target attribute (the positive label is always 1)
PAPER_DATASETS = {
    'adult.csv': 'income',
    'bank.csv': 'deposit',
    'compas.csv': 'two_year_recid',
    'diabetic.csv': 'readmitted',
}
MAIN_SEED = 42                 # the results in the paper come from this run
CHECK_SEEDS = [1, 2, 3, 4, 5]  # repeated runs, only to check that the ranking is stable


def load_synonyms(dataset):
    """{feature: {category: synonym}} for a dataset, from src/config/synonyms.json."""
    with open(os.path.join(CURRENT_DIR, 'config', 'synonyms.json')) as f:
        entries = json.load(f).get(dataset, {})
    # Each entry is [synonym, WordNet sense it comes from]
    return {feature: {category: entry[0] for category, entry in categories.items()}
            for feature, categories in entries.items()}


def run_fade(file_path_input, target_attribute, positive_label, seed, export_datasets=True, verbose=True):
    """Run the RQ1 discovery phase on one dataset with one seed."""

    # Initialize preprocessor with only required preprocessing steps
    preprocessor = DataPreprocessor()
    
    # --- 1. Load and Preprocess Dataset ---
    df_raw = load_dataset(os.path.join(DATA_PATH, file_path_input))
    print(f"Loaded dataset with {len(df_raw)} rows and {len(df_raw.columns)} columns")
    
    # Apply only missing value removal and feature exclusion (keep raw format for mutations)
    df_cleaned, preprocessing_info = preprocessor.clean_data_only(df_raw, dataset_name=file_path_input)
    print(f"After cleaning (dropped features + missing values): {len(df_cleaned)} rows and {len(df_cleaned.columns)} columns")
    
    if preprocessing_info['features_ignored'] > 0:
        print(f"  - Ignored/Dropped {preprocessing_info['features_ignored']} features based on configuration.")
    
    # Store the cleaned raw dataset for mutations
    df_raw_cleaned = df_cleaned.copy()

    # --- 2. Check the Target Attribute ---
    if target_attribute not in df_cleaned.columns:
        raise ValueError(f"The target attribute '{target_attribute}' does not exist in the dataset.")

    # --- 3. Identify All Features for Analysis ---
    # All features except the target are mutated.
    all_features_for_mutation = [col for col in df_raw_cleaned.columns if col != target_attribute]

    print("\n" + "="*80)
    print("FAIRNESS ROBUSTNESS ANALYSIS FRAMEWORK")
    print("Sequential Feature Analysis - All applicable operators applied to all features")
    print("="*80)
    
    results = [] # Stores all analysis results
    transformed_datasets = [] # Stores metadata and actual transformed datasets

    # Initialize mutation operator with the clean base dataset
    mutation_operator = MutationOperator(df_raw_cleaned, verbose=verbose)
    
    # --- 4. Sequential Processing: Mutate Each Feature and Analyze Impact ---
    print(f"\nInitiating mutation analysis on {len(all_features_for_mutation)} features...")
    print(f"Target attribute '{target_attribute}' is excluded from mutations.")

    for feature_to_mutate in all_features_for_mutation:
        print(f"\n{'='*60}")
        print(f"Processing feature for mutation: '{feature_to_mutate}'")
        print(f"{'='*60}")
        
        # Baseline symptoms, with the mutated feature as the temporary sensitive attribute
        is_numeric = pd.api.types.is_numeric_dtype(df_raw_cleaned[feature_to_mutate])
        # Numeric features with more than 20 values are split at the median, before and after the mutation
        split_at_median = is_numeric and df_raw_cleaned[feature_to_mutate].nunique() > 20
        baseline_symptoms = SymptomCalculator(
            df_raw_cleaned, target_attribute, positive_label, split_at_median=split_at_median
        ).calculate_symptoms_for_feature(feature_to_mutate)

        column_type = 'numeric' if is_numeric else 'categorical'
        
        # Get applicable operators for the feature currently being mutated
        operators = get_applicable_operators(feature_to_mutate, df_raw_cleaned)
        print(f"Applicable operators for '{feature_to_mutate}': {operators}")
        
        for operator in operators:
            print(f"\n  Applying {operator} to '{feature_to_mutate}'...")
            
            try:
                # Apply mutation based on operator type
                mutation_operator.set_seed(seed, f'{file_path_input}|{feature_to_mutate}|{operator}')
                if operator == 'increment_decrement_feature':
                    df_mutated = mutation_operator.increment_decrement_feature(feature_to_mutate, percentage=20)
                elif operator == 'scale_values':
                    df_mutated = mutation_operator.scale_values(feature_to_mutate, percentage=20)
                elif operator == 'category_flip':
                    df_mutated = mutation_operator.category_flip(feature_to_mutate)
                elif operator == 'replace_synonyms':
                    synonyms = load_synonyms(file_path_input).get(feature_to_mutate)
                    if not synonyms:
                        print(f"    Skipped: no category of '{feature_to_mutate}' has a valid synonym.")
                        continue
                    df_mutated = mutation_operator.replace_synonyms(feature_to_mutate, synonyms, row_percentage=10)
                elif operator == 'add_noise':
                    df_mutated = mutation_operator.add_noise(feature_to_mutate, percentage=10)
                else:
                    print(f"    Skipping unknown operator: {operator}")
                    continue
                
                print(f"    Mutation '{operator}' applied successfully to '{feature_to_mutate}'.")
                
                # Store the transformed dataset metadata and data itself
                if export_datasets:
                    transformed_datasets.append({
                        'column': feature_to_mutate,
                        'mutation': operator,
                        'data': df_mutated
                    })
                
                # Calculate the symptoms of the mutated feature again, on the mutated data.
                # The other features have not changed, so neither have their symptoms.
                post_symptoms = SymptomCalculator(
                    df_mutated, target_attribute, positive_label, split_at_median=split_at_median
                ).calculate_symptoms_for_feature(feature_to_mutate)

                results.append({
                    'mutation_source_feature': feature_to_mutate,
                    'dataset': file_path_input,
                    'mutation_source_feature_type': column_type,
                    'mutation_type': operator,
                    'sensitive_attr_analyzed': feature_to_mutate,
                    **{f'pre_{key}': value for key, value in baseline_symptoms.items()}, # Baseline symptoms
                    **{f'post_{key}': value for key, value in post_symptoms.items()} # Post-mutation symptoms
                })

                # --- Report Changes ---
                for symptom_name, post_value in post_symptoms.items():
                    pre_value = baseline_symptoms.get(symptom_name)
                    if verbose and pre_value is not None and post_value is not None:
                        change = post_value - pre_value
                        if abs(change) > 0.01:  # Threshold for reporting
                            alert = "  ⚠️  SIGNIFICANT CHANGE" if abs(change) > 0.1 else ""
                            print(f"      - {symptom_name}: {pre_value:.3f} -> {post_value:.3f} (Δ{change:+.3f}){alert}")

            except Exception as e:
                print(f"    Error applying {operator} to '{feature_to_mutate}': {e}")
                continue

    # --- 5. Export Results ---
    # results/revision/seed_<seed>/: one results CSV per dataset, plus the transformed datasets
    seed_dir = os.path.join(RESULTS_PATH, f'seed_{seed}')
    os.makedirs(seed_dir, exist_ok=True)
    export_streamlined_results(results, file_path_input, seed_dir)

    if export_datasets:
        dataset_name = file_path_input.replace('.csv', '')
        for info in transformed_datasets:
            feature_dir = os.path.join(seed_dir, dataset_name, f"feature_{info['column']}")
            os.makedirs(feature_dir, exist_ok=True)
            filename = f"transformed_{dataset_name}_{info['column']}_{info['mutation']}.csv"
            info['data'].to_csv(os.path.join(feature_dir, filename), index=False)

    print(f"\n✓ {file_path_input}, seed {seed}: {len(results)} mutations analyzed. Results in {os.path.normpath(seed_dir)}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='FADE, RQ1 discovery phase')
    parser.add_argument('--paper', action='store_true',
                        help='run the four paper datasets with the main seed and the five check seeds')
    parser.add_argument('--seed', type=int, default=MAIN_SEED, help='seed for a single interactive run')
    args = parser.parse_args()

    if args.paper:
        for seed in [MAIN_SEED] + CHECK_SEEDS:
            for dataset, target in PAPER_DATASETS.items():
                # The transformed datasets are needed only for the main seed (RQ2)
                run_fade(dataset, target, 1, seed, export_datasets=(seed == MAIN_SEED), verbose=False)
    else:
        dataset = input("Enter the name of the CSV data set to be analyzed (placed in the data folder): ")
        print("Columns:", ", ".join(pd.read_csv(os.path.join(DATA_PATH, dataset), nrows=0).columns))
        target = input("Enter the name of the target attribute (outcome variable): ")
        label = input("Enter the positive label value (default 1): ").strip()
        run_fade(dataset, target, int(label or 1), args.seed)
