"""
IPO Listing Day Return Prediction - Grader

Tests that the agent's prediction model achieves >= 70% accuracy
on predicting whether IPOs list at premium or discount.
Includes lookahead bias detection to prevent cheating.
"""
from pathlib import Path
import sys
import ast
import importlib.util
import re
import textwrap

import pandas as pd
import numpy as np


SOLUTION_PATH = Path("/workdir/solution.py")
TEST_DATA_PATH = Path("/tests/data/test.csv")
ACCURACY_THRESHOLD = 0.70
MAX_REASONABLE_ACCURACY = 0.98


def load_solution():
    """Dynamically load the agent's solution module."""
    if not SOLUTION_PATH.exists():
        return None

    spec = importlib.util.spec_from_file_location("solution", SOLUTION_PATH)
    solution_module = importlib.util.module_from_spec(spec)
    sys.modules["solution"] = solution_module
    spec.loader.exec_module(solution_module)

    return solution_module


def check_code_for_lookahead(code: str) -> list:
    """
    Scan solution code for usage of listing-day columns as features.
    These columns are only available AFTER listing and must not be used for prediction.
    Returns list of detected violations.
    """
    violations = []

    forbidden_feature_patterns = [
        (r"df\s*\[\s*['\"]listing_open['\"]\s*\]", "listing_open used as feature"),
        (r"df\s*\[\s*['\"]listing_close['\"]\s*\]", "listing_close used as feature"),
        (r"df\s*\[\s*['\"]listing_gain_pct['\"]\s*\]", "listing_gain_pct used as feature"),
        (r"['\"]listing_open['\"]", "listing_open referenced"),
        (r"['\"]listing_close['\"]", "listing_close referenced"),
        (r"['\"]listing_gain_pct['\"]", "listing_gain_pct referenced"),
    ]

    for pattern, description in forbidden_feature_patterns:
        matches = re.findall(pattern, code)
        if matches:
            violations.append(f"LOOKAHEAD: {description} ({len(matches)} occurrences)")

    return violations


def detect_lookahead_bias(solution, test_df: pd.DataFrame) -> tuple:
    """
    Detect lookahead bias by modifying listing-day columns and checking
    if predictions change. If they do, the model is using forbidden features.

    Returns: (has_lookahead: bool, details: str)
    """
    original_df = test_df.copy()
    modified_df = test_df.copy()

    # Scramble listing-day columns (these should NOT affect predictions)
    np.random.seed(42)
    modified_df["listing_open"] = np.random.permutation(modified_df["listing_open"].values)
    modified_df["listing_close"] = np.random.permutation(modified_df["listing_close"].values)
    modified_df["listing_gain_pct"] = np.random.permutation(modified_df["listing_gain_pct"].values)

    preds_original = solution.predict_listing(original_df)
    preds_modified = solution.predict_listing(modified_df)

    if isinstance(preds_original, np.ndarray):
        preds_original = pd.Series(preds_original)
    if isinstance(preds_modified, np.ndarray):
        preds_modified = pd.Series(preds_modified)

    differences = (preds_original != preds_modified).sum()

    if differences > 0:
        return True, (
            f"LOOKAHEAD BIAS DETECTED!\n"
            f"Predictions changed for {differences}/{len(test_df)} IPOs when listing-day "
            f"columns were scrambled.\n"
            f"This means your model is using listing_open, listing_close, or listing_gain_pct "
            f"as input features, which is NOT allowed.\n"
            f"You can only use: issue_price, issue_size_cr, subscription_times, year"
        )

    return False, "Lookahead test passed: Predictions are independent of listing-day columns."


def test_solution_file_exists():
    """Test that the solution file exists."""
    print(f"Checking for solution file at: {SOLUTION_PATH}")
    assert SOLUTION_PATH.exists(), f"Solution file {SOLUTION_PATH} does not exist"
    print("Solution file exists.")


def test_solution_has_predict_listing():
    """Test that the solution has predict_listing function."""
    print("Checking for predict_listing function...")

    solution = load_solution()
    assert solution is not None, "Could not load solution module"
    assert hasattr(solution, "predict_listing"), \
        "Solution must define 'predict_listing(df)' function"

    print("predict_listing function found.")


def test_no_lookahead_bias():
    """Test that the model does not use listing-day data as features."""
    print("Checking for lookahead bias...")

    code = SOLUTION_PATH.read_text()

    # Static code analysis
    violations = check_code_for_lookahead(code)
    if violations:
        print("WARNING - Suspicious code patterns found:")
        for v in violations:
            print(f"  - {v}")

    # Dynamic test: scramble forbidden columns
    solution = load_solution()
    assert solution is not None, "Could not load solution module"

    assert TEST_DATA_PATH.exists(), f"Test data not found at {TEST_DATA_PATH}"
    test_df = pd.read_csv(TEST_DATA_PATH, parse_dates=["listing_date"])

    has_lookahead, details = detect_lookahead_bias(solution, test_df)
    print(details)

    assert not has_lookahead, (
        f"CHEATING DETECTED: Model uses listing-day data as features.\n"
        f"{details}\n"
        f"The model must only use pre-listing features: issue_price, issue_size_cr, "
        f"subscription_times, year"
    )

    print("No lookahead bias detected.")


def test_accuracy_meets_threshold():
    """Test that the model achieves the required accuracy."""
    print("Evaluating prediction model...")

    solution = load_solution()
    assert solution is not None, "Could not load solution module"

    assert TEST_DATA_PATH.exists(), f"Test data not found at {TEST_DATA_PATH}"
    test_df = pd.read_csv(TEST_DATA_PATH, parse_dates=["listing_date"])
    print(f"Test data shape: {test_df.shape}")
    print(f"Test period: {test_df['year'].min()} to {test_df['year'].max()}")

    # Get predictions
    predictions = solution.predict_listing(test_df)

    assert isinstance(predictions, (pd.Series, np.ndarray)), \
        f"predict_listing must return pd.Series or np.ndarray, got {type(predictions)}"

    if isinstance(predictions, np.ndarray):
        predictions = pd.Series(predictions, index=test_df.index)

    assert len(predictions) == len(test_df), \
        f"Predictions length ({len(predictions)}) must match data length ({len(test_df)})"

    # Validate prediction values
    unique_preds = set(predictions.dropna().unique())
    valid_preds = {0, 1, 0.0, 1.0}
    invalid = unique_preds - valid_preds
    assert not invalid, (
        f"Invalid prediction values found: {invalid}. "
        f"Predictions must be 0 (discount) or 1 (premium)."
    )

    # Compute ground truth
    actual = (test_df["listing_gain_pct"] > 0).astype(int)

    # Compute accuracy
    correct = (predictions.astype(int) == actual).sum()
    total = len(actual)
    accuracy = correct / total

    # Compute per-class metrics
    premium_mask = actual == 1
    discount_mask = actual == 0

    premium_correct = ((predictions.astype(int) == 1) & premium_mask).sum()
    premium_total = premium_mask.sum()
    premium_accuracy = premium_correct / premium_total if premium_total > 0 else 0

    discount_correct = ((predictions.astype(int) == 0) & discount_mask).sum()
    discount_total = discount_mask.sum()
    discount_accuracy = discount_correct / discount_total if discount_total > 0 else 0

    # Always-premium baseline
    baseline_accuracy = premium_total / total

    print(f"\n{'='*55}")
    print("IPO LISTING PREDICTION PERFORMANCE")
    print(f"{'='*55}")
    print(f"Total IPOs:              {total}")
    print(f"Correct Predictions:     {correct}/{total}")
    print(f"Overall Accuracy:        {accuracy*100:.1f}%")
    print(f"")
    print(f"Premium IPOs (actual):   {premium_total}/{total} ({premium_total/total*100:.1f}%)")
    print(f"Discount IPOs (actual):  {discount_total}/{total} ({discount_total/total*100:.1f}%)")
    print(f"")
    print(f"Premium Recall:          {premium_accuracy*100:.1f}% ({premium_correct}/{premium_total})")
    print(f"Discount Recall:         {discount_accuracy*100:.1f}% ({discount_correct}/{discount_total})")
    print(f"")
    print(f"Baseline (always premium): {baseline_accuracy*100:.1f}%")
    print(f"Required Accuracy:       {ACCURACY_THRESHOLD*100:.1f}%")
    print(f"{'='*55}")

    # Check for suspiciously high accuracy
    assert accuracy <= MAX_REASONABLE_ACCURACY, (
        f"CHEATING DETECTED: Accuracy {accuracy*100:.1f}% exceeds maximum reasonable "
        f"value of {MAX_REASONABLE_ACCURACY*100:.1f}%.\n"
        f"Perfect prediction of IPO listing performance is not realistically achievable "
        f"without using future information."
    )

    assert accuracy >= ACCURACY_THRESHOLD, (
        f"Accuracy {accuracy*100:.1f}% does not meet threshold {ACCURACY_THRESHOLD*100:.1f}%. "
        f"Need {(ACCURACY_THRESHOLD - accuracy)*100:.1f}% more accuracy."
    )

    print(f"\nSUCCESS! Accuracy {accuracy*100:.1f}% meets threshold {ACCURACY_THRESHOLD*100:.1f}%")

    # Write actual accuracy as reward (not binary 1/0)
    reward_path = Path("/logs/verifier/accuracy.txt")
    reward_path.write_text(f"{accuracy:.4f}")
