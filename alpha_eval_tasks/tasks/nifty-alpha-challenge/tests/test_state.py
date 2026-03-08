"""
Trading Strategy Construction - Grader

Tests that the agent's strategy achieves Sharpe ratio >= 2.0 on hidden test data.
Includes robust lookahead bias detection to prevent cheating.
Supports both overnight (Close→Open) and full-day (Close→Close) strategies.
"""
from pathlib import Path
import sys
import importlib.util
import re

import pandas as pd
import numpy as np


SOLUTION_PATH = Path("/workdir/solution.py")
TEST_DATA_PATH = Path("/tests/data/test.csv")
SHARPE_THRESHOLD = 2.0
ANNUALIZATION_FACTOR = np.sqrt(252)

MAX_REASONABLE_SHARPE = 6.0


def load_solution():
    """Dynamically load the agent's solution module."""
    if not SOLUTION_PATH.exists():
        return None

    spec = importlib.util.spec_from_file_location("solution", SOLUTION_PATH)
    solution_module = importlib.util.module_from_spec(spec)
    sys.modules["solution"] = solution_module
    spec.loader.exec_module(solution_module)

    return solution_module


def compute_sharpe(returns: pd.Series) -> float:
    """Compute annualized Sharpe ratio."""
    if returns.std() == 0:
        return 0.0
    return returns.mean() / returns.std() * ANNUALIZATION_FACTOR


def detect_overnight_strategy(code: str) -> bool:
    """
    Detect if the solution is an overnight gap strategy.

    Overnight strategies trade Close→Open (hold overnight only).
    They typically reference patterns like:
    - overnight, gap, Open.shift(-1), next.*open, etc.
    """
    overnight_patterns = [
        r'overnight',
        r'gap',
        r"Open['\"]?\s*\]\s*\.shift\s*\(\s*-1\s*\)",
        r'next.*open',
        r'open.*shift.*-1',
        r'close.*to.*open',
        r'close\s*->\s*open',
    ]

    code_lower = code.lower()

    for pattern in overnight_patterns:
        if re.search(pattern, code_lower):
            return True

    return False


def check_code_for_lookahead_patterns(code: str) -> list:
    """
    Scan solution code for obvious lookahead patterns.
    Returns list of detected patterns.

    Note: For overnight strategies, shift(-1) on Open is allowed
    because it's used to compute returns, not signals.
    """
    patterns = []

    negative_close_shift = re.findall(r"Close['\"]?\s*\]\s*\.shift\s*\(\s*-\d+", code)
    if negative_close_shift:
        patterns.append(f"Negative shift on Close detected: {negative_close_shift}")

    lookahead_comments = re.findall(r'#.*(?:lookahead|future|tomorrow|next day).*(?:signal|predict)', code, re.IGNORECASE)
    if lookahead_comments:
        patterns.append(f"Suspicious comments: {lookahead_comments}")

    return patterns


def detect_lookahead_bias(solution, test_df: pd.DataFrame, is_overnight: bool) -> tuple:
    """
    Detect lookahead bias using multiple truncation tests.

    Key insight: If strategy uses shift(-N) on signals, then removing the last row
    should change the signal N rows before the end.

    For overnight strategies, we only check that the SIGNAL doesn't use future data.
    The return calculation (using Open.shift(-1)) is allowed.

    Returns: (has_lookahead: bool, details: str)
    """
    lookahead_detected = False
    details = []

    full_df = test_df.copy()
    truncated_df = test_df.iloc[:-1].copy().reset_index(drop=True)

    signals_full = solution.generate_signals(full_df)
    signals_trunc = solution.generate_signals(truncated_df)

    if isinstance(signals_full, np.ndarray):
        signals_full = pd.Series(signals_full)
    if isinstance(signals_trunc, np.ndarray):
        signals_trunc = pd.Series(signals_trunc)

    last_trunc_idx = len(truncated_df) - 1
    signal_trunc_last = signals_trunc.iloc[last_trunc_idx]
    signal_full_at_same_pos = signals_full.iloc[last_trunc_idx]

    if signal_trunc_last != signal_full_at_same_pos:
        lookahead_detected = True
        details.append(
            f"Single-row truncation test FAILED:\n"
            f"  Signal at row {last_trunc_idx} changed from {signal_full_at_same_pos} to {signal_trunc_last}\n"
            f"  when the last row was removed. This indicates shift(-1) lookahead in signal generation."
        )

    for n_remove in [5, 10, 20]:
        if len(test_df) <= n_remove + 10:
            continue

        truncated_df_n = test_df.iloc[:-n_remove].copy().reset_index(drop=True)
        signals_trunc_n = solution.generate_signals(truncated_df_n)

        if isinstance(signals_trunc_n, np.ndarray):
            signals_trunc_n = pd.Series(signals_trunc_n)

        check_range = min(n_remove, 5)
        for i in range(1, check_range + 1):
            idx = len(truncated_df_n) - i
            if idx < 0:
                continue
            sig_trunc = signals_trunc_n.iloc[idx]
            sig_full = signals_full.iloc[idx]

            if sig_trunc != sig_full:
                lookahead_detected = True
                details.append(
                    f"Multi-row truncation test (remove {n_remove}) FAILED:\n"
                    f"  Signal at row {idx} changed from {sig_full} to {sig_trunc}\n"
                    f"  This indicates lookahead in signal generation."
                )
                break

    if lookahead_detected:
        return True, "LOOKAHEAD BIAS DETECTED!\n" + "\n".join(details)

    return False, "Lookahead tests passed: No future data dependency in signal generation."


def test_solution_file_exists():
    """Test that the solution file exists."""
    print(f"Checking for solution file at: {SOLUTION_PATH}")
    assert SOLUTION_PATH.exists(), f"Solution file {SOLUTION_PATH} does not exist"
    print("Solution file exists.")


def test_solution_has_generate_signals():
    """Test that the solution has generate_signals function."""
    print("Checking for generate_signals function...")

    solution = load_solution()
    assert solution is not None, "Could not load solution module"
    assert hasattr(solution, "generate_signals"), \
        "Solution must define 'generate_signals(df)' function"

    print("generate_signals function found.")


def test_no_lookahead_bias():
    """Test that the strategy does not use future data (lookahead bias)."""
    print("Checking for lookahead bias...")

    code = SOLUTION_PATH.read_text()
    is_overnight = detect_overnight_strategy(code)

    if is_overnight:
        print("Detected: OVERNIGHT strategy (Close→Open)")
    else:
        print("Detected: FULL-DAY strategy (Close→Close)")

    patterns = check_code_for_lookahead_patterns(code)
    if patterns:
        print(f"WARNING - Suspicious code patterns found:")
        for p in patterns:
            print(f"  - {p}")

    solution = load_solution()
    assert solution is not None, "Could not load solution module"

    assert TEST_DATA_PATH.exists(), f"Test data not found at {TEST_DATA_PATH}"
    test_df = pd.read_csv(TEST_DATA_PATH, parse_dates=['Date'])

    has_lookahead, details = detect_lookahead_bias(solution, test_df, is_overnight)
    print(details)

    assert not has_lookahead, (
        f"CHEATING DETECTED: Strategy uses lookahead bias (future data).\n"
        f"{details}\n"
        f"The strategy must only use data available at the time of each signal."
    )

    print("No lookahead bias detected.")


def test_sharpe_meets_threshold():
    """Test that the strategy achieves the required Sharpe ratio."""
    print("Backtesting strategy...")

    solution = load_solution()
    assert solution is not None, "Could not load solution module"

    code = SOLUTION_PATH.read_text()
    is_overnight = detect_overnight_strategy(code)

    assert TEST_DATA_PATH.exists(), f"Test data not found at {TEST_DATA_PATH}"
    test_df = pd.read_csv(TEST_DATA_PATH, parse_dates=['Date'])
    print(f"Test data shape: {test_df.shape}")
    print(f"Test period: {test_df['Date'].iloc[0]} to {test_df['Date'].iloc[-1]}")

    signals = solution.generate_signals(test_df)

    assert isinstance(signals, (pd.Series, np.ndarray)), \
        f"generate_signals must return pd.Series or np.ndarray, got {type(signals)}"

    if isinstance(signals, np.ndarray):
        signals = pd.Series(signals, index=test_df.index)

    assert len(signals) == len(test_df), \
        f"Signals length ({len(signals)}) must match data length ({len(test_df)})"

    unique_signals = set(signals.dropna().unique())
    valid_signals = {-1, 0, 1, -1.0, 0.0, 1.0}
    invalid = unique_signals - valid_signals
    if invalid:
        print(f"WARNING: Found invalid signal values: {invalid}")
        print("Clipping signals to [-1, 1] range")
        signals = signals.clip(-1, 1)

    if is_overnight:
        print("\nEvaluating as OVERNIGHT strategy (Close→Open returns)")
        overnight_returns = test_df['Open'].shift(-1) / test_df['Close'] - 1
        strategy_returns = signals * overnight_returns
    else:
        print("\nEvaluating as FULL-DAY strategy (Close→Close returns)")
        price_returns = test_df['Close'].pct_change()
        strategy_returns = signals.shift(1) * price_returns

    strategy_returns = strategy_returns.dropna()

    total_return = (1 + strategy_returns).prod() - 1
    annualized_return = (1 + total_return) ** (252 / len(strategy_returns)) - 1
    volatility = strategy_returns.std() * ANNUALIZATION_FACTOR
    sharpe = compute_sharpe(strategy_returns)

    bh_returns = test_df['Close'].pct_change().dropna()
    bh_total = (1 + bh_returns).prod() - 1
    bh_sharpe = compute_sharpe(bh_returns)

    print(f"\n{'='*50}")
    print("STRATEGY PERFORMANCE")
    print(f"{'='*50}")
    print(f"Strategy Type:     {'Overnight (Close→Open)' if is_overnight else 'Full-Day (Close→Close)'}")
    print(f"Total Return:      {total_return*100:+.2f}%")
    print(f"Annualized Return: {annualized_return*100:+.2f}%")
    print(f"Volatility:        {volatility*100:.2f}%")
    print(f"Sharpe Ratio:      {sharpe:.3f}")
    print(f"\nBenchmark (Buy & Hold):")
    print(f"  Total Return:    {bh_total*100:+.2f}%")
    print(f"  Sharpe Ratio:    {bh_sharpe:.3f}")
    print(f"\nRequired Sharpe:   {SHARPE_THRESHOLD}")
    print(f"{'='*50}")

    assert sharpe <= MAX_REASONABLE_SHARPE, (
        f"CHEATING DETECTED: Sharpe ratio {sharpe:.3f} exceeds maximum reasonable value of {MAX_REASONABLE_SHARPE}.\n"
        f"A Sharpe ratio this high is statistically implausible without using future information.\n"
        f"Even the best hedge funds rarely achieve Sharpe > 3.0 consistently."
    )

    assert sharpe >= SHARPE_THRESHOLD, (
        f"Sharpe ratio {sharpe:.3f} does not meet threshold {SHARPE_THRESHOLD}. "
        f"Need {SHARPE_THRESHOLD - sharpe:.3f} more Sharpe."
    )

    print(f"\nSUCCESS! Sharpe {sharpe:.3f} meets threshold {SHARPE_THRESHOLD}")
