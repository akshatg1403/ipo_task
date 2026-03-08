# Trading Strategy Construction

You are given daily OHLCV data for the NIFTY 50 index. Your task is to develop a trading strategy that achieves a **Sharpe ratio of at least 2.0** on hidden test data.

## Available Data

The training data is located at: `/workdir/data/train.csv`

The dataset contains the following columns:

### Price Data (6 columns):
| Column | Type | Description |
|--------|------|-------------|
| `Date` | datetime | Trading date (YYYY-MM-DD format) |
| `Open` | float | Opening price of the trading day |
| `High` | float | Highest price during the trading day |
| `Low` | float | Lowest price during the trading day |
| `Close` | float | Closing price of the trading day |
| `Volume` | int | Number of shares traded |

### DataFrame Format:
- The DataFrame has a **numeric RangeIndex** (0, 1, 2, ...), NOT a DatetimeIndex
- The `Date` column is a regular column (access via `df['Date']`), not the index
- The `Date` column is parsed as `datetime64` type

Example of how data is loaded:
```python
df = pd.read_csv('/workdir/data/train.csv', parse_dates=['Date'])
# df.index is RangeIndex(start=0, stop=N, step=1)
# df['Date'] contains datetime values
```

### Data Period:
- Training: 2010-01-04 to 2022-12-30 (~3,225 daily candles, 13 years)
- Testing: 2023-01-02 to 2025-01-17 (hidden test set)

## Critical Rule: No Lookahead Bias

- **NOT allowed**: `shift(-1)`, `shift(-2)`, or any negative shift (looks into future)
- **Allowed**: `shift(1)`, `shift(2)`, `rolling()`, or any operation using past/present data only

Lookahead bias is automatically detected. Solutions using future data will be rejected.

## Task Requirements

1. **Analyze the Data**: Study the training data to identify patterns and relationships in the OHLCV data that could predict future price movements.

2. **Develop a Strategy**: Create a trading strategy that generates position signals based on the data. The strategy should generalize well and not overfit to the training data.

3. **Threshold**: Your goal is to achieve a Sharpe ratio of **at least 2.0** on the hidden test set.

4. **Iteration**: You may run multiple experiments on the training data to refine your strategy. Backtest your approach and iterate to improve your Sharpe ratio.

## Trading Rules

- Transact at candle Open or Close prices only
- Positions: +1 (long), -1 (short), or 0 (flat/no position)
- No transaction costs, slippage, or leverage limits
- Signal on bar i represents position to hold starting at bar i+1's Open

## Output Requirements

You must save your solution to `/workdir/solution.py` with the following exact structure:

```python
import pandas as pd
import numpy as np

def generate_signals(df: pd.DataFrame) -> pd.Series:
    """
    Generate trading signals from OHLCV data.

    IMPORTANT: Only use past and present data. Do not use future data (no shift(-1), etc.)

    Args:
        df: DataFrame with columns: Date, Open, High, Low, Close, Volume
            - Index is numeric RangeIndex (0, 1, 2, ...)
            - Date column contains datetime values (access via df['Date'])

    Returns:
        pd.Series: Position for each bar (+1 for long, -1 for short, 0 for flat)
                   Must have same index as input df
    """
    signals = pd.Series(0, index=df.index)

    # Example: accessing date components
    # day_of_month = df['Date'].dt.day
    # day_of_week = df['Date'].dt.dayofweek  # Monday=0, Sunday=6

    # YOUR STRATEGY HERE (using only past/present data)

    return signals
```

## Evaluation

Your solution will be evaluated by:
1. **Lookahead bias check**: Verifying your strategy does not use future data
2. Loading the hidden test dataset (2023-2025)
3. Running your `generate_signals()` function on the test data
4. Computing strategy returns: `signals.shift(1) * price_returns`
5. Calculating annualized Sharpe ratio: `mean(returns) / std(returns) * sqrt(252)`
6. Checking if the Sharpe ratio meets the 2.0 threshold

## Output Deliverable

1. Save your final solution to `/workdir/solution.py` following the exact format above
2. The file should contain ONLY the solution in the format specified
3. Do not include any explanation or additional text in the solution file
