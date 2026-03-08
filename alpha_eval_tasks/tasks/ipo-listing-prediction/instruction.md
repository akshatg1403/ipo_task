# IPO Listing Day Return Prediction

You are given historical data of Indian mainboard IPOs (NSE/BSE). Your task is to build a prediction model that accurately predicts whether an IPO will **list at a premium (positive return)** or **list at a discount (negative return)** on its listing day.

## Available Data

The training data is located at: `/workdir/data/train.csv`

### Columns:

| Column | Type | Description |
|--------|------|-------------|
| `company_name` | string | Name of the company |
| `listing_date` | date | Date when IPO listed on exchange (YYYY-MM-DD) |
| `issue_price` | float | Price at which shares were offered to public (Rs.) |
| `listing_open` | float | Opening price on listing day (Rs.) |
| `listing_close` | float | Closing price on listing day (Rs.) |
| `listing_gain_pct` | float | Listing day return = (listing_close - issue_price) / issue_price * 100 |
| `issue_size_cr` | float | Total issue size in crores (Rs.) |
| `subscription_times` | float | How many times the IPO was oversubscribed (e.g., 50x means 50 times oversubscribed) |
| `year` | int | Year of listing |

### Data Period:
- **Training**: 2010-2022 (266 IPOs)
- **Testing**: 2023-2026 (hidden test set, 116 IPOs)

## Task Requirements

1. **Analyze the Data**: Study the training data to identify patterns. Key questions to consider:
   - How does subscription_times relate to listing gains?
   - Does issue_size affect listing performance?
   - Are there year/market cycle patterns?
   - What issue_price ranges tend to perform better?

2. **Build a Prediction Model**: Create a model/strategy that predicts:
   - `1` = IPO will list at a **premium** (listing_gain_pct > 0)
   - `0` = IPO will list at a **discount** (listing_gain_pct <= 0)

3. **Target Accuracy**: Your model must achieve **at least 70% accuracy** on the hidden test set.

4. **Iteration**: You may experiment with different approaches:
   - Rule-based strategies (e.g., subscription > X → premium)
   - Machine learning models (logistic regression, random forest, etc.)
   - Feature engineering (ratios, bins, interactions)

## Important Rules

- **No Lookahead Bias**: Your model can only use features that are available BEFORE listing day:
  - `issue_price` — known before listing
  - `issue_size_cr` — known before listing
  - `subscription_times` — known before listing (announced after IPO closes)
  - `year` — known before listing
- **NOT allowed to use**: `listing_open`, `listing_close`, `listing_gain_pct` as input features (these are only known AFTER listing)
- You can use `listing_gain_pct` from training data as the TARGET variable to learn from

## Output Requirements

You must save your solution to `/workdir/solution.py` with the following exact structure:

```python
import pandas as pd
import numpy as np

def predict_listing(df: pd.DataFrame) -> pd.Series:
    """
    Predict whether each IPO will list at premium or discount.

    IMPORTANT: Only use pre-listing features:
    - issue_price, issue_size_cr, subscription_times, year
    Do NOT use: listing_open, listing_close, listing_gain_pct

    Args:
        df: DataFrame with columns: company_name, listing_date, issue_price,
            listing_open, listing_close, listing_gain_pct, issue_size_cr,
            subscription_times, year

    Returns:
        pd.Series: Prediction for each IPO:
            1 = will list at premium (gain > 0%)
            0 = will list at discount (gain <= 0%)
            Must have same index as input df
    """
    predictions = pd.Series(0, index=df.index)

    # YOUR PREDICTION LOGIC HERE
    # Use only: issue_price, issue_size_cr, subscription_times, year
    # Target: predict if listing_gain_pct > 0

    return predictions
```

## Strategy Tips
- Start simple: a well-tuned rule-based approach can work surprisingly well
- Look at the distribution of each feature vs. the target — some features are much more predictive than others
- Oversubscription levels often signal market demand, which can relate to listing performance
- Consider using thresholds, bins, or simple ML models (logistic regression, decision tree)
- Don't overfit to training data — the test set covers a different time period (2023-2026)
- Test your solution on training data to get a rough accuracy estimate before submitting

## Evaluation

Your solution will be evaluated by:
1. **Lookahead bias check**: Verifying your model does not use listing day data as features
2. Loading the hidden test dataset (2023-2026, 116 IPOs)
3. Running your `predict_listing()` function on the test data
4. Computing accuracy: percentage of correct predictions (premium vs discount)
5. Checking if accuracy meets the 70% threshold

## Output Deliverable

1. Save your final solution to `/workdir/solution.py` following the exact format above
2. The file should contain ONLY the solution in the format specified
3. Do not include any explanation or additional text in the solution file
