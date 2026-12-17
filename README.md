
# S&P 500 Daily Price Range Analysis

**MATH 350 — Multiple Linear Regression Group Project**

**Authors:** Nathan Fairhurst, Aleksandre Japaridze, and Dave Thomas

### [View Our Interactive Streamlit Dashboard](https://math-350-stock-market-volatility-analysis.streamlit.app/)

## Project Overview

This project investigates how average daily stock price ranges differ across weekdays and the 11 sectors of the S&P 500.

Our primary research question was whether certain weekdays experience larger average price movements and whether these patterns differ across sectors. We also investigated how price-range trends have changed over time.

We used multiple linear regression to identify broad statistical patterns rather than predict individual stock prices.

## Dataset and Methodology

We obtained historical S&P 500 stock data from Kaggle, containing approximately 2.96 million stock-price observations and information on 503 companies.

We cleaned the data, calculated daily price range percentages, and aggregated observations by sector, weekday, and year.

Daily price range was calculated as:

$$
\text{Daily Price Range Percentage} = \frac{\text{High} - \text{Low}}{\text{Open}} \times 100
$$

Our final dataset contained **1,375 observations**:

- **Training data:** 1,320 observations (2001–2024)
- **Testing data:** 55 observations (2025)

Our regression analysis considered weekday, sector, year, previous-year trading volume, and interaction effects.

We also investigated a reciprocal transformation and sector-specific historical trends.

## Key Findings

| Variable | p-value | Result |
|---|---:|---|
| Sector | < 0.001 | Significant |
| Weekday | 0.2102 | Not significant |
| Weekday × Sector | ≈ 1.000 | Not significant |
| Sector × Year | < 0.001 | Significant |

Our original regression found statistically significant differences across sectors, but not across weekdays or weekday-by-sector interactions.

We also found that historical price-range trends differed significantly between sectors.

## 2025 Prediction Results

We evaluated four regression models using the 2025 testing data.

| Model | RMSE |
|---|---:|
| **Original Regression** | **0.471** |
| Reciprocal Regression | 0.476 |
| Original + Sector × Year | 0.555 |
| Reciprocal + Sector × Year | 0.498 |

The **original regression had the lowest prediction error**, with an RMSE of approximately 0.471 percentage points.

Adding more complex interactions did not improve prediction accuracy on the 2025 data.

## Limitations

Our analysis used aggregated sector-level observations rather than individual-stock time series. Daily high–low price range is also not the same as traditional return-based volatility.

Regression diagnostics identified violations of normality and constant-variance assumptions, so statistical significance results should be interpreted cautiously.

## Conclusion

Our results suggest that market sector and historical trends play a more significant role than weekday patterns in explaining average daily price ranges.

The original regression also performed best when predicting the 2025 observations.

For additional information, visualizations, statistical tests, and model comparisons, visit our [interactive Streamlit dashboard](https://math-350-stock-market-volatility-analysis.streamlit.app/).
