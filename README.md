
# S&P 500 Daily Price Range Analysis

**MATH 350 — Multiple Linear Regression Group Project**

**Authors:** Nathan Fairhurst, Aleksandre Japaridze, and Dave Thomas

### [View Our Interactive Streamlit Dashboard](https://math-350-stock-market-volatility-analysis.streamlit.app/)

---

## Project Overview

This project investigates whether average daily stock price ranges differ across weekdays and the 11 sectors of the S&P 500.

Our original research question focused on whether certain weekdays experience larger average price movements and whether these patterns differ depending on market sector.

We also expanded our research to examine whether historical price-range trends differ across sectors.

Our objective was to identify **broad statistical patterns using multiple linear regression**, rather than forecast individual stock prices using traditional financial time-series models.

### Research Questions

1. Do average daily price ranges differ significantly across weekdays?
2. Do average daily price ranges differ significantly across market sectors?
3. Does the relationship between weekday and daily price range depend on sector?
4. Do historical daily price-range trends differ across sectors?

### Response Variable

We measured intraday price movement using:

$$
\text{Daily Price Range (\%)} = \frac{\text{High} - \text{Low}}{\text{Open}} \times 100
$$

This measures the difference between a stock's highest and lowest price during a trading day, expressed as a percentage of its opening price.

**Important:** Daily high–low price range is a proxy for intraday price movement. It is not equivalent to traditional financial volatility measured by the standard deviation of returns.

---

## Dataset

### Data Source

The original dataset was obtained from Kaggle:

[S&P 500 Stocks: 25 Years of Data (Updated Daily)](https://www.kaggle.com/datasets/darkmatternet/s-and-p-500-stocks-25-years-of-data-updated-daily)

The version downloaded for this project contained:

- **2,959,733 historical stock-price observations**
- **503 company records**
- Historical trading data from S&P 500 companies
- Company sector classifications

### Original Files

**`sp500_stocks.csv`**

Contains historical daily trading information, including:

- Trading date
- Stock ticker symbol
- Opening price
- Highest price
- Lowest price
- Trading volume

**`sp500_companies.csv`**

Contains company information, including:

- Stock ticker symbol
- Company name
- Sector classification

---

## Data Cleaning and Preparation

The original dataset required cleaning and restructuring before it could be used for multiple linear regression.

The cleaning process was performed in R and independently translated into Python.

### Cleaning Steps

1. **Merged stock prices with company information**
   - Matched each stock ticker to its sector classification.

2. **Removed duplicate observations**
   - Ensured that each stock-date combination appeared only once.

3. **Removed invalid trading records**
   - Excluded missing or invalid prices.
   - Required positive opening prices.
   - Excluded invalid trading volume.
   - Kept valid Monday–Friday trading observations.

4. **Restricted the time period**
   - Used records from 2000 through 2025.
   - Excluded incomplete 2026 observations.

5. **Calculated daily price range**
   - Applied the high–low percentage formula to each stock-day observation before averaging.

6. **Aggregated the observations**
   - Calculated average daily price range by:
     - Sector
     - Weekday
     - Year

7. **Created previous-year trading volume**
   - Matched each sector-weekday observation with the average trading volume from the previous calendar year.
   - Expressed volume in millions of shares.

8. **Created the regression-ready dataset**
   - Retained observations from 2001 through 2025.
   - Created the variable `year_minus_2001`.

The cleaned dataset is included as:

`sp500_working.csv`

| Dataset | Years | Observations |
|---|---|---:|
| Training | 2001–2024 | 1,320 |
| Testing | 2025 | 55 |
| **Total** | **2001–2025** | **1,375** |

Year 2000 was used to calculate previous-year trading volume for 2001 but was not included in the regression observations.

---

## Explanatory Variables

Our multiple linear regression models used the following explanatory variables:

| Variable | Purpose |
|---|---|
| Weekday | Investigate whether daily price ranges differ by day of the week |
| Sector | Account for differences across industries |
| Year − 2001 | Account for historical trends |
| Previous-Year Trading Volume | Control for historical trading activity |
| Weekday × Sector | Test whether weekday effects differ across sectors |
| Sector × Year | Test whether historical trends differ across sectors |

---

## Statistical Methodology

We used **multiple linear regression**.

### Original Regression Model

The original model included:

- Weekday
- Sector
- Year
- Previous-year trading volume
- Weekday × Sector interaction

The interaction allowed us to test whether weekday patterns differed depending on market sector.

### Reference Categories

- **Weekday:** Friday
- **Sector:** Information Technology

These categories served as the reference groups for comparisons.

### Model Revision

After fitting the original model, we examined the regression assumptions.

Our diagnostic analysis included:

- Residual Q–Q plots
- Shapiro–Wilk normality tests
- Breusch–Pagan heteroskedasticity tests
- Box–Cox transformations

The Box–Cox analysis suggested a transformation parameter near **−1**, motivating a reciprocal transformation of the response variable.

We then fitted a regression using:

$$
Y^* = \frac{1}{Y}
$$

where \(Y\) represents average daily price range percentage.

### Expanded Regression Model

We also added a **Sector × Year interaction** to investigate whether sectors experienced different historical trends.

This produced four models for comparison:

1. Original regression
2. Reciprocal regression
3. Original regression with Sector × Year
4. Reciprocal regression with Sector × Year

---

## Regression Results

### Original Regression Hypothesis Tests

| Test | F-statistic | p-value | Result |
|---|---:|---:|---|
| Sector | 18.806 | < 0.001 | Significant |
| Weekday | 1.466 | 0.2102 | Not significant |
| Weekday × Sector | 0.030 | ≈ 1.000 | Not significant |
| Sector × Year | 6.314 | < 0.001 | Significant |

### Interpretation

**Sector**

The sector p-value was less than 0.001, providing strong statistical evidence that average daily price ranges differ across sectors.

**Weekday**

The weekday p-value was approximately 0.2102, which is greater than our significance level of 0.05.

We therefore did not find statistically significant evidence of an overall weekday effect in the original model.

**Weekday × Sector**

The interaction p-value was approximately 1.000.

We did not find evidence that weekday patterns differed significantly across sectors.

**Sector × Year**

The interaction was statistically significant, suggesting that historical daily price-range trends differed across sectors.

### Regression Diagnostics

Both the original and reciprocal regressions showed evidence of violations of the normality and constant-variance assumptions.

Although the reciprocal transformation improved the appearance of the residual Q–Q plot, it did not fully resolve these issues.

Therefore, conventional OLS significance tests should be interpreted cautiously.

---

## 2025 Prediction Accuracy

We reserved 2025 as an independent testing year to evaluate how well our models predicted observations they had not seen during training.

We evaluated prediction accuracy using:

- **MAE — Mean Absolute Error:** Average absolute prediction error.
- **RMSE — Root Mean Squared Error:** Prediction error measure that penalizes larger mistakes more heavily.

Lower values indicate better predictive performance.

### Model Comparison

| Regression Model | 2025 RMSE |
|---|---:|
| **Original Regression** | **0.4707** |
| Reciprocal Regression | 0.4755 |
| Original + Sector × Year | 0.5548 |
| Reciprocal + Sector × Year | 0.4979 |

RMSE values are measured in percentage points of daily price range.

### Main Finding

The **original regression produced the lowest 2025 RMSE**, approximately 0.471 percentage points.

Although adding Sector × Year helped identify statistically significant historical differences, it did not improve prediction accuracy on the 2025 testing data.

This demonstrates that a more complex model does not necessarily produce better predictions.

RMSE is an error measurement, not an accuracy percentage.

---

## Limitations

This project has several important limitations:

- Aggregation removes individual-stock differences and short-term daily time-series information.
- Daily high–low range is not the same as return-based volatility.
- Residual diagnostics showed non-normality and heteroskedasticity.
- Conventional OLS p-values should therefore be interpreted cautiously.
- Regression relationships do not establish causation.
- Results from a single holdout year do not guarantee future forecasting performance.
- Individual-stock time-series models could be investigated in future research.

---

## Project Contributors

**Nathan Fairhurst**
- Data cleaning
- GitHub repository
- Streamlit dashboard

**Dave Thomas**
- R programming

**Aleksandre Japaridze**
- Python programming

---

## Conclusion

Our analysis found statistically significant relationships between market sector and average daily price range, along with evidence of different historical trends across sectors.

However, our original regression did not find a statistically significant overall weekday effect or weekday-by-sector interaction.

The original regression also achieved the lowest prediction error on the 2025 testing observations.

Overall, our research demonstrates how multiple linear regression can be used to investigate broad financial-market patterns.
