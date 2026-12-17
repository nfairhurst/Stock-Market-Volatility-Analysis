# S&P 500 regression project
# Keep sp500_working.csv in the R working directory
# Install these packages once if needed:
# install.packages(c("MASS", "olsrr"))

library(MASS)
library(olsrr)

# Load data and set reference groups
sp500 <- read.csv("sp500_working.csv")
sp500$weekday <- relevel(factor(sp500$weekday), ref = "Friday")
sp500$sector <- relevel(factor(sp500$sector),
                        ref = "Information Technology")

# Train on 2001-2024 and test on 2025
train <- subset(sp500, year <= 2024)
test <- subset(sp500, year == 2025)

# Primary question: weekday and sector
original_model <- lm(avg_daily_price_range_pct ~ weekday * sector +
                     year_minus_2001 + previous_year_avg_volume_millions,
                     data = train)
print(summary(original_model))

# Does the weekday relationship differ across sectors?
original_additive <- update(original_model, . ~ . - weekday:sector)
print(anova(original_additive, original_model))

# Is there an overall weekday association without interactions?
original_no_weekday <- update(original_additive, . ~ . - weekday)
print(anova(original_no_weekday, original_additive))

# Is there an overall sector association without interactions?
original_no_sector <- update(original_additive, . ~ . - sector)
print(anova(original_no_sector, original_additive))

# Check Year and previous-year volume in the additive model
print(drop1(original_additive, test = "F"))

# Diagnose the original regression
print(shapiro.test(residuals(original_model)))
print(ols_test_breusch_pagan(original_model))
par(mfrow = c(2, 2))
plot(original_model)
par(mfrow = c(1, 1))

# Box-Cox checks whether transforming Y is appropriate
bc_original <- MASS::boxcox(original_model)
lambda_original <- bc_original$x[which.max(bc_original$y)]
cat("Box-Cox lambda, original model:", lambda_original, "\n")

# Secondary question: do Year trends differ across sectors?
sector_year_model <- update(original_model,
                            . ~ . + sector:year_minus_2001)
print(anova(original_model, sector_year_model))
print(summary(sector_year_model))

# Diagnose the Sector x Year regression
print(shapiro.test(residuals(sector_year_model)))
print(ols_test_breusch_pagan(sector_year_model))
par(mfrow = c(2, 2))
plot(sector_year_model)
par(mfrow = c(1, 1))

# Check Box-Cox separately for the expanded model
bc_sector_year <- MASS::boxcox(sector_year_model)
lambda_sector_year <- bc_sector_year$x[which.max(bc_sector_year$y)]
cat("Box-Cox lambda, Sector x Year model:", lambda_sector_year, "\n")

# Only use 1/Y when Box-Cox suggests lambda near -1
if (abs(lambda_original + 1) > 0.20 ||
    abs(lambda_sector_year + 1) > 0.20) {
  stop("Box-Cox does not support the reciprocal for both models.")
}

# Fit revised models using reciprocal Y
stopifnot(all(train$avg_daily_price_range_pct > 0))
train$inverse_range <- 1 / train$avg_daily_price_range_pct

reciprocal_model <- lm(inverse_range ~ weekday * sector +
                       year_minus_2001 + previous_year_avg_volume_millions,
                       data = train)
print(summary(reciprocal_model))

# Repeat the primary hypothesis tests for reciprocal Y
reciprocal_additive <- update(reciprocal_model,
                              . ~ . - weekday:sector)
print(anova(reciprocal_additive, reciprocal_model))

reciprocal_no_weekday <- update(reciprocal_additive, . ~ . - weekday)
print(anova(reciprocal_no_weekday, reciprocal_additive))

reciprocal_no_sector <- update(reciprocal_additive, . ~ . - sector)
print(anova(reciprocal_no_sector, reciprocal_additive))
print(drop1(reciprocal_additive, test = "F"))

# Diagnose the reciprocal model
print(shapiro.test(residuals(reciprocal_model)))
print(ols_test_breusch_pagan(reciprocal_model))
par(mfrow = c(2, 2))
plot(reciprocal_model)
par(mfrow = c(1, 1))

# Repeat the secondary Sector x Year test with reciprocal Y
reciprocal_sector_year <- update(reciprocal_model,
                                 . ~ . + sector:year_minus_2001)
print(anova(reciprocal_model, reciprocal_sector_year))
print(summary(reciprocal_sector_year))

# Diagnose the expanded reciprocal model
print(shapiro.test(residuals(reciprocal_sector_year)))
print(ols_test_breusch_pagan(reciprocal_sector_year))
par(mfrow = c(2, 2))
plot(reciprocal_sector_year)
par(mfrow = c(1, 1))

# Predict 2025 with all four models
pred_original <- predict(original_model, newdata = test)
pred_reciprocal_inv <- predict(reciprocal_model, newdata = test)
pred_sector_year <- predict(sector_year_model, newdata = test)
pred_reciprocal_year_inv <- predict(reciprocal_sector_year,
                                    newdata = test)

# Convert reciprocal predictions to the original percentage scale
stopifnot(all(pred_reciprocal_inv > 0),
          all(pred_reciprocal_year_inv > 0))
pred_reciprocal <- 1 / pred_reciprocal_inv
pred_reciprocal_year <- 1 / pred_reciprocal_year_inv

# Compare prediction errors on the same scale
rmse <- function(actual, predicted) {
  sqrt(mean((actual - predicted)^2))
}

results <- data.frame(
  model = c("Original", "Reciprocal", "Original + Sector x Year",
            "Reciprocal + Sector x Year"),
  rmse_2025 = c(
    rmse(test$avg_daily_price_range_pct, pred_original),
    rmse(test$avg_daily_price_range_pct, pred_reciprocal),
    rmse(test$avg_daily_price_range_pct, pred_sector_year),
    rmse(test$avg_daily_price_range_pct, pred_reciprocal_year)
  )
)
print(results)

# Save the comparison for Streamlit
predictions_2025 <- data.frame(
  year = test$year,
  sector = test$sector,
  weekday = test$weekday,
  actual = test$avg_daily_price_range_pct,
  original = pred_original,
  reciprocal = pred_reciprocal,
  sector_year = pred_sector_year,
  reciprocal_sector_year = pred_reciprocal_year
)

write.csv(results, "sp500_model_rmse_2025.csv", row.names = FALSE)
write.csv(predictions_2025, "sp500_predictions_2025.csv",
          row.names = FALSE)

# Sector-specific annual slopes in the untransformed model
sector_names <- levels(train$sector)
sector_slopes <- sapply(sector_names, function(s) {
  base <- coef(sector_year_model)["year_minus_2001"]
  if (s == "Information Technology") return(unname(base))
  effect <- paste0("sector", s, ":year_minus_2001")
  unname(base + coef(sector_year_model)[effect])
})

slopes <- data.frame(sector = sector_names,
                     annual_change_pct_points = as.numeric(sector_slopes))
print(slopes)
write.csv(slopes, "sp500_sector_year_slopes.csv", row.names = FALSE)
