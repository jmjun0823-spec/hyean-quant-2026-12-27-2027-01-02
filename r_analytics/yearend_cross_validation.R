args <- commandArgs(trailingOnly = TRUE)
events_path <- ifelse(length(args) >= 1, args[1], "outputs/empirical_yearend_events.csv")
stress_path <- ifelse(length(args) >= 2, args[2], "outputs/mc_yearend_stress_paths.csv")
out_path    <- ifelse(length(args) >= 3, args[3], "outputs/yearend_r_summary.txt")

events_df <- read.csv(events_path)
stress_df <- read.csv(stress_path)

sink(out_path)
cat("=== R Independent Cross-Validation (Empirical + Stress Test) ===\n\n")

cat("[Part 1: Empirical Year-End KOSPI Santa Rally One-Sample t-test]\n")
santa_vals <- na.omit(events_df$santa_rally_kospi_pct)
t_emp <- t.test(santa_vals, mu = 0)
cat(sprintf("Years: %d | Mean: %+.3f%% | t-stat: %.3f | p-value: %.4f\n\n",
            length(santa_vals), mean(santa_vals), t_emp$statistic, t_emp$p.value))

cat("[Part 2: Stress Test 2,000-Path OLS Regression]\n")
fit <- lm(hyean_outperf_pctp ~ gap_shock_pct + fx_shock_pct + liquidity_drag_pct, data = stress_df)
cat(sprintf("Paths: %d | Mean Outperformance: %+.4f%%p | Adj R2: %.4f\n",
            nrow(stress_df), mean(stress_df$hyean_outperf_pctp), summary(fit)$adj.r.squared))
print(summary(fit)$coefficients)
sink()
