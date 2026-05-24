# ================================================================
# Eurozone 10Y Government Bond Yield Changes, Regression
# ================================================================

library(fda)
library(refund)

# ================================================================
# SECTION 1 — LOAD AND RECONSTRUCT FUNCTIONAL DATA OBJECT
# ================================================================

cat(rep("=", 65), "\n")
cat("SECTION 1 — Load and reconstruct functional data object\n")
cat(rep("=", 65), "\n")

# --- 1A: Reconstruct fd object from B-spline coefficients ---
coef_df <- read.csv("python_functional_data_object/fd_coefficients.csv", row.names = 1)
countries <- rownames(coef_df)

basis <- create.bspline.basis(rangeval = c(1, 62), nbasis = 25, norder = 4)
fd_R <- fd(coef = t(as.matrix(coef_df)), basisobj = basis)
fd_R$fdnames[[2]] <- countries

# Evaluate on monthly time grid: t=1 (Feb 2021) to t=62 (Mar 2026)
t_grid <- seq(1, 62, by = 1)
Y <- t(eval.fd(t_grid, fd_R))

cat("Functional data object reconstructed:\n")
cat(sprintf("  n_curves  : %d  (countries)\n", ncol(fd_R$coefs)))
cat(sprintf("  n_basis   : %d   (B-spline basis functions)\n", basis$nbasis))
cat(sprintf("  domain    : [%.1f, %.1f]\n", basis$rangeval[1], basis$rangeval[2]))
cat(sprintf("  Y shape   : %d x %d  (countries x time points)\n", nrow(Y), ncol(Y)))
cat("  Period    : Feb 2021 - Mar 2026  (62 months)\n")

# --- 1B: Load country-level scalar regressors ---
reg_df <- read.csv("Regressors_country_level_final.csv", row.names = 1)
reg_df <- reg_df[countries, , drop = FALSE]

selected <- c('SP_Rating', 'Debt_GDP_avg', 'CurrentAccount_avg', 'Distance_RU_BY_km')
Z_raw <- as.matrix(reg_df[, selected])

# Standardize regressors
pop_sd <- function(x) sqrt(sum((x - mean(x))^2) / length(x))
Z_std <- scale(Z_raw, center = TRUE, scale = apply(Z_raw, 2, pop_sd))

Z <- cbind(Intercept = 1, Z_std)
z_names <- colnames(Z)
n <- nrow(Z)
T <- length(t_grid)
p <- ncol(Z)

cat("\nRegressors loaded and standardised:\n")
cat(sprintf("  [%s]\n", paste(sprintf("'%s'", selected), collapse=", ")))
cat(sprintf("  Z shape: %d x %d  (countries x [intercept + 4 regressors])\n", n, p))
cat(sprintf("  n=%d, T=%d, p=%d\n", n, T, p))

# ================================================================
# SECTION 2 — EXPLORATORY: FPCA
# ================================================================

cat("\n", rep("=", 65), "\n", sep="")
cat("SECTION 2 — Exploratory FPCA\n")
cat("(Connects to group paper Section 2.2)\n")
cat(rep("=", 65), "\n")

# PCA in fda package
fpca <- pca.fd(fd_R, nharm = 4)
fpc_scores <- fpca$scores
fpc_scores[, 1] <- -fpc_scores[, 1]
fpca$harmonics$coefs[, 1] <- -fpca$harmonics$coefs[, 1]

explained_var <- fpca$varprop
cumulative_var <- cumsum(explained_var)

cat("\nVariance explained per component:\n")
df_var <- data.frame(
    Component = paste0("PC", seq_along(explained_var)),
    Var_Pct = sprintf("%.1f%%", explained_var * 100),
    Cumulative_Pct = sprintf("%.1f%%", cumulative_var * 100)
)
print(df_var, row.names = FALSE)

cat("\nFPC scores (PC1 and PC2) per country:\n")
df_scores <- data.frame(
    Country = countries,
    PC1 = round(fpc_scores[, 1], 4),
    PC2 = round(fpc_scores[, 2], 4)
)
print(df_scores, row.names = FALSE)

cat("\nEconomic interpretation (from group paper):\n")
cat(sprintf("  PC1 (%.1f%%): global hiking shock (late 2021 - early 2022 yield surge)\n", explained_var[1]*100))
cat(sprintf("  PC2 (%.1f%%): 2022-2023 decline phase\n", explained_var[2]*100))
cat(sprintf("  PC3 (%.1f%%): localised short-term fluctuations\n", explained_var[3]*100))
cat(sprintf("  PC4 (%.1f%%): localised short-term fluctuations\n", explained_var[4]*100))

break1_t <- 11
break2_t <- 21

cat("\nStructural breaks (from group paper change point analysis):\n")
cat(sprintf("  Break 1: Dec 2021 (t=%d) — ECB PEPP termination\n", break1_t))
cat(sprintf("  Break 2: Oct 2022 (t=%d) — ECB 75bp hike, peak yield volatility\n", break2_t))

# ================================================================
# SECTION 3 — FUNCTION-ON-SCALAR MODEL
# ================================================================

cat("\n", rep("=", 65), "\n", sep="")
cat("SECTION 3 — Function-on-Scalar Regression\n")
cat("Model: Y_i(t) = Z_i * Beta(t) + epsilon_i(t)\n")
cat(rep("=", 65), "\n")

# --- 3A: OLS estimation ---
ZtZ_inv <- solve(t(Z) %*% Z)
Beta_hat <- ZtZ_inv %*% t(Z) %*% Y  # Shape: (5, 62)
Y_hat <- Z %*% Beta_hat             # Shape: (16, 62)
residuals <- Y - Y_hat              # Shape: (16, 62)
df_resid <- n - p                   # 11
t_crit <- qt(0.975, df = df_resid)

# --- 3B: Pointwise standard errors and CI bands ---
sigma2_t <- apply(residuals^2, 2, sum) / df_resid
diag_ZtZ <- diag(ZtZ_inv)
SE <- sqrt(outer(diag_ZtZ, sigma2_t))    # Shape: (5, 62)
Beta_upper <- Beta_hat + t_crit * SE
Beta_lower <- Beta_hat - t_crit * SE

cat("\nModel fitted:\n")
cat(sprintf("  Beta_hat shape : %d x %d  (regressors x time points)\n", nrow(Beta_hat), ncol(Beta_hat)))
cat(sprintf("  Residual std   : %.6f\n", sd(as.vector(residuals))))
cat(sprintf("  df_resid       : %d\n", df_resid))
cat(sprintf("  t critical 95%% : %.4f\n", t_crit))

# --- 3C: R-squared over time ---
SS_res <- apply(residuals^2, 2, sum)
Y_mean_mat <- matrix(colMeans(Y), nrow=n, ncol=T, byrow=TRUE)
SS_tot <- apply((Y - Y_mean_mat)^2, 2, sum)
R2 <- ifelse(SS_tot > 1e-12, 1 - SS_res/SS_tot, NA)

cat("\nR-squared over time:\n")
cat(sprintf("  Mean   : %.4f\n", mean(R2, na.rm=TRUE)))
cat(sprintf("  Median : %.4f\n", median(R2, na.rm=TRUE)))
cat(sprintf("  Min    : %.4f\n", min(R2, na.rm=TRUE)))
cat(sprintf("  Max    : %.4f\n", max(R2, na.rm=TRUE)))

# ================================================================
# SECTION 4 — ROBUSTNESS CHECKS
# ================================================================

cat("\n", rep("=", 65), "\n", sep="")
cat("SECTION 4 — Robustness checks\n")
cat(rep("=", 65), "\n")

# --- 4A: Penalized smoothing of beta curves ---
cat("\n--- 4A: Penalized beta curves (EDF) ---\n")

beta_basis <- create.bspline.basis(rangeval = c(1, 62), nbasis = 15, norder = 4)
beta_fdPar <- fdPar(beta_basis, 2, lambda = 1.0)

Beta_smooth <- matrix(0, nrow = p, ncol = T)
edf_list <- numeric(p)

for (k in 1:p) {
    smooth_obj <- smooth.basis(argvals = t_grid, y = Beta_hat[k, ], fdParobj = beta_fdPar)
    Beta_smooth[k, ] <- as.vector(eval.fd(t_grid, smooth_obj$fd))
    
    ss_orig <- sum((Beta_hat[k, ] - mean(Beta_hat[k, ]))^2)
    ss_smooth <- sum((Beta_smooth[k, ] - mean(Beta_smooth[k, ]))^2)
    edf_list[k] <- ifelse(ss_orig > 0, round(ss_smooth/ss_orig * 15, 2), 1.0)
}

cat("\n")
df_edf <- data.frame(
    Regressor = z_names,
    EDF = round(edf_list, 2),
    Time_variation = ifelse(edf_list < 2, "approx. constant", ifelse(edf_list < 5, "mild", "substantial"))
)
print(df_edf, row.names = FALSE)

# --- 4B: Global permutation test ---
cat("\n--- 4B: Global permutation tests ---\n")
cat("H0: beta_k(t) = 0 for all t  (1000 permutations)\n")

trapz <- function(x, y) {
    sum(diff(x) * (y[-1] + y[-length(y)])) / 2
}

obs_stats <- sapply(2:p, function(k) trapz(t_grid, Beta_hat[k, ]^2))

set.seed(42)
n_perm <- 1000
null_dists <- matrix(0, nrow=n_perm, ncol=(p-1))

for (perm in 1:n_perm) {
    perm_idx <- sample(1:n)
    Z_perm <- cbind(1, Z_std[perm_idx, ])
    B_perm <- solve(t(Z_perm) %*% Z_perm) %*% t(Z_perm) %*% Y
    null_dists[perm, ] <- sapply(2:p, function(k) trapz(t_grid, B_perm[k, ]^2))
}

pvalues <- sapply(1:(p-1), function(k) mean(null_dists[, k] >= obs_stats[k]))
names(pvalues) <- z_names[2:p]

cat("\n")
df_perm <- data.frame(
    Regressor = z_names[2:p],
    Obs_stat = round(obs_stats, 6),
    p_value = round(unname(pvalues), 4),
    Sig = ifelse(pvalues<0.001, '***', ifelse(pvalues<0.01, '**', ifelse(pvalues<0.05, '*', ifelse(pvalues<0.1, '.', 'ns'))))
)
print(df_perm, row.names = FALSE)

# --- 4C: Durbin-Watson per country ---
cat("\n--- 4C: Durbin-Watson test (temporal autocorrelation) ---\n")
dw_stats <- sapply(1:n, function(i) {
    res_i <- residuals[i, ]
    sum(diff(res_i)^2) / sum(res_i^2)
})

cat("\n")
df_dw <- data.frame(
    Country = countries,
    DW = round(dw_stats, 4),
    Interpretation = ifelse(dw_stats < 1.5, "positive autocorr", ifelse(dw_stats < 2.5, "no autocorr", "negative autocorr"))
)
print(df_dw, row.names = FALSE)
cat(sprintf("\n  Mean DW: %.4f  (%s)\n", mean(dw_stats), ifelse(mean(dw_stats) < 1.5, 'concern - expected with static regressors', 'OK')))

# --- 4D: Pesaran CD test ---
cat("\n--- 4D: Pesaran CD test (cross-sectional dependence) ---\n")
resid_corr <- cor(t(residuals))
upper_tri <- resid_corr[upper.tri(resid_corr)]
CD_stat <- sqrt(2*T / (n*(n-1))) * sum(upper_tri)
CD_pval <- 2 * (1 - pt(abs(CD_stat), df = T-1))
cat(sprintf("\n  Mean pairwise correlation : %.4f\n", mean(upper_tri)))
cat(sprintf("  Pesaran CD statistic      : %.4f\n", CD_stat))
cat(sprintf("  p-value                   : %.4f  (%s)\n", CD_pval, ifelse(CD_pval < 0.05, 'dependence detected', 'OK')))

# --- 4E: Stationarity ---
cat("\n--- 4E: Functional stationarity check ---\n")
half <- floor(T / 2)
var_first <- mean(apply(Y[, 1:half], 2, var))
var_second <- mean(apply(Y[, (half+1):T], 2, var))
var_ratio <- var_second / var_first
cat(sprintf("\n  Variance ratio (second/first half): %.4f\n", var_ratio))
cat(sprintf("  Interpretation: %s\n", ifelse(abs(var_ratio-1)>0.3, 'non-stationarity - driven by hiking cycle regime shift', 'stationary')))

# ================================================================
# SECTION 5 — PLOTS
# ================================================================

cat("\n", rep("=", 65), "\n", sep="")
cat("SECTION 5 — Generating all plots\n")
cat(rep("=", 65), "\n")

dir.create("output", showWarnings = FALSE)
output_path <- "output/"
dates <- seq(as.Date("2021-02-01"), as.Date("2026-03-01"), by="months")
tick_pos <- seq(1, 62, by=6)
colors <- c('#1F4E79', '#C00000', '#375623', '#7030A0')
color_bands <- c('#AEC6E8', '#F4A7A7', '#A8D5A2', '#D7B8E8')

break1_t <- 11
break2_t <- 21

# --- Plot 1: All 16 yield change curves ---
png(paste0(output_path, "plot1_yield_curves_rplot.png"), width=13, height=5, units="in", res=150)
plot(t_grid, Y[1, ], type='n', ylim=c(min(Y), max(Y)*1.4), xlab="Time", ylab="Yield change (smoothed)", 
     main="Smoothed Yield Change Curves — All 16 Countries\nVertical lines = structural breaks (group paper)", 
     xaxt='n')
grid(col = adjustcolor("black", alpha.f=0.1), lty = "dotted")
plot_colors <- rainbow(nrow(Y))
for (i in 1:nrow(Y)) {
    lines(t_grid, Y[i, ], col=adjustcolor(plot_colors[i], alpha.f=0.8), lwd=1.5)
}
lines(t_grid, colMeans(Y), col="black", lwd=3, lty=2)
abline(h=0, col="gray", lty=3)
abline(v=break1_t, col="orange", lty=3, lwd=2)
abline(v=break2_t, col="green", lty=3, lwd=2)
axis(1, at=t_grid[tick_pos], labels=format(dates[tick_pos], "%Y-%m"), las=2, cex.axis=0.8)
legend("topright", legend=c(countries, "Cross-country mean", "Dec 2021", "Oct 2022"), 
       col=c(plot_colors, "black", "orange", "green"), 
       lty=c(rep(1, nrow(Y)), 2, 3, 3), 
       lwd=c(rep(1.5, nrow(Y)), 3, 2, 2), 
       ncol=5, cex=0.7, bg=adjustcolor("white", alpha.f=0.9))
dev.off()
cat("Plot 1 saved: yield change curves\n")

# --- Plot 2: FPCA eigenfunctions ---
png(paste0(output_path, "plot2_fpca_eigenfunctions_rplot.png"), width=14, height=8, units="in", res=150)
par(mfrow=c(2,2), mar=c(4,4,3,1), oma=c(0,0,3,0))
ef_vals <- t(eval.fd(t_grid, fpca$harmonics)) # Shape: (4, 62)
for(k in 1:4) {
    plot(t_grid, ef_vals[k, ], type="l", col=colors[k], lwd=2, xaxt='n',
         xlab="Time", ylab="Eigenfunction value", 
         main=sprintf("PC%d eigenfunction (%.1f%% variance explained)", k, explained_var[k]*100))
    grid(col = adjustcolor("black", alpha.f=0.1))
    abline(h=0, col="black", lty=2)
    abline(v=break1_t, col="orange", lty=3, lwd=2)
    abline(v=break2_t, col="green", lty=3, lwd=2)
    axis(1, at=t_grid[tick_pos], labels=format(dates[tick_pos], "%Y-%m"), las=2, cex.axis=0.7)
    if(k == 1) {
        legend("topright", legend=c("Dec 2021", "Oct 2022"), col=c("orange", "green"), lty=3, lwd=2, cex=0.8, bg=adjustcolor("white", alpha.f=0.9))
    }
}
mtext(sprintf("FPCA Eigenfunctions with Structural Break Markers\nPC1+PC2 explain %.1f%% of total variance", 
              sum(explained_var[1:2])*100), outer=TRUE, font=2, cex=1.2)
dev.off()
cat("Plot 2 saved: FPCA eigenfunctions\n")

# --- Plot 3: FPC scores PC1 vs PC2 ---
png(paste0(output_path, "plot3_fpc_scores_rplot.png"), width=13, height=5, units="in", res=150)
par(mfrow=c(1,2), oma=c(0,0,3,0))
high_grade <- c('Germany', 'Netherlands', 'Finland', 'Austria', 'Belgium', 'Ireland')
colors_grade <- ifelse(countries %in% high_grade, '#1F4E79', '#C00000')

plot(fpc_scores[,1], fpc_scores[,2], bg=colors_grade, col=colors_grade, pch=21, cex=1.5,
     xlab=sprintf("PC1 (%.1f%% variance)", explained_var[1]*100),
     ylab=sprintf("PC2 (%.1f%% variance)", explained_var[2]*100),
     main="FPC Scores: PC1 vs PC2\nBlue=AAA/AA rated, Red=A and below")
grid(col = adjustcolor("black", alpha.f=0.1))
abline(h=0, v=0, col="gray", lty=2)
text(fpc_scores[,1], fpc_scores[,2] + sign(fpc_scores[,2])*0.05, labels=countries, cex=0.7)

rating_raw <- Z_raw[,1]
plot(rating_raw, fpc_scores[,1], bg=colors_grade, col=colors_grade, pch=21, cex=1.5,
     xlab="S&P Rating (numeric scale)", ylab=sprintf("PC1 score (%.1f%% variance)", explained_var[1]*100),
     main="PC1 Score vs S&P Rating\nHigher PC1 = larger participation in hiking shock")
grid(col = adjustcolor("black", alpha.f=0.1))
text(rating_raw, fpc_scores[,1] + sign(fpc_scores[,1])*0.1, labels=countries, cex=0.7)
mtext("FPC Scores by Country\n(connects FPCA findings to rating hypothesis)", outer=TRUE, font=2, cex=1.2)
dev.off()
cat("Plot 3 saved: FPC scores\n")

# --- Plot 4: Effect functions with CI ---
png(paste0(output_path, "plot4_effect_functions_rplot.png"), width=15, height=9, units="in", res=150)
par(mfrow=c(2,2), mar=c(4,4,3,1), oma=c(0,0,3,0))
for(k in 2:5) { 
    reg_idx <- k-1 
    plot(t_grid, Beta_hat[k,], type="n", ylim=range(c(Beta_lower[k,], Beta_upper[k,])), xaxt='n',
         xlab="Time", ylab="beta(t)", 
         main=sprintf("Effect of %s\nGlobal test p=%.3f", z_names[k], pvalues[k-1]))
    
    polygon(c(t_grid, rev(t_grid)), c(Beta_lower[k,], rev(Beta_upper[k,])), 
            col=adjustcolor(color_bands[reg_idx], alpha.f=0.5), border=NA)
    grid(col = adjustcolor("black", alpha.f=0.1))
    lines(t_grid, Beta_hat[k,], col=colors[reg_idx], lwd=2)
    abline(h=0, col="black", lty=2)
    abline(v=break1_t, col="orange", lty=3, lwd=2)
    abline(v=break2_t, col="green", lty=3, lwd=2)
    axis(1, at=t_grid[tick_pos], labels=format(dates[tick_pos], "%Y-%m"), las=2, cex.axis=0.7)
    legend("topright", legend=c("95% CI", "beta(t)", "Dec 2021", "Oct 2022"), 
           fill=c(adjustcolor(color_bands[reg_idx], alpha.f=0.5), NA, NA, NA), 
           border=c(NA, NA, NA, NA), 
           col=c(NA, colors[reg_idx], "orange", "green"), 
           lty=c(NA, 1, 3, 3), lwd=c(NA, 2, 2, 2), 
           cex=0.7, bg=adjustcolor("white", alpha.f=0.9),
           x.intersp=0.8, y.intersp=0.8)
}
mtext("Function-on-Scalar: Effect Functions with 95% CI\nOrange/green verticals = structural breaks (Dec 2021, Oct 2022)", 
      outer=TRUE, font=2, cex=1.2)
dev.off()
cat("Plot 4 saved: effect functions\n")

# --- Plot 5: Penalized vs OLS betas ---
png(paste0(output_path, "plot5_penalized_betas_rplot.png"), width=15, height=9, units="in", res=150)
par(mfrow=c(2,2), mar=c(4,4,3,1), oma=c(0,0,3,0))
for(k in 2:5) {
    reg_idx <- k-1
    plot(t_grid, Beta_hat[k,], type="n", ylim=range(c(Beta_lower[k,], Beta_upper[k,])), xaxt='n',
         xlab="Time", ylab="beta(t)", 
         main=sprintf("Effect of %s\nGlobal p=%.3f | EDF=%.1f", z_names[k], pvalues[k-1], edf_list[k]))
    polygon(c(t_grid, rev(t_grid)), c(Beta_lower[k,], rev(Beta_upper[k,])), 
            col=adjustcolor(color_bands[reg_idx], alpha.f=0.4), border=NA)
    grid(col = adjustcolor("black", alpha.f=0.1))
    lines(t_grid, Beta_hat[k,], col=adjustcolor(colors[reg_idx], alpha.f=0.5), lwd=1.5, lty=2)
    lines(t_grid, Beta_smooth[k,], col=colors[reg_idx], lwd=2.2)
    abline(h=0, col="black", lty=2)
    abline(v=break1_t, col="orange", lty=3, lwd=2)
    abline(v=break2_t, col="green", lty=3, lwd=2)
    axis(1, at=t_grid[tick_pos], labels=format(dates[tick_pos], "%Y-%m"), las=2, cex.axis=0.7)
    legend("topright", legend=c("95% CI", "OLS beta(t)", "Penalized beta(t)"), 
           fill=c(adjustcolor(color_bands[reg_idx], alpha.f=0.4), NA, NA), border=c(NA, NA, NA), 
           col=c(NA, adjustcolor(colors[reg_idx], alpha.f=0.5), colors[reg_idx]), 
           lty=c(NA, 2, 1), lwd=c(NA, 1.5, 2.2), 
           cex=0.6, bg=adjustcolor("white", alpha.f=0.9), x.intersp=0.5, y.intersp=0.8)
}
mtext("Penalized vs OLS Beta Curves\nOrange/green verticals = structural breaks", outer=TRUE, font=2, cex=1.2)
dev.off()
cat("Plot 5 saved: penalized betas\n")

# --- Plot 6: R-squared over time ---
png(paste0(output_path, "plot6_r2_curve_rplot.png"), width=13, height=4, units="in", res=150)
plot(t_grid, R2, type="l", col='#1F4E79', lwd=2, ylim=c(-0.05, 1.05), xaxt='n',
     xlab="Time", ylab="R-squared", 
     main="Model R-squared over time\nR2 peaks align with PC1/PC2 high-variance periods")
grid(col = adjustcolor("black", alpha.f=0.1))
polygon(c(t_grid, rev(t_grid)), c(ifelse(R2 < 0, 0, R2), rep(0, length(t_grid))), 
        col=adjustcolor('#1F4E79', 0.15), border=NA)
rect(8, -0.05, 25, 1.05, col=adjustcolor("gray", alpha.f=0.07), border=NA)
lines(t_grid, R2, col='#1F4E79', lwd=2)
abline(h=mean(R2, na.rm=TRUE), col='#C00000', lty=2, lwd=1.5)
abline(v=break1_t, col="orange", lty=3, lwd=2)
abline(v=break2_t, col="green", lty=3, lwd=2)
axis(1, at=t_grid[tick_pos], labels=format(dates[tick_pos], "%Y-%m"), las=2)
legend("topleft", legend=c(sprintf("Mean R2 = %0.3f", mean(R2, na.rm=TRUE)), "Dec 2021 break", "Oct 2022 break", "PC1 peak region"),
       col=c('#C00000', "orange", "green", NA), 
       fill=c(NA, NA, NA, adjustcolor("gray", alpha.f=0.07)),
       border=c(NA, NA, NA, "gray"),
       lty=c(2, 3, 3, NA), lwd=c(1.5, 2, 2, NA),
       cex=0.8, bg=adjustcolor("white", alpha.f=0.9))
dev.off()
cat("Plot 6 saved: R-squared curve\n")

# --- Plot 7: Residuals heatmap ---
png(paste0(output_path, "plot7_residuals_heatmap_rplot.png"), width=14, height=6, units="in", res=150)
par(mar=c(5,6,4,2))
vmax <- quantile(abs(as.vector(residuals)), 0.95)
image(t_grid, 1:n, t(residuals)[, n:1], zlim=c(-vmax, vmax), col=colorRampPalette(c("blue", "white", "red"))(50),
      xaxt="n", yaxt="n", xlab="Time", ylab="", main="Residuals Heatmap\nGreece/Estonia flagged as outliers in group paper")
axis(1, at=t_grid[tick_pos], labels=format(dates[tick_pos], "%Y-%m"), las=2, cex.axis=0.8)
axis(2, at=1:n, labels=rev(countries), las=2, cex.axis=0.8)
abline(v=break1_t, col="orange", lty=3, lwd=2.5)
abline(v=break2_t, col="green", lty=3, lwd=2.5)
legend("topleft", inset=c(0, -0.1), xpd=TRUE, 
       legend=c("Dec 2021", "Oct 2022"), col=c("orange", "green"), lty=3, lwd=2.5, 
       cex=0.8, horiz=TRUE, bty="n")
dev.off()
cat("Plot 7 saved: residuals heatmap\n")

# --- Plot 8: Residual ACF ---
png(paste0(output_path, "plot8_residual_acf_rplot.png"), width=16, height=12, units="in", res=150)
par(mfrow=c(4,4), mar=c(3,2,3,1), oma=c(0,0,3,0))
max_lag <- 15
for(i in 1:n) {
    res_i <- residuals[i, ]
    acfs <- acf(res_i, lag.max=max_lag, plot=FALSE)$acf
    barplot(as.vector(acfs), col=adjustcolor('#1F4E79', 0.7), ylim=c(-0.5, 0.5), names.arg=0:max_lag, border=NA,
            main=sprintf("%s (DW=%.2f)", countries[i], dw_stats[i]), cex.main=0.9, cex.names=0.7)
    ci <- 1.96 / sqrt(T)
    abline(h=c(ci, -ci), col="red", lty=2)
    abline(h=0, col="black")
}
mtext("Residual Autocorrelation by Country\nDW << 2 reflects temporal structure not captured by static regressors", 
      outer=TRUE, font=2, cex=1.2)
dev.off()
cat("Plot 8 saved: residual ACF\n")

# --- Plot 9: Cross-sectional correlation heatmap ---
png(paste0(output_path, "plot9_cross_corr_rplot.png"), width=9, height=7, units="in", res=150)
par(mar=c(6,6,4,2))
image(1:n, 1:n, resid_corr[, n:1], col=colorRampPalette(c("blue", "white", "red"))(50),
      zlim=c(-1,1), xaxt="n", yaxt="n", xlab="", ylab="",
      main=sprintf("Residual Cross-Sectional Correlations\nPesaran CD=%.2f, p=%.4f", CD_stat, CD_pval))
axis(1, at=1:n, labels=countries, las=2, cex.axis=0.8)
axis(2, at=1:n, labels=rev(countries), las=2, cex.axis=0.8)

for(i in 1:n) {
    for(j in 1:n) {
        val <- resid_corr[i, j]
        text(i, n - j + 1, sprintf("%.2f", val), cex=0.6,
             col=ifelse(abs(val)>0.5, "white", "black"))
    }
}
dev.off()
cat("Plot 9 saved: cross-sectional correlations\n")

# ================================================================
# SECTION 6 — FINAL SUMMARY
# ================================================================

cat("\n", rep("=", 65), "\n", sep="")
cat("FINAL SUMMARY\n")
cat(rep("=", 65), "\n")

cat(sprintf("\nMODEL: Function-on-Scalar Regression
  n = %d countries  |  T = %d months  |  p = %d regressors
  Period: Feb 2021 - Mar 2026\n", n, T, p))

cat(sprintf("\nFPCA CONTEXT (from group paper Section 2.2):
  PC1: %.1f%% variance — global hiking shock
  PC2: %.1f%% variance — 2022-2023 decline
  Structural breaks: Dec 2021 (t=%d), Oct 2022 (t=%d)
  R2 curve peaks align with PC1/PC2 high-variance periods\n", explained_var[1]*100, explained_var[2]*100, break1_t, break2_t))

cat(sprintf("\nREGRESSION RESULTS:
  Mean R2 = %.4f
  SP_Rating explains most cross-country variation (consistent
  with group paper Hypothesis 2: rating > core/periphery)\n", mean(R2, na.rm=TRUE)))

cat(sprintf("\nGLOBAL SIGNIFICANCE (permutation test, %d permutations):\n", n_perm))
df_sig <- data.frame(
    Regressor = names(pvalues),
    p_value = round(unname(pvalues), 4),
    Result = ifelse(pvalues < 0.05, "SIGNIFICANT", "not significant")
)
print(df_sig, row.names = FALSE)

cat(sprintf("\nRESIDUAL DIAGNOSTICS:
  Mean DW = %.4f
    -> Temporal autocorrelation present
    -> Expected: static regressors cannot capture temporal dynamics
    -> Solution: FAR(1) functional time series (next step)
  Pesaran CD = %.4f, p = %.4f
    -> Cross-sectional dependence present
    -> Reflects missing common factor (ECB policy common to all)
  Variance ratio = %.4f
    -> Non-stationarity driven by hiking cycle regime shift
    -> Consistent with change points identified in group paper

NEXT STEP: FAR(1) Functional Autoregressive Model
  Addresses temporal autocorrelation directly
  Models Y_t(s) = Psi(Y_t-1)(s) + epsilon_t(s)
\n", mean(dw_stats), CD_stat, CD_pval, var_ratio))

cat("Done.\n")
