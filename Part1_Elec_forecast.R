## ----packages, message = FALSE------------------------------------------------
# Bibliotheques utilisateur (installees dans ~/R/libs, non inscriptible systeme)
.libPaths(c("~/R/libs", .libPaths()))
library(readxl)
library(forecast)
library(ggplot2)


## ----lecture, cache=FALSE-----------------------------------------------------
chemin_fichier <- "Elec-train.xlsx"

elec_train <- read_excel(chemin_fichier)
elec_train


## ----dimensions---------------------------------------------------------------
cat("Lignes :", nrow(elec_train), "\n")
cat("Colonnes :", ncol(elec_train), "\n")


## ----structure----------------------------------------------------------------
str(elec_train)


## ----summary------------------------------------------------------------------
summary(elec_train)


## ----etat_des_na--------------------------------------------------------------
na_brut <- sapply(elec_train, function(col) sum(is.na(col)))
na_brut


## ----compte_zero--------------------------------------------------------------
# Occurrences de puissance < 1 kW (valeurs aberrantes du capteur)
idx_aberrantes <- (elec_train$`Power (kW)` < 1)
elec_train$`Power (kW)`[idx_aberrantes]



## ----conversion_timestamp-----------------------------------------------------
raw <- elec_train$Timestamp
elec_train$Timestamp <- as.POSIXct(raw, format = "%m/%d/%Y %H:%M", tz = "UTC")


## ----date_excel_ligne1--------------------------------------------------------
ligne_na <- is.na(elec_train$Timestamp)
elec_train$Timestamp[ligne_na] <- as.POSIXct(
  as.numeric(raw[ligne_na]) * 86400,
  origin = "1899-12-30", tz = "UTC"
)

range(elec_train$Timestamp)                       # 01/01/2010 01:15 -> 19/02 23:45
elec_train


## ----construction_ts----------------------------------------------------------
power_ts <- ts(elec_train$`Power (kW)`, frequency = 96)
temp_ts  <- ts(elec_train$`Temp (C°)`,  frequency = 96)


## ----plot_series--------------------------------------------------------------
par(mfrow = c(2, 1), mar = c(3, 4, 2, 1))
plot(elec_train$Timestamp, elec_train$`Power (kW)`, type = "l", col = "steelblue",
     xlab = "", ylab = "Power (kW)", main = "Consommation électrique (kW)")
plot(elec_train$Timestamp, elec_train$`Temp (C°)`, type = "l", col = "firebrick",
     xlab = "", ylab = "Temp (°C)", main = "Température extérieure (°C)")
par(mfrow = c(1, 1))


## ----seasonplot_power---------------------------------------------------------
# ---- Consommation électrique (kW) ----

ggseasonplot(power_ts, polar=TRUE) +
  ggtitle("Consommation électrique (kW) - profil journalier") +
  xlab("Heure de la journée (pas de 15 min)") +
  ylab("Power (kW)")


## ----seasonplot_temp----------------------------------------------------------
# ---- Température extérieure (°C) ----
ggseasonplot(temp_ts, polar=TRUE) +
  ggtitle("Température extérieure (°C) - profil journalier") +
  xlab("Heure de la journée (pas de 15 min)") +
  ylab("Temp (°C)")


## ----acf----------------------------------------------------------------------
n_train <- sum(!is.na(elec_train$`Power (kW)`))

power_train <- ts(elec_train$`Power (kW)`[1:n_train])
acf(
  power_train, 
  type = "cov", 
  plot = TRUE,
  main = "ACF (covariance) - Power (kW)"
)


## ----pacf, fig.height = 4.5---------------------------------------------------
# lag.max = 672 = 96 x 7 : la PACF doit couvrir 7 jours pour que les retards
# journaliers (J-1 ... J-7) soient visibles ; l'axe est en jours (1 = 96 pas)
pacf(
  power_train, lag.max = 672, plot = TRUE,
  main = "PACF - Power (kW) - retards jusqu'a 7 jours (lag.max = 672)"
)


## ----Boxtest------------------------------------------------------------------
Box.test(power_train,lag=2*96,type="Box-Pierce")


## ----SES----------------------------------------------------------------------
SES=ses(power_train,h=96)
SES
autoplot(SES)


## ----decompose----------------------------------------------------------------
autoplot(decompose(power_train,type="additive"))


## ----NA-----------------------------------------------------------------------
library(imputeTS)  # vu en cours pour la gestion des donnees manquantes

power_raw <- power_train
power_raw[power_raw < 1] <- NA   # les 0 kW du 18/02 deviennent NA
cat(sum(is.na(power_raw)), "points manquants (trou capteur du 18/02)\n")
ggplot_na_distribution(power_raw)


## ----fix_NA-------------------------------------------------------------------
power_train <- ts(as.numeric(na_interpolation(power_raw)), frequency = 96)
min(power_train)  # plus aucun 0 : serie strictement positive (modele multi. possible)


## ----arima_auto---------------------------------------------------------------
fit_arima0 <- auto.arima(power_train, lambda = "auto")
summary(fit_arima0)


## ----arima_saisonnier---------------------------------------------------------
fit_arima <- auto.arima(power_train, seasonal = TRUE, lambda = "auto")
summary(fit_arima)
checkresiduals(fit_arima)


## ----arima_manuel-------------------------------------------------------------
# Variante manuelle (comme ar8 / ma11 dans uschange.R) : ARIMA(5,0,0)(0,1,0)[96]
model <- Arima(power_train,
               order    = c(5, 0, 0),          # AR(5), d=0, q=0
               seasonal = c(0, 1, 0),          # différenciation saisonnière à lag 96
               lambda   = fit_arima$lambda)    # même Box-Cox que auto.arima
summary(model)
checkresiduals(model)


## ----diff_saisonnier----------------------------------------------------------
ggtsdisplay(
  diff(power_train, lag = 96),
  main = "Power (kW) - différenciée saisonnière (lag 96)"
  )


## ----pacf_pics, fig.width = 9, fig.height = 4.5-------------------------------
power_clean <- as.numeric(power_train)
pacf(power_clean, lag.max = 672, plot = TRUE,
     main = "PACF - Power (kW), lag.max = 672")


## ----features-----------------------------------------------------------------
# Covariables connues d'avance pour le 19/02 (température fournie pour ce jour) :
# temperature + jour de la semaine en indicatrices 1-6 (dimanche = référence),
# comme le Jour de la partie RF/XGBoost de electricity.pdf.
temp_vec <- as.numeric(elec_train$`Temp (C°)`)
jour     <- as.integer(format(elec_train$Timestamp, "%u"))   # 1 = lundi ... 7 = dimanche
xreg_mat <- cbind(Temp = temp_vec,
                  sapply(1:6, function(d) as.numeric(jour == d)))
colnames(xreg_mat) <- c("Temp", paste0("dow", 1:6))
xreg_mat


## ----lags_selection-----------------------------------------------------------
lags <- c(1, 96, 192, 288, 384, 480)
cat("Retards retenus a la lecture de la PACF :", paste(lags, collapse = ", "), "\n")

max_lag    <- max(lags)
feat_names <- c(paste0("lag", lags), colnames(xreg_mat))

# Preparation des donnees du cours (partie 3, « New data preparation ») :
#   data = as.vector(y)[c(1,13,14,17,24,25)]
#   for (i in ...) data = rbind(data, as.vector(y)[i + c(1,13,14,17,24,25)])
# Meme boucle rbind, ici encapsulee en fonction car elle sert a la fois au RF,
# au SVM, au XGBoost et a chaque origine de la CV ; chaque ligne est completee
# par les covariables connues d'avance (Temp, jours) du bloc précédent.
build_design <- function(power, idx) {
  data <- c(power[idx[1] - lags], xreg_mat[idx[1], ])
  for (i in idx[-1]) {
    data <- rbind(data, c(power[i - lags], xreg_mat[i, ]))
  }
  colnames(data) <- feat_names
  data
}


## ----cv_protocol--------------------------------------------------------------
h <- 96


## ----helpers, message = FALSE-------------------------------------------------
library(randomForest)
library(e1071)
library(xgboost)
library(nnet)

# Graphe commun a tous les modeles : donnees observees (7 derniers jours) en bleu,
# prevision des 96 pas du 19/02 en rouge.
ts_fut <- elec_train$Timestamp[(n_train + 1):(n_train + 96)]
demo_plot <- function(pred, meth) {
  zoom7 <- elec_train[(n_train - 7 * 96 + 1):(n_train + 96), ]
  par(mar = c(7, 4, 4, 1) + 0.1)   # marge du bas pour les dates en vertical
  plot(zoom7$Timestamp, zoom7$`Power (kW)`, type = "l", col = "steelblue", lwd = 1.5,
       xlab = "", ylab = "Power (kW)", xaxt = "n",
       ylim = range(c(zoom7$`Power (kW)`, pred), na.rm = TRUE),
       main = paste("Donnees (7 derniers jours) et prevision 19/02 -", meth))
  # axe des dates en francais jj/mm/aaaa (une graduation par jour)
  ticks <- seq(as.POSIXct(format(min(zoom7$Timestamp), "%Y-%m-%d"), tz = "UTC"),
               max(c(zoom7$Timestamp, ts_fut)), by = "day")
  axis.POSIXct(1, at = ticks, format = "%d/%m/%Y", las = 2, cex.axis = 0.85)
  abline(v = as.numeric(elec_train$Timestamp[n_train] + 30), lty = 3, col = "gray50")
  lines(ts_fut, pred, type = "o", pch = 16, col = "firebrick", lwd = 2)
  legend("topleft", legend = c("Observe", paste("Prevision", meth)),
         col = c("steelblue", "firebrick"), lty = 1, lwd = 2, bty = "n")
  par(mar = c(5, 4, 4, 2) + 0.1)   # remise en état des marges
}


## ----model_hw, message = FALSE, cache = TRUE, fig.width = 7.5, fig.height = 4----
LES <- HoltWinters(power_train, alpha = NULL, beta = NULL, gamma = NULL,
                   seasonal = "additive")
# predict renvoie une matrice ts 96 x 1 (colonne "fit"), d'où as.numeric
pred_final_hw <- as.numeric(predict(LES, n.ahead = h))
demo_plot(pred_final_hw, "Holt-Winters")


## ----model_sarima, message = FALSE, cache = TRUE, fig.width = 7.5, fig.height = 4----
fit <- auto.arima(power_train, xreg = xreg_mat[seq_along(power_train), , drop = FALSE])
prev <- forecast(fit, h = h, xreg = xreg_mat[(n_train + 1):(n_train + h), , drop = FALSE])
pred_final_sarima <- as.numeric(prev$mean)
demo_plot(pred_final_sarima, "SARIMA")


## ----model_nnetar, message = FALSE, cache = TRUE, fig.width = 7.5, fig.height = 4----
fit <- nnetar(power_train, xreg = xreg_mat[seq_along(power_train), , drop = FALSE])
prev <- forecast(fit, h = h, xreg = xreg_mat[(n_train + 1):(n_train + h), , drop = FALSE])
pred_final_nnetar <- as.numeric(prev$mean)
demo_plot(pred_final_nnetar, "NNETAR")


## ----model_rf, message = FALSE, cache = TRUE, fig.width = 7.5, fig.height = 4----
idx <- (max_lag + 1):length(power_clean)
data <- cbind(build_design(power_clean, idx), y = power_clean[idx])
fitRF <- randomForest(x = data[, -ncol(data)], y = data[, ncol(data)])
pred <- rep(NULL, h)
newsf <- power_clean
for (t in 1:h) {
  newdata <- c(newsf[length(newsf) - lags], xreg_mat[n_train + t, ])
  pred[t] <- predict(fitRF, newdata = newdata)
  newsf   <- c(newsf, pred[t])
}
pred_final_rf <- as.numeric(pred)
demo_plot(pred_final_rf, "RandomForest")


## ----model_svm, message = FALSE, cache = TRUE, fig.width = 7.5, fig.height = 4----
idx <- (max_lag + 1):length(power_clean)
data <- cbind(build_design(power_clean, idx), y = power_clean[idx])
fitSVM <- svm(x = data[, -ncol(data)], y = data[, ncol(data)])
pred <- rep(NULL, h)
newsf <- power_clean
for (t in 1:h) {
  newdata <- c(newsf[length(newsf) - lags], xreg_mat[n_train + t, ])
  pred[t] <- predict(fitSVM, newdata = matrix(newdata, 1, length(feat_names)))
  newsf   <- c(newsf, pred[t])
}
pred_final_svm <- as.numeric(pred)
demo_plot(pred_final_svm, "SVM")


## ----model_xgb, message = FALSE, warning = FALSE, cache = TRUE, fig.width = 7.5, fig.height = 4----
# warning = FALSE : les versions récentes de xgboost signalent que data/label/eta
# sont renommés x/y/learning_rate ; sans cette option chaque fit inonde la sortie
idx <- (max_lag + 1):length(power_clean)
data <- cbind(build_design(power_clean, idx), y = power_clean[idx])
model <- xgboost(data = data[, -ncol(data)], label = data[, ncol(data)],
                 max_depth = 10, eta = .5, nrounds = 100,
                 nthread = 2, objective = "reg:squarederror")
pred <- rep(NULL, h)
newsf <- power_clean
for (t in 1:h) {
  newdata <- c(newsf[length(newsf) - lags], xreg_mat[n_train + t, ])
  pred[t] <- predict(model, matrix(newdata, 1, length(feat_names)))
  newsf   <- c(newsf, pred[t])
}
pred_final_xgb <- as.numeric(pred)
demo_plot(pred_final_xgb, "XGBoost")


## ----cv_setup-----------------------------------------------------------------
# origines rolling-origin : dernier index d'historique avant 16/02, 17/02, 18/02
origins <- sort(n_train - h * (1:3))   # une origine par jour de validation
methods <- c("Holt-Winters", "SARIMA", "NNETAR", "RandomForest", "SVM", "XGBoost")

score <- array(NA_real_, dim = c(length(methods), length(origins), 2),
               dimnames = list(methods,
                               format(elec_train$Timestamp[origins + 1], "%d/%m"),
                               c("RMSE", "MAPE")))


## ----cv_hw, cache = TRUE, warning = FALSE-------------------------------------
# Holt-Winters réentraîné à chaque origine ; indicateurs via accuracy() comme
# accuracy(fit1, unemp_test) dans uschange.R. Attention : HoltWinters() appliqué
# à un numeric simple perd la fréquence et plante dans decompose() (« less than
# 2 periods »), d'où le ts(..., frequency = 96) explicite à chaque fit
for (j in seq_along(origins)) {
  o      <- origins[j]
  y_tr   <- power_clean[seq_len(o)]
  y_va   <- power_clean[(o + 1):(o + h)]
  LES_cv <- HoltWinters(ts(y_tr, frequency = 96), alpha = NULL, beta = NULL,
                        gamma = NULL, seasonal = "additive")
  acc <- accuracy(ts(as.numeric(predict(LES_cv, n.ahead = h)), frequency = 96),
                  ts(y_va, frequency = 96))
  score["Holt-Winters", j, "RMSE"] <- acc["Test set", "RMSE"]
  score["Holt-Winters", j, "MAPE"] <- acc["Test set", "MAPE"]
}
score["Holt-Winters", , ]


## ----cv_sarima, cache = TRUE, warning = FALSE---------------------------------
# auto.arima/forecast avec xreg, réentraîné à chaque origine
for (j in seq_along(origins)) {
  o      <- origins[j]
  y_tr   <- power_clean[seq_len(o)]
  y_va   <- power_clean[(o + 1):(o + h)]
  fit_cv <- auto.arima(ts(y_tr, frequency = 96),
                       xreg = xreg_mat[seq_len(o), , drop = FALSE])
  prev   <- forecast(fit_cv, h = h, xreg = xreg_mat[(o + 1):(o + h), , drop = FALSE])
  acc <- accuracy(ts(as.numeric(prev$mean), frequency = 96), ts(y_va, frequency = 96))
  score["SARIMA", j, "RMSE"] <- acc["Test set", "RMSE"]
  score["SARIMA", j, "MAPE"] <- acc["Test set", "MAPE"]
}
score["SARIMA", , ]


## ----cv_nnetar, cache = TRUE, warning = FALSE---------------------------------
# nnetar/forecast avec xreg, réentraîné à chaque origine
for (j in seq_along(origins)) {
  o     <- origins[j]
  y_tr  <- power_clean[seq_len(o)]
  y_va  <- power_clean[(o + 1):(o + h)]
  nn_cv <- nnetar(ts(y_tr, frequency = 96),
                  xreg = xreg_mat[seq_len(o), , drop = FALSE])
  prev  <- forecast(nn_cv, h = h, xreg = xreg_mat[(o + 1):(o + h), , drop = FALSE])
  acc <- accuracy(ts(as.numeric(prev$mean), frequency = 96), ts(y_va, frequency = 96))
  score["NNETAR", j, "RMSE"] <- acc["Test set", "RMSE"]
  score["NNETAR", j, "MAPE"] <- acc["Test set", "MAPE"]
}
score["NNETAR", , ]


## ----cv_rf, cache = TRUE, warning = FALSE-------------------------------------
# randomForest + boucle newsf (prévision récursive), réentraîné à chaque origine
for (j in seq_along(origins)) {
  o        <- origins[j]
  y_tr     <- power_clean[seq_len(o)]
  y_va     <- power_clean[(o + 1):(o + h)]
  idx_rf   <- (max_lag + 1):o
  data_rf  <- cbind(build_design(y_tr, idx_rf), y = y_tr[idx_rf])
  fitRF_cv <- randomForest(x = data_rf[, -ncol(data_rf)], y = data_rf[, ncol(data_rf)])
  pred_rf  <- rep(NULL, h)
  newsf_cv <- y_tr
  for (t in 1:h) {
    pred_rf[t] <- predict(fitRF_cv,
                          newdata = c(newsf_cv[length(newsf_cv) - lags], xreg_mat[o + t, ]))
    newsf_cv <- c(newsf_cv, pred_rf[t])
  }
  acc <- accuracy(ts(as.numeric(pred_rf), frequency = 96), ts(y_va, frequency = 96))
  score["RandomForest", j, "RMSE"] <- acc["Test set", "RMSE"]
  score["RandomForest", j, "MAPE"] <- acc["Test set", "MAPE"]
}
score["RandomForest", , ]


## ----cv_svm, cache = TRUE, warning = FALSE------------------------------------
# svm + boucle newsf (predict en matrice, sinon length 0), réentraîné à chaque origine
for (j in seq_along(origins)) {
  o         <- origins[j]
  y_tr      <- power_clean[seq_len(o)]
  y_va      <- power_clean[(o + 1):(o + h)]
  idx_svm   <- (max_lag + 1):o
  data_svm  <- cbind(build_design(y_tr, idx_svm), y = y_tr[idx_svm])
  fitSVM_cv <- svm(x = data_svm[, -ncol(data_svm)], y = data_svm[, ncol(data_svm)])
  pred_svm  <- rep(NULL, h)
  newsf_cv  <- y_tr
  for (t in 1:h) {
    pred_svm[t] <- predict(fitSVM_cv, newdata = matrix(
      c(newsf_cv[length(newsf_cv) - lags], xreg_mat[o + t, ]), 1, length(feat_names)))
    newsf_cv <- c(newsf_cv, pred_svm[t])
  }
  acc <- accuracy(ts(as.numeric(pred_svm), frequency = 96), ts(y_va, frequency = 96))
  score["SVM", j, "RMSE"] <- acc["Test set", "RMSE"]
  score["SVM", j, "MAPE"] <- acc["Test set", "MAPE"]
}
score["SVM", , ]


## ----cv_xgb, cache = TRUE, warning = FALSE------------------------------------
# xgboost (mêmes réglages que le modèle final) + boucle newsf, réentraîné à chaque origine
for (j in seq_along(origins)) {
  o         <- origins[j]
  y_tr      <- power_clean[seq_len(o)]
  y_va      <- power_clean[(o + 1):(o + h)]
  idx_xgb   <- (max_lag + 1):o
  data_xgb  <- cbind(build_design(y_tr, idx_xgb), y = y_tr[idx_xgb])
  fitXGB_cv <- xgboost(data = data_xgb[, -ncol(data_xgb)], label = data_xgb[, ncol(data_xgb)],
                       max_depth = 10, eta = .5, nrounds = 100,
                       nthread = 2, objective = "reg:squarederror")
  pred_xgb  <- rep(NULL, h)
  newsf_cv  <- y_tr
  for (t in 1:h) {
    pred_xgb[t] <- predict(fitXGB_cv, matrix(
      c(newsf_cv[length(newsf_cv) - lags], xreg_mat[o + t, ]), 1, length(feat_names)))
    newsf_cv <- c(newsf_cv, pred_xgb[t])
  }
  acc <- accuracy(ts(as.numeric(pred_xgb), frequency = 96), ts(y_va, frequency = 96))
  score["XGBoost", j, "RMSE"] <- acc["Test set", "RMSE"]
  score["XGBoost", j, "MAPE"] <- acc["Test set", "MAPE"]
}
score["XGBoost", , ]


## ----cv_summary---------------------------------------------------------------
resultats <- data.frame(
  Methode = methods,
  RMSE    = sapply(methods, function(m) mean(score[m, , "RMSE"], na.rm = TRUE)),
  MAPE    = sapply(methods, function(m) mean(score[m, , "MAPE"], na.rm = TRUE))
)
resultats[order(resultats$RMSE), ]


## ----best---------------------------------------------------------------------
best_method <- resultats$Methode[which.min(resultats$RMSE)]
cat("Modele selectionne :", best_method, "\n")


## ----final_fc-----------------------------------------------------------------
final_preds <- list(
  "Holt-Winters" = pred_final_hw,
  "SARIMA"       = pred_final_sarima,
  "NNETAR"       = pred_final_nnetar,
  "RandomForest" = pred_final_rf,
  "SVM"          = pred_final_svm,
  "XGBoost"      = pred_final_xgb
)
# une consommation ne peut pas etre negative
final_preds <- lapply(final_preds, function(p) pmax(p, 0))
final_pred  <- final_preds[[best_method]]


## ----export_xlsx--------------------------------------------------------------
library(writexl)
prevision <- data.frame(Power_kW_19_02_2010 = round(final_pred, 1))
stopifnot(nrow(prevision) == 96, ncol(prevision) == 1)
write_xlsx(prevision, "MEDHI_FAMIBELLE.xlsx")
cat("Fichier MEDHI_FAMIBELLE.xlsx ecrit :", nrow(prevision), "lignes x", ncol(prevision), "colonne\n")

