# ============================================================================
# WNN (Weighted Nearest Neighbours) forecasting
# Implementation en R de la methode decrite en Section 3.1 de :
#
#   Talavera-Llames, R.L., Perez-Chacon, R., Martinez-Ballesteros, M.,
#   Troncoso, A., Martinez-Alvarez, F. (2016). "A Nearest Neighbours-Based
#   Algorithm for Big Time Series Data Forecasting". In: Hybrid Artificial
#   Intelligent Systems, HAIS 2016, LNCS vol. 9648, Springer.
#   https://doi.org/10.1007/978-3-319-32034-2_15
#
# Algorithme (Section 3.1) :
#   1. Instances d'entrainement : fenetre glissante sur l'historique ;
#      chaque instance = vecteur de features (les `lags` valeurs passees)
#      + cible (la ou les valeur(s) suivante(s)).
#   2. Requete : la derniere fenetre connue de la serie.
#   3. Distance euclidienne requete / instances (Eq. 1).
#   4. Les k plus proches voisins sont retenus.
#   5. Combinaison des cibles des voisins :
#        - Eq. 2 ("mean")     : moyenne simple ;
#        - Eq. 3 ("weighted") : poids w_i = 1 / d_i (reciproque de la distance),
#          prevision = somme(w_i * t_i) / somme(w_i).
#      Distance nulle -> la cible de ce voisin est reprise directement.
#   6. Horizon multi-pas : "MIMO" (la cible est un vecteur de h valeurs,
#      prevision en un seul appel) ou "recursive" (un pas, la prevision est
#      reinjectee comme pseudo-observation pour le pas suivant).
#
# L'implementation est validee contre le package de reference tsfknn
# (memes auteurs) : ecart max = 0 sur MIMO /
# recursive, pondere/moyenne, lags contigus ou non (voir Part2.Rmd, Section 3).
# ============================================================================

wnn_forecast <- function(x, lags, h = 1, k = 3,
                         msas = c("MIMO", "recursive"),
                         cb   = c("weighted", "mean")) {
  msas <- match.arg(msas)
  cb   <- match.arg(cb)
  x    <- as.numeric(x)
  n    <- length(x)
  lags <- sort(lags)
  max_lag <- max(lags)

  # ---- Etape 1 : vecteur de features au temps t (valeurs passees aux lags) ----
  build_feature <- function(series, t) series[t - lags + 1]

  # ---- Etape 5 : combinaison des cibles des k voisins ----
  combine <- function(nb_targets, nb_dists) {
    if (any(nb_dists == 0)) {
      # cas particulier : distance nulle -> la cible de ce voisin est la prevision
      return(unname(nb_targets[which(nb_dists == 0)[1], ]))
    }
    if (cb == "mean") return(unname(colMeans(nb_targets)))       # Eq. 2
    w <- 1 / nb_dists                                            # Eq. 3 : w_i = 1 / d_i
    as.numeric((w %*% nb_targets) / sum(w))
  }

  # ---- Construction du jeu d'instances (features, cibles) ----
  target_len <- if (msas == "MIMO") h else 1
  t_min <- max_lag
  t_max <- n - target_len
  if (t_min > t_max) stop("Serie trop courte pour ces lags / horizon")

  train_idx      <- t_min:t_max
  train_features <- do.call(rbind, lapply(train_idx, build_feature, series = x))
  train_targets  <- do.call(rbind, lapply(train_idx,
                                          function(t) x[(t + 1):(t + target_len)]))

  # ---- Etapes 2 a 4 : requete, distances (Eq. 1), k plus proches voisins ----
  predict_from <- function(series_ext) {
    q <- build_feature(series_ext, length(series_ext))
    d <- sqrt(rowSums(sweep(train_features, 2, q)^2))            # Eq. 1
    nn <- order(d)[seq_len(k)]
    combine(train_targets[nn, , drop = FALSE], d[nn])
  }

  # ---- Etape 6 : horizon multi-pas ----
  if (msas == "MIMO") {
    return(predict_from(x))
  }
  fc <- numeric(h)
  series_ext <- x
  for (step in seq_len(h)) {                 # recursive : la prevision redevient observation
    pred       <- predict_from(series_ext)
    fc[step]   <- pred
    series_ext <- c(series_ext, pred)
  }
  fc
}


# ============================================================================
# Exemple d'utilisation sur une serie temporelle simple : co2 (Mauna Loa,
# mensuelle, package datasets). Les 12 derniers mois servent de test :
# wnn_forecast() n'est appelee que sur l'historique.
# ============================================================================

if (interactive() || sys.nframe() == 0) {
  co2 <- datasets::co2
  h_co2 <- 12
  train_co2 <- as.numeric(head(co2, length(co2) - h_co2))
  test_co2  <- as.numeric(tail(co2, h_co2))

  fc_co2 <- wnn_forecast(train_co2, lags = 1:24, h = h_co2, k = 3,
                         msas = "MIMO", cb = "weighted")

  rmse <- function(a, p) sqrt(mean((a - p)^2))
  cat("Exemple co2 : prevision WNN des 12 derniers mois\n")
  print(round(fc_co2, 2))
  cat("RMSE test =", round(rmse(test_co2, fc_co2), 3), "ppm\n")

  # Trace : historique + prevision WNN (pointilles = reel)
  idx_all  <- seq_along(co2)
  idx_test <- (length(co2) - h_co2 + 1):length(co2)
  ts_all   <- as.numeric(co2)
  plot(idx_all, ts_all, type = "l", col = "gray40", lwd = 1.5,
       xlab = "temps (mois)", ylab = expression(CO[2]), main = "Exemple WNN sur co2")
  points(idx_test, fc_co2, type = "o", col = "darkorange", pch = 16, lwd = 2)
  legend("topleft", legend = c("historique + reel (gris)", "prevision WNN (orange)"),
         col = c("gray40", "darkorange"), lty = 1, lwd = 2, bty = "n")
}
