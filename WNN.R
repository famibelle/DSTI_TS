# WNN.R - Weighted Nearest Neighbours (Section 3.1 de [1]) : k-NN de regression,
# distance euclidienne (Eq. 1) puis moyenne ponderee des k voisins, w_i = 1 / d_i (Eq. 3).
# Correspond au package CRAN tsfknn avec cf = "weighted" (verifie dans sa fonction
# regression() : poids 1/sqrt(distances au carre) = 1/d, cas d = 0 renvoie le 1er voisin) :
#   [1] Talavera-Llames et al. (2016), HAIS 2016, LNCS 9648, Springer.
#   [2] Martinez, Frias, Perez, Rivera (2019), The R Journal 11(2), 229-242.

library(tsfknn)

# wnn : predit les h prochaines valeurs de y.
# m = longueur du motif (retards 1:m), k = nb de voisins (poids 1/d),
# msas = "MIMO" (h pas d'un coup) ou "recursive",
# transform = "additive" pour les series a tendance (vignette tsfknn, 4.3).
wnn <- function(y, m, k, h, freq = 1, msas = "MIMO", transform = "additive") {
  knn_forecasting(ts(as.numeric(y), frequency = freq), h = h, lags = 1:m,
                  k = k, cf = "weighted", msas = msas, transform = transform)
}

# Exemple : co2 (Mauna Loa, mensuelle) - on cache les 12 derniers mois.
if (interactive() || sys.nframe() == 0) {
  co2 <- as.numeric(datasets::co2)
  train <- head(co2, length(co2) - 12)
  fc <- as.numeric(wnn(train, m = 24, k = 3, h = 12, freq = 12)$prediction)
  rmse <- function(a, p) sqrt(mean((a - p)^2))
  cat("RMSE WNN :", round(rmse(tail(co2, 12), fc), 2),
      "| naif :", round(rmse(tail(co2, 12), tail(train, 12)), 2), "\n")
}
