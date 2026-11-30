# WNN.R - Methode WNN (Weighted Nearest Neighbours) : k plus proches voisins en
# regression, la prediction est la moyenne ponderee des cibles des k voisins les
# plus proches, poids = 1 / distance. Methode de [1], implementee par le package
# CRAN tsfknn [2] (cf = "weighted").
#   [1] Talavera-Llames et al. (2016), HAIS 2016, LNCS 9648, Springer.
#   [2] Martinez et al. (2019), The R Journal 11(2), 229-242.

library(tsfknn)

# wnn : predit les h prochaines valeurs de y.
# m = nombre de valeurs passees utilisees (longueur de la fenetre),
# k = nombre de voisins,
# msas = "MIMO" (les h pas d'un coup) ou "recursive",
# transform = "additive" pour les series a tendance.
wnn <- function(y, m, k, h, freq = 1, msas = "MIMO", transform = "additive") {
  knn_forecasting(ts(as.numeric(y), frequency = freq), h = h, lags = 1:m,
                  k = k, cf = "weighted", msas = msas, transform = transform)
}

# Exemple : co2 (mensuelle) - les 12 derniers mois servent de test.
if (interactive()) {
  co2 <- as.numeric(datasets::co2)
  train <- head(co2, length(co2) - 12)
  fc <- as.numeric(wnn(train, m = 24, k = 3, h = 12, freq = 12)$prediction)
  rmse <- function(a, p) sqrt(mean((a - p)^2))
  cat("RMSE WNN :", round(rmse(tail(co2, 12), fc), 2),
      "| naif :", round(rmse(tail(co2, 12), tail(train, 12)), 2), "\n")
}
