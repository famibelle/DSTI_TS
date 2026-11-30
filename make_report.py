# Génère MEDHI_FAMIBELLE.pdf - rapport court (Parties 1 et 2) à partir des rendus
# Part1_Elec_forecast.Rmd et Part2_WNN.Rmd (tableaux CV + figures extraites des HTML).
# Les figures doivent d'abord être copiees dans figures/ (img01..img15).
# Usage : .venv/bin/python make_report.py

import os
from fpdf import FPDF
from fpdf.fonts import FontFace

ROOT = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(ROOT, "figures")
FONT = "/usr/share/fonts/truetype/dejavu"
OUT = os.path.join(ROOT, "MEDHI_FAMIBELLE.pdf")

ACCENT = (31, 78, 121)
LIGHT = (240, 245, 250)
GREY = (110, 118, 129)

# --- Résultats du rendu Part1_Elec_forecast.Rmd (chunks cv_* / cv_summary / best) ---
# RMSE (kW) par jour de validation (16/02, 17/02, 18/02), puis moyennes RMSE (kW) et MAPE (%).
RESULTATS = [
    ("NNETAR",       "17.42", "13.92", "20.42", "17.25", "6.20"),
    ("SARIMA",       "20.02", "13.58", "20.82", "18.14", "6.41"),
    ("RandomForest", "20.15", "19.19", "20.46", "19.93", "6.34"),
    ("SVM",          "19.94", "20.14", "22.30", "20.80", "6.73"),
    ("Holt-Winters", "16.87", "31.78", "18.44", "22.36", "8.68"),
    ("XGBoost",      "20.06", "36.40", "30.49", "28.98", "8.05"),
]

TUNING = [
    ("Holt-Winters", "HoltWinters saisonnier additif ; alpha, beta, gamma estimés par la fonction"),
    ("SARIMA", "auto.arima avec covariables (Temp + jours), AICc ; référence univariée ARIMA(5,0,0)(0,1,0)[96], Box-Cox lambda = 0,50"),
    ("NNETAR", "nnetar avec covariables ; p = ordre AR de la série désaisonnalisée, P = 1, repeats = 20"),
    ("RandomForest", "randomForest en régression, réglages par défaut (ntree = 500, mtry = p/3) ; prévision récursive pas à pas"),
    ("SVM (RBF)", "e1071::svm noyau RBF, cost/gamma par défaut ; newdata passé en matrice (un vecteur renvoie une prédiction de longueur 0)"),
    ("XGBoost", "max_depth = 10, eta = 0,5, nrounds = 100, reg:squarederror (réglages du cours sanfran)"),
]


class Report(FPDF):
    def header(self):
        if self.page_no() == 1:
            return
        self.set_font("DejaVu", "I", 8)
        self.set_text_color(*GREY)
        self.cell(0, 6, "Time Series Forecasting - Prévision de la consommation électrique (Parties 1 et 2)",
                  align="L")
        self.ln(9)

    def footer(self):
        self.set_y(-14)
        self.set_font("DejaVu", "I", 8)
        self.set_text_color(*GREY)
        self.cell(0, 6, f"Medhi FAMIBELLE - DSTI  |  page {self.page_no()}/{{nb}}", align="C")

    def h1(self, txt):
        self.set_font("DejaVu", "B", 14)
        self.set_text_color(*ACCENT)
        self.cell(0, 9, txt, new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(*ACCENT)
        self.set_line_width(0.5)
        self.line(self.l_margin, self.get_y() + 0.5, self.w - self.r_margin, self.get_y() + 0.5)
        self.ln(5)
        self.set_text_color(20, 24, 28)

    def h2(self, txt):
        self.set_font("DejaVu", "B", 11)
        self.set_text_color(*ACCENT)
        self.cell(0, 7, txt, new_x="LMARGIN", new_y="NEXT")
        self.ln(1.5)
        self.set_text_color(20, 24, 28)

    def body(self, txt):
        self.set_font("DejaVu", "", 9.5)
        self.multi_cell(0, 4.8, txt)
        self.ln(1.5)

    def bullet(self, txt):
        self.set_font("DejaVu", "", 9.5)
        x = self.l_margin
        self.cell(5, 4.8, "-")
        self.multi_cell(self.w - x - self.r_margin - 5, 4.8, txt)
        self.ln(0.4)

    def figure(self, img, caption, width=170):
        path = os.path.join(FIG, img)
        if not os.path.exists(path):
            return
        import struct
        with open(path, "rb") as fh:
            fh.read(16)
            w_px, h_px = struct.unpack(">II", fh.read(8))
        h_mm = width * h_px / w_px
        if self.get_y() + h_mm > self.h - 26:
            self.add_page()
        self.set_xy(self.l_margin + (180 - width) / 2, self.get_y())
        self.image(path, w=width)
        self.ln(2)
        self.set_font("DejaVu", "I", 8)
        self.set_text_color(*GREY)
        self.multi_cell(0, 4, caption, align="C")
        self.set_text_color(20, 24, 28)
        self.ln(3)

    def figure_pair(self, img_a, img_b, caption, width=86):
        pa, pb = os.path.join(FIG, img_a), os.path.join(FIG, img_b)
        if not (os.path.exists(pa) and os.path.exists(pb)):
            return
        import struct
        with open(pa, "rb") as fh:
            fh.read(16)
            w_px, h_px = struct.unpack(">II", fh.read(8))
        h_mm = width * h_px / w_px
        if self.get_y() + h_mm > self.h - 26:
            self.add_page()
        y0 = self.get_y()
        self.image(pa, x=self.l_margin, y=y0, w=width)
        self.image(pb, x=self.l_margin + 94, y=y0, w=width)
        self.set_y(y0 + h_mm + 2)
        self.set_font("DejaVu", "I", 8)
        self.set_text_color(*GREY)
        self.multi_cell(0, 4, caption, align="C")
        self.set_text_color(20, 24, 28)
        self.ln(3)

    def data_table(self, headers, rows, widths, highlight_first=False):
        head_style = FontFace(family="DejaVu", emphasis="BOLD", size_pt=8.5)
        hi_style = FontFace(family="DejaVu", size_pt=9, fill_color=LIGHT)
        with self.table(line_height=5.2, col_widths=widths, headings_style=head_style) as t:
            th = t.row()
            for h in headers:
                th.cell(text=h)
            for i, r in enumerate(rows):
                tr = t.row()
                for j, v in enumerate(r):
                    if highlight_first and i == 0:
                        tr.cell(text=str(v), style=hi_style)
                    else:
                        tr.cell(text=str(v))


pdf = Report(format="A4")
pdf.add_font("DejaVu", "", os.path.join(FONT, "DejaVuSans.ttf"))
pdf.add_font("DejaVu", "B", os.path.join(FONT, "DejaVuSans-Bold.ttf"))
pdf.add_font("DejaVu", "I", os.path.join(FONT, "DejaVuSans-Oblique.ttf"))
pdf.add_font("DejaVu", "BI", os.path.join(FONT, "DejaVuSans-BoldOblique.ttf"))
pdf.set_auto_page_break(auto=True, margin=18)

# ---------------- Page de titre ----------------
pdf.add_page()
pdf.ln(50)
pdf.set_font("DejaVu", "B", 22)
pdf.set_text_color(*ACCENT)
pdf.multi_cell(0, 12, "Prévision de la consommation\nelectrique d'un bâtiment", align="C")
pdf.ln(4)
pdf.set_font("DejaVu", "", 13)
pdf.set_text_color(20, 24, 28)
pdf.cell(0, 8, "Rapport - Comparaison de méthodes de prévision (Parties 1 et 2)",
         align="C", new_x="LMARGIN", new_y="NEXT")
pdf.ln(10)
pdf.set_draw_color(*ACCENT)
pdf.set_line_width(0.7)
pdf.line(60, pdf.get_y(), 150, pdf.get_y())
pdf.ln(12)
pdf.set_font("DejaVu", "B", 12)
pdf.cell(0, 8, "Medhi FAMIBELLE", align="C", new_x="LMARGIN", new_y="NEXT")
pdf.set_font("DejaVu", "", 10)
pdf.set_text_color(*GREY)
pdf.cell(0, 6, "DSTI - Time Series Forecasting", align="C", new_x="LMARGIN", new_y="NEXT")
pdf.cell(0, 6, "30 novembre 2026", align="C", new_x="LMARGIN", new_y="NEXT")
pdf.ln(16)
pdf.set_text_color(20, 24, 28)
pdf.set_font("DejaVu", "", 9.5)
pdf.set_fill_color(*LIGHT)
pdf.multi_cell(0, 5.5,
               "Résumé - Six méthodes de prévision (Holt-Winters, SARIMA avec covariables, "
               "réseau de neurones NNETAR, Random Forest, SVM, XGBoost) sont entraînées et "
               "comparées par validation glissante (rolling-origin) à trois origines. Le NNETAR "
               "avec covariables arrive en tête (RMSE = 17,25 kW) et produit la prévision des "
               "96 pas de 15 minutes du 19/02/2010, livrée dans MEDHI_FAMIBELLE.xlsx. La "
               "Partie 2 implémente en R la méthode WNN de Talavera-Llames et al. (2016) : "
               "réglée par le même protocole, elle atteint 15,42 kW, à moins d'un kilowatt du "
               "Random Forest de la comparaison finale (14,64 kW).",
               align="J", border=0, fill=True)

# ---------------- 1. Données----------------
pdf.add_page()
pdf.h1("1. Données et objectif")
pdf.body(
    "Le fichier Elec-train.xlsx contient la consommation électrique (kW) et la température "
    "extérieure (degrés C) d'un bâtiment, mesurées toutes les 15 minutes. L'historique exploitable "
    "pour la consommation va du 01/01/2010 01:15 au 18/02/2010 23:45, soit 4 699 observations ; "
    "les 96 lignes suivantes (le 19/02/2010) ont leur consommation manquante mais leur température "
    "connue. L'objectif du sujet est de prévoir ces 96 valeurs de consommation."
)
pdf.body(
    "Avec un échantillonnage de 15 minutes, la fréquence journalière vaut 96 pas : c'est la période "
    "saisonnière retenue pour toutes les méthodes. Deux particularités du fichier ont du être "
    "traitées explicitement :"
)
pdf.bullet("La première cellule de la colonne Timestamp est une vraie date Excel (lue comme le "
           "nombre 40179,05...) alors que les suivantes sont du texte au format m/j/aaaa h:mm. "
           "Un parseur dédié convertit les deux formats en POSIXct.")
pdf.bullet("Le 18/02/2010, la consommation présente un trou matérialisé par 11 valeurs à 0 kW. "
           "Ces valeurs, physiquement improbables, sont passées à NA puis réinterpolées "
           "linéairement (na_interpolation, package imputeTS) avant modélisation, pour ne pas "
           "biaiser les critères d'estimation.")
pdf.body(
    "Le test de Box-Pierce (lag = 2x96) donne X-squared = 219 517, p-value < 2,2e-16 : la série "
    "est fortement autocorrélée, ce qui confirme l'interet d'une modélisation par séries "
    "temporelles plutôt que par une moyenne statique."
)
pdf.figure("img01.png", "Figure 1 - Consommation électrique et température extérieure, "
                        "janvier à février 2010.", 140)

# ---------------- 2. Exploration ----------------
pdf.h1("2. Exploration : saisonnalité et structure")
pdf.body(
    "Les diagrammes saisonniers en coordonnées polaires (figure 2) mettent en évidence une "
    "saisonnalité journalière très marquée pour les deux variables : la consommation suit un profil "
    "régulier bas la nuit et pic en journée, et la température un cycle quotidien analogue. "
    "Cette régularité justifie pleinement l'usage d'une fréquence de 96 et des retards "
    "journaliers en entrée des modèles à variables explicatives."
)
pdf.figure("img02.png", "Figure 2 - Profil journalier de la consommation (ggseasonplot, fréquence 96).", 105)
pdf.figure("img03.png", "Figure 3 - Profil journalier de la température extérieure.", 105)
pdf.body(
    "L'ACF (figure 4) décroit presque linéairement, signe d'une dépendance longue"
    "La PACF (lag.max = 672 = 7 jours) présente un pic dominant au "
    "lag 1, puis des pics plus petits au lag 96 et à ses harmoniques J-2, J-3 ; au-delà de J-5 "
    "elle retombe dans le bandeau de bruit. C'est cette lecture qui fixe les retards retenus "
    "pour les méthodes à variables explicatives : lag 1 et J-1 à J-5, soit 1, 96, 192, 288, 384 "
    "et 480. La différence saisonnière d'ordre 96 (figure 5) stationnarise la série, ce qui "
    "oriente vers une écriture SARIMA avec D = 1 et S = 96."
)
pdf.figure_pair("img04.png", "img05.png", "Figure 4 - ACF (gauche) et PACF (droite) de la consommation.")
pdf.figure("img11.png", "Figure 5 - Série différenciée saisonnièrement (lag 96) : ACF et PACF.", 120)

# ---------------- 3. Méthodes ----------------
pdf.add_page()
pdf.h1("3. Méthodes testées et réglage des hyperparamètres")
pdf.body(
    "Le sujet demande de tester les méthodes vues en cours et de régler leurs hyperparamètres. "
    "Les six méthodes suivantes ont été mises en œuvre (cf.cours) "
    "(electricity.pdf, sanfran, uschange) adaptés au pas de 15 minutes. La LSTM n'est pas "
    "testée "
)
pdf.data_table(["Méthode", "Hyperparamètres et procedure de réglage"],
          TUNING, [30, 150])
pdf.ln(3)
pdf.body(
    "Quatre précisions méthodologiques sont importantes :"
)
pdf.bullet("Covariables connues d'avance : seule la température du 19/02 est fournie par le "
           "sujet. Avec le jour de la semaine (six indicatrices, dimanche en référence), elles "
           "forment la matrice xreg à sept colonnes utilisée par le SARIMA et le NNETAR, et "
           "complétées par les six lags pour le RF, le SVM et le XGBoost.")
pdf.bullet("Holt-Winters : appliqué à un numeric simple (sous-ensemble de la CV), "
           "HoltWinters() perd la fréquence et échoue dans decompose() sans message explicite ; "
           "il faut reconstruire un ts(..., frequency = 96) à chaque origine.")
pdf.bullet("NNETAR : les retards de la série sont pilotés par p (ordre AR de la série "
           "désaisonnalisée, choisi par la fonction) et P = 1 (la journée précédent), avec "
           "repeats = 20 moyennes sur les réseaux.")
pdf.bullet("SVM : predict.svm() renvoie silencieusement un vecteur de longueur 0 sur un newdata "
           "vectoriel, ce qui pourrit la boucle de prévision récursive sans message ; d'où le "
           "newdata passé en matrice, comme le matrix(newdata, 1, 12) du cours.")

# ---------------- 4. Protocole ----------------
pdf.h1("4. Protocole de comparaison")
pdf.body(
    "La comparaison repose sur une validation glissante à trois origines (rolling-origin), "
    "seulement compatible avec la contrainte d'une série unique sans répétitions. Les jours de "
    "validation sont les 16, 17 et 18 février 2010, soit les trois derniers jours disponibles : "
    "chaque origine est ainsi de plus en plus proche du jour à prévoir"
)
pdf.body(
    "À chaque origine, chaque méthode est réentraînée sur tout l'historique précédent"
    "Les lags utilisés pour prévoir le jour J proviennent de J-1 à J-5 et "
    "les covariables température réelle du jour et jour de la semaine"
)
pdf.bullet("RMSE en kW, métrique de décision pour la sélection ;")
pdf.bullet("MAPE en %, pour la lecture en erreur relative.")
pdf.body(
    "Je n'ai pas pu utiliser tsCV() sur toutes les origines possibles : un seul auto.arima() "
    "avec sept covariables sur les ~4 700 points met environ 2 à 3 minutes sur ma machine, ce "
    "qui rend le balayage complet infaisable. C'est ce qui m'a conduit à me limiter à trois "
    "origines journalières, les plus proches du 19/02 à prévoir."
)

# ---------------- 5. Résultats ----------------
pdf.add_page()
pdf.h1("5. Résultats de la comparaison")
pdf.body("RMSE (kW) par jour de validation puis moyenne sur les trois jours, classée par RMSE "
         "moyen croissant ; le MAPE moyen est rappelé en dernière colonne :")
pdf.data_table(["Méthode", "16/02", "17/02", "18/02", "RMSE moy.", "MAPE moy. (%)"],
          RESULTATS,
          [36, 25, 25, 25, 30, 29], highlight_first=True)
pdf.ln(4)
pdf.body(
    "Le NNETAR avec covariables arrive en tête (17,25 kW), devant le SARIMA à covariables "
    "(18,14 kW) et le Random Forest (19,93 kW). Le SVM (20,80 kW) et Holt-Winters (22,36 kW) "
    "suivent ; XGBoost en dernier (28,98 kW)"
    "Le MAPE moyen désigne le même vainqueur que le RMSE"
)
pdf.body(
    "Les méthodes exploitant la température et le calendrier (NNETAR, SARIMA à covariables) "
    "devancent le SES purement univarié"
    "XGBoost est dernier"
)

# ---------------- 6. Preuve de bonne spécification ----------------
pdf.h1("6. Verification des modèles")
pdf.body(
    "La référence univariée auto.arima() retient ARIMA(5,0,0)(0,1,0)[96] avec transformation "
    "Box-Cox (lambda = 0,50)"
    "La figure 6 montre le contrôle des résidus "
    "(checkresiduals) : le test de Ljung-Box donne Q* = 1443,8, p-value < 2,2e-16"
    "On rejette H0."
)
pdf.figure("img09.png", "Figure 6 - Contre-vérification des résidus du SARIMA univarié "
                        "(auto.arima, checkresiduals).", 135)
pdf.body(
    "Le modèle univarié laisse donc de l'autocorrelation résiduelle"
)

# ---------------- 7. Prévision ----------------
pdf.add_page()
pdf.h1("7. Prévision finale du 19 février 2010")
pdf.body(
    "Le NNETAR étant sélectionné par la cross-validation, il est réentraîné sur l'integralite "
    "de l'historique (01/01 - 18/02, 4 699 points) avec la matrice de "
    "covariables, puis forecast(fit, h = 96, xreg) fournit les 96 pas du 19 février."
    "les indicatrices du jour de la semaine sont utilisée car connues d'avance"
)
pdf.figure("img12.png", "Figure 7 - Sept derniers jours observés et prévision du 19/02 par le "
                        "NNETAR (forecast, h = 96, xreg).", 140)
pdf.body(
    "La prévision (MEDHI_FAMIBELLE.xlsx, 96 lignes x 1 colonne) est "
    "comprise entre 153,3 et 309,1 kW pour une moyenne de 231,1 kW, soit un domaine en accord "
    "avec l'historique recent."
)

# ---------------- 8. Partie 2 : WNN ----------------
pdf.h1("8. Partie 2 : méthode WNN et comparaison")
pdf.body(
    "La deuxieme partie du sujet demande d'implementer en R la méthode WNN décrite en "
    "Section 3.1 de Talavera-Llames et al. (2016) et de la comparer aux modèles précédents. "
    "L'implementation (wnn() dans WNN.R) s'appuie sur knn_forecasting() "
    "du package CRAN tsfknn (Martinez et al., 2019)."
)
pdf.body(
    "La fonction est d'abord illustrée sur la série co2 demandée par le sujet (figure 8) : avec "
    "m = 24, k = 3, elle atteint un RMSE de 0,36 ppm sur les 12 derniers mois"
)
pdf.figure("img13.png", "Figure 8 - Exemple wnn() sur co2 (12 derniers mois en test, pointillés "
                        "noirs = valeurs réelles).", 130)
pdf.body(
    "Sur Elec-train, les deux hyperparamètres de WNN (fenêtre m et k) sont réglés sur une "
    "grille m x k par le même rolling-origin à trois origines : le meilleur compromis est "
    "m = 384 (quatre jours de passé), k = 15, RMSE moyen 15,42 kW"
)
pdf.data_table(["Méthode", "RMSE (kW)", "MAE (kW)"],
          [("RandomForest (Partie 1)", "14.64", "11.39"),
           ("WNN (m = 384, k = 15)", "15.42", "12.02"),
           ("SVM (Partie 1)", "15.65", "12.16"),
          ],
          [78, 46, 46], highlight_first=True)
pdf.ln(3)
pdf.body(
    "WNN finit à 0,78 kW du Random Forest (14,64 kW)"
    "Le livrable Excel de la Partie 1 (NNETAR, sélectionné "
    "par la cross-validation de la section 5) est conserve comme prédiction officielle ; la "
    "prévision WNN du 19/02 est fournie en parallèle (MEDHI_FAMIBELLE_WNN.xlsx) : 148,6 à "
    "306,7 kW, moyenne 227,7 kW,"
)
pdf.figure("img15.png", "Figure 9 - RMSE par origine de validation, WNN vs RF et SVM.", 130)
pdf.figure("img14.png", "Figure 10 - Prévision WNN du 19/02 superposée à l'historique.", 130)

# ---------------- 9. Limites ----------------
pdf.h1("9. Limites et suites")
pdf.bullet("Trois origines seulement, imposées par le temps de calcul : un auto.arima avec "
           "sept covariables à fréquence 96 met 2 à 3 minutes sur ma machine, ce qui rend le "
           "tsCV() complet infaisable.")
pdf.bullet("Le trou du 18/02 est interpolé : le jour de validation le plus proche du jour cible "
           "repose donc partiellement sur des valeurs estimées.")
pdf.bullet("Les réglages restent ceux du cours pour XGBoost (max_depth = 10, eta = 0,5) et par "
           "défaut pour le RF et le SVM")
pdf.bullet("La LSTM n'est pas testée : le cours n'en donne pas de code complet")

pdf.output(OUT)
print("PDF génère :", OUT)
