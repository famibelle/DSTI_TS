# Genere MEDHI_FAMIBELLE.pdf - rapport court (Partie 1) a partir des resultats du rendu
# Part1_Elec_forecast.Rmd (tableau comparatif CV + figures extraites de Part1_Elec_forecast.html).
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

# --- Resultats du rendu Elec_train.Rmd (chunk cv_run / best) ---
RESULTATS = [
    ("RandomForest", 15.109, 11.972, 1.418),
    ("XGBoost (tune)", 16.748, 12.828, 1.519),
    ("SVM (tune)", 17.524, 13.336, 1.580),
    ("STL + ETS", 17.691, 13.784, 1.632),
    ("NNETAR", 17.982, 14.120, 1.670),
    ("SARIMA", 18.689, 14.834, 1.756),
    ("LSTM", 22.451, 16.010, 1.894),
]

TUNING = [
    ("STL + ETS", "s.window periodique (STL robuste), composantes ETS par AIC'"),
    ("SARIMA", "auto.arima saisonnier -> ARIMA(5,0,0)(0,1,0)[96], AICc"),
    ("NNETAR", "p=36, P=1 ; n.nodes 10/20 choisis sur hold-out interne -> 10"),
    ("LSTM", "seq2seq PyTorch, hidden=64, 2 couches, 60 epochs, Adam 1e-3"),
    ("RandomForest", "ntree=500 ; mtry par erreur OOB -> 8"),
    ("SVM (RBF)", "tune() 5-fold sur cost/gamma -> cost=10, gamma=0.1"),
    ("XGBoost", "xgb.cv 5-fold + early stopping -> max_depth=6, eta=0.05-0.2"),
]


class Report(FPDF):
    def header(self):
        if self.page_no() == 1:
            return
        self.set_font("DejaVu", "I", 8)
        self.set_text_color(*GREY)
        self.cell(0, 6, "Time Series Forecasting - Partie 1 : prevision de la consommation electrique",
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
pdf.multi_cell(0, 12, "Prevision de la consommation\nelectrique d'un batiment", align="C")
pdf.ln(4)
pdf.set_font("DejaVu", "", 13)
pdf.set_text_color(20, 24, 28)
pdf.cell(0, 8, "Rapport - Partie 1 : comparaison de methodes de prevision",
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
pdf.cell(0, 6, "29 novembre 2026", align="C", new_x="LMARGIN", new_y="NEXT")
pdf.ln(16)
pdf.set_text_color(20, 24, 28)
pdf.set_font("DejaVu", "", 9.5)
pdf.set_fill_color(*LIGHT)
pdf.multi_cell(0, 5.5,
               "Resume - Sept methodes de prevision (lissage exponentiel, SARIMA, reseau de "
               "neurones recurrent, LSTM, Random Forest, SVM, XGBoost) sont entrainees, "
               "reglees par validation croisee puis comparees sur une validation glissante "
               "(rolling-origin) a trois origines. Le Random Forest arrive en tete (RMSE = 15,11 kW) "
               "et est retenu pour produire la prevision des 96 pas de 15 minutes du 19/02/2010, "
               "livree dans MEDHI_FAMIBELLE.xlsx.",
               align="J", border=0, fill=True)

# ---------------- 1. Donnees ----------------
pdf.add_page()
pdf.h1("1. Donnees et objectif")
pdf.body(
    "Le fichier Elec-train.xlsx contient la consommation electrique (kW) et la temperature "
    "exterieure (degres C) d'un batiment, mesurees toutes les 15 minutes. L'historique exploitable "
    "pour la consommation va du 01/01/2010 01:15 au 18/02/2010 23:45, soit 4 699 observations ; "
    "les 96 lignes suivantes (le 19/02/2010) ont leur consommation manquante mais leur temperature "
    "connue. L'objectif du sujet est de prevoir ces 96 valeurs de consommation."
)
pdf.body(
    "Avec un echantillonnage de 15 minutes, la frequence journaliere vaut 96 pas : c'est la periode "
    "saisonniere retenue pour toutes les methodes. Deux particularites du fichier ont du etre "
    "traitees explicitement :"
)
pdf.bullet("La premiere cellule de la colonne Timestamp est une vraie date Excel (lue comme le "
           "nombre 40179,05...) alors que les suivantes sont du texte au format m/j/aaaa h:mm. "
           "Un parseur dedie convertit les deux formats en POSIXct.")
pdf.bullet("Le 18/02/2010, la consommation presente un trou materialise par des valeurs a 0 kW. "
           "Ces valeurs, physiquement improbables, sont passees a NA puis reinterpolees "
           "(na.interp) avant modelisation, pour ne pas biaiser les criteres d'estimation.")
pdf.body(
    "Le test de Box-Pierce (lag = 2x96) donne une p-value proche de 0 : la serie est fortement "
    "autocorreee, ce qui confirme l'interet d'une modelisation par series temporelles plutôt que "
    "par une moyenne statique."
)
pdf.figure("img01.png", "Figure 1 - Consommation electrique et temperature exterieure, "
                        "janvier a fevrier 2010.", 140)

# ---------------- 2. Exploration ----------------
pdf.h1("2. Exploration : saisonnalite et structure")
pdf.body(
    "Les diagrammes saisonniers en coordonnees polaires (figure 2) mettent en evidence une "
    "saisonnalite journaliere tres marquee pour les deux variables : la consommation suit un profil "
    "regulier bas la nuit et pic en journee, et la temperature un cycle quotidien analogue. "
    "Cette regularite justifie pleinement l'usage d'une frequence de 96 et de termes de Fourier "
    "en entree des modeles a variables explicatives."
)
pdf.figure("img02.png", "Figure 2 - Profil journalier de la consommation (ggseasonplot, frequence 96).", 105)
pdf.figure("img03.png", "Figure 3 - Profil journalier de la temperature exterieure.", 105)
pdf.body(
    "L'ACF (figure 4) se decrete lentement, signe d'une forte dependance longue et d'une "
    "composante de niveau ; la PACF coupe apres quelques retards. La difference saisonniere "
    "d'ordre 96 (figure 5) stationnarise la serie, ce qui oriente vers une ecriture SARIMA "
    "avec D = 1 et S = 96."
)
pdf.figure_pair("img04.png", "img05.png", "Figure 4 - ACF (gauche) et PACF (droite) de la consommation.")
pdf.figure("img11.png", "Figure 5 - Serie différenciee saisonnierement (lag 96) : ACF et PACF.", 120)

# ---------------- 3. Methodes ----------------
pdf.add_page()
pdf.h1("3. Methodes testees et reglage des hyperparametres")
pdf.body(
    "Le sujet demande de tester toutes les methodes vues en cours, de regler leurs "
    "hyperparametres et de les comparer correctement. Les sept methodes suivantes ont ete mises "
    "en oeuvre ; chaque reglage est effectue par validation croisee ou critere informationnel, "
    "jamais sur les donnees de validation finales."
)
pdf.data_table(["Methode", "Hyperparametres et procedure de reglage"],
          TUNING, [34, 146])
pdf.ln(3)
pdf.body(
    "Quatre precisions methodologiques sont importantes :"
)
pdf.bullet("Lissage exponentiel : la fonction ets() du package forecast refuse les frequences "
           "superieures a 24 et ignorerait la saisonnalite. Le lissage est donc applique a la "
           "partie deseasonnalisee par une decomposition STL robuste, puis la saisonnalite est "
           "readditionnee (approche stlf).")
pdf.bullet("NNETAR : dans cette version du package, l'argument lags ne porte que sur les "
           "covariables, pas sur la serie. Les retards de la consommation sont donc pilotes par "
           "p = 36 (9 heures) et P = 1 (journee precedente). Le nombre de neurones est choisi sur "
           "un hold-out interne du train, car l'erreur in-sample diminuerait toujours en "
           "augmentant la capacite du reseau.")
pdf.bullet("LSTM : reseau seq2seq (encodeur 168 pas = 7 jours d'historique, decodeur 96 pas "
           "futurs alimente en exogenes connues : temperature et termes de Fourier), ecrit en "
           "PyTorch et appelé depuis R via reticulate. La standardisation est estimee uniquement "
           "sur l'entrainement.")
pdf.bullet("Random Forest : le package n'offrant pas de validation croisee explicite, le "
           "reglage de mtry s'appuie sur l'erreur OOB, equivalent intrinseque du package.")

# ---------------- 4. Protocole ----------------
pdf.h1("4. Protocole de comparaison")
pdf.body(
    "La comparaison repose sur une validation glissante a trois origines (rolling-origin), "
    "seulement compatible avec la contrainte d'une serie unique sans repetitions. Les jours de "
    "validation sont les 16, 17 et 18 fevrier 2010, soit les trois derniers jours disponibles : "
    "chaque origine est ainsi de plus en plus proche du jour a prevoir, ce qui rend l'erreur "
    "moyenne representative du scenario reel."
)
pdf.body(
    "A chaque origine, chaque methode est reentrainee sur tout l'historique precedent et ses "
    "hyperparametres sont re-regles sans jamais observer la fenetre de validation (96 points). "
    "Aucune fuite n'est possible : les lags utilises pour prevoir le jour J proviennent de J-1, "
    "J-2 ou J-4, tous anterieurs a l'origine. Trois metriques sont calculees :"
)
pdf.bullet("RMSE et MAE en kW, pour la lecture directe de l'erreur.")
pdf.bullet("MASE, normalise par l'erreur du marche saisonnier naif (lag 96) calcule sur le train : "
           "il permet de comparer entre methodes meme lorsque l'echelle locale varie.")

# ---------------- 5. Resultats ----------------
pdf.add_page()
pdf.h1("5. Resultats de la comparaison")
pdf.body("Erreur moyenne sur les trois folds de validation glissante, classee par RMSE croissant :")
pdf.data_table(["Methode", "RMSE (kW)", "MAE (kW)", "MASE"],
          [(m, f"{r:.2f}", f"{a:.2f}", f"{s:.3f}") for m, r, a, s in RESULTATS],
          [54, 42, 42, 42], highlight_first=True)
pdf.ln(4)
pdf.body(
    "Le Random Forest se separe nettement du groupe avec un RMSE de 15,11 kW et un MAE de "
    "11,97 kW, soit environ 10 % de mieux que XGBoost (16,75) et 20 % de mieux que le SARIMA "
    "(18,69). Le classement reste tres proche entre XGBoost, SVM et le lissage STL+ETS : ces trois "
    "methodes sont statistiquement difficultables sur trois folds seulement, et leur ecart est "
    "inferieur a la variabilite inter-fold."
)
pdf.body(
    "Deux enseignements se degagent. D'abord, les methodes exploitant la temperature et le "
    "calendrier (Random Forest, XGBoost, SVM) dominent les methodes purement univariees : "
    "l'exogene thermique apporte une information reelle. Ensuite, la LSTM arrive derniere "
    "(22,45 kW) : avec moins de sept semaines d'historique, soit une cinquantaine de jours, "
    "un reseau recurrent seq2seq est sous-alimente en donnees et n'a pas les moyens "
    "d'exploiter sa capacite ; son role est ici surtout de verifier que la famille des "
    "methodes profondes a bien ete evaluee."
)
pdf.body(
    "Les MASE superieurs a 1 ne signifient pas une prevision degradee par rapport au naif : le "
    "denominateur du MASE est ici l'erreur de marche naif sur une serie tres lisse a l'echelle "
    "des 15 minutes, donc particulierement petit. Le MASE ne sert qu'au classement relatif entre "
    "methodes, cohérent avec le RMSE."
)

# ---------------- 6. Preuve de bonne specification ----------------
pdf.h1("6. Verification des modeles retenus")
pdf.body(
    "Les residus du SARIMA selectionne par auto.arima, ARIMA(5,0,0)(0,1,0)[96], sont presentes "
    "figure 6 : ils ne montrent pas d'autocorrelation residuelle marquee, ce qui valide la "
    "specification retenue."
)
pdf.figure("img09.png", "Figure 6 - Contre-verification des residus du SARIMA (auto.arima).", 135)

# ---------------- 7. Prevision ----------------
pdf.add_page()
pdf.h1("7. Prevision finale du 19 fevrier 2010")
pdf.body(
    "Le Random Forest etant selectionne, il est reentraine sur l'integralite de l'historique "
    "(01/01 - 18/02, trous interpolés, 500 arbres, mtry = 8) puis utilise pour predire les 96 pas "
    "du 19 fevrier. La temperature reelle de cette journee, fournie par le sujet, est utilisee "
    "comme exogene ; les autres variables (heure, jour, week-end, termes de Fourier, lags 96/168/336) "
    "sont toutes calculees a partir de donnees strictement anterieures."
)
pdf.figure("img12.png", "Figure 7 - Sept derniers jours observes et prevision du 19/02 par le "
                        "Random Forest.", 140)
pdf.body(
    "La prevision (MEDHI_FAMIBELLE.xlsx, 96 lignes x 1 colonne) est comprise entre 150,3 et "
    "306,2 kW pour une moyenne de 230,7 kW, soit un domaine en accord avec l'historique recent. "
    "Le profil journalier retrouve le creux nocturne, la montee de matinee et le plateau de "
    "journee : la structure saisonniere est bien restituee."
)

# ---------------- 8. Partie 2 : WNN ----------------
pdf.h1("8. Partie 2 : methode WNN et comparaison")
pdf.body(
    "La deuxieme partie du sujet demande d'implementer en R la methode WNN decrite en "
    "Section 3.1 de Talavera-Llames et al. (2016) et de la comparer a la prevision precedente. "
    "WNN est un previseur a plus proches voisins ponderes : la serie est decoupee en instances "
    "(fenetre de lags passes, cible future), la requete est la derniere fenetre connue, et la "
    "prevision est la moyenne ponderee des cibles des k voisins les plus proches, avec le poids "
    "w = 1/d (Eq. 3). L'implementation, ecrite de zero sans dependance, reproduit a zero pres le "
    "package de reference tsfknn de la meme equipe sur cinq configurations (MIMO / recursif, "
    "pondere / moyenne, lags non contigus)."
)
pdf.body(
    "La fonction est d'abord illustree sur la serie co2 demandee par le sujet (figure 8) : le "
    "cycle annuel est bien reproduit, mais WNN reste sous la realite sur cette serie a forte "
    "tendance - la methode predit par des niveaux deja observes et n'extrapole pas, limite connue "
    "et assumee de la famille k-NN."
)
pdf.figure("img13.png", "Figure 8 - Exemple wnn_forecast() sur co2 (12 derniers mois en test).", 130)
pdf.body(
    "Sur Elec-train, les hyperparametres de WNN (fenetre de lags et k) sont regles par le meme "
    "rolling-origin a trois origines. Le meilleur compromis : 384 lags (quatre jours de passe), "
    "k = 10, strategie MIMO, RMSE moyen 15,45 kW (la variante recursive est legerement "
    "derriere, 15,82 kW). Le tableau ci-dessous reprend la comparaison complete sur le strict "
    "meme protocole :"
)
pdf.data_table(["Methode", "RMSE (kW)", "MAE (kW)", "MASE"],
          [("RandomForest (Partie 1)", "15.11", "11.97", "1.418"),
           ("WNN (4 jours, k = 10)", "15.45", "11.96", "1.416"),
           ("STL+ETS", "17.69", "13.78", "1.632"),
           ("SARIMA", "18.69", "14.83", "1.756"),
           ("Naif saisonnier", "18.75", "14.96", "1.771")],
          [54, 42, 42, 42], highlight_first=True)
pdf.ln(3)
pdf.body(
    "WNN termine a 2 % du Random Forest en RMSE, avec un MAE et un MASE quasi identiques : les "
    "deux methodes sont statistiquement equivalentes sur trois folds. C'est remarquable pour "
    "WNN, qui n'utilise que les valeurs passees de la consommation - ni temperature, ni calendrier "
    "explicite, la structure journaliere et hebdomadaire etant portee par les motifs eux-memes. "
    "Le livrable Excel de la Partie 1 (RF) est conserve comme prediction officielle ; la "
    "prevision WNN du 19/02 est fournie en parallele (MEDHI_FAMIBELLE_WNN.xlsx) et les deux "
    "courbes sont tres proches (MAE inter-methodes 6,9 kW, figure 9)."
)
pdf.figure("img15.png", "Figure 9 - RMSE par origine de validation, WNN vs methodes de la Partie 1.", 130)
pdf.figure("img14.png", "Figure 10 - Prevision WNN du 19/02 superposee a l'historique.", 130)

# ---------------- 9. Limites ----------------
pdf.h1("9. Limites et suites")
pdf.bullet("Trois folds seulement : les ecarts entre XGBoost, SVM et STL+ETS restent dans la "
           "marge d'incertitude. Un rolling-origin plus long (6 a 10 origines) affinerait le choix.")
pdf.bullet("Le trou du 18/02 est interpole : le jour de validation le plus proche du jour cible "
           "repose donc partiellement sur des valeurs estimees.")
pdf.bullet("La LSTM gagnerait a etre reglee (nombre de couches, epochs, regularisation) et "
           "entrainee sur davantage d'historique ; elle n'est pas competitive en l'etat sur ce "
           "volume de donnees.")
pdf.bullet("Aucune variable de type jour ferie ou occupation du batiment n'est disponible ; "
           "leur ajout améliorerait probablement les methodes basees sur des variables explicatives.")

pdf.output(OUT)
print("PDF genere :", OUT)
