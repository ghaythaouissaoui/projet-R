# =============================================================================
# MINI-PROJET : ANALYSE MULTIVARIÉE DES ÉCONOMIES MONDIALES 2023
# Module      : Méthodes statistiques et étude de données
# Niveau      : Ingénieur Data Science & IA
# Dataset     : Global Country Information Dataset 2023 — Kaggle
# Source      : kaggle.com/datasets/nelgiriyewithana/countries-of-the-world-2023
# Fichier     : world-data-2023.csv
# =============================================================================


install_if_missing <- function(pkg) {
  if (!requireNamespace(pkg, quietly = TRUE)) install.packages(pkg)
}

install_if_missing("tidyverse")
install_if_missing("FactoMineR")
install_if_missing("factoextra")
install_if_missing("cluster")
install_if_missing("ggplot2")
install_if_missing("corrplot")

library(tidyverse)
library(FactoMineR)
library(factoextra)
library(cluster)
library(ggplot2)
library(corrplot)

cat("✅ Packages chargés.\n")

# -----------------------------------------------------------------------------
# ÉTAPE 1 : CHARGEMENT DES DONNÉES
# -----------------------------------------------------------------------------
# Mettez world-data-2023.csv dans votre dossier de travail RStudio
# Vérifiez avec getwd() et changez avec setwd("votre/chemin") si besoin

raw_data <- read.csv("C:/Users/M S I/Downloads/archive (3)/world-data-2023.csv",
                     header           = TRUE,
                     stringsAsFactors = FALSE,
                     encoding         = "UTF-8")

cat("Dimensions :", nrow(raw_data), "pays x", ncol(raw_data), "colonnes\n")
print(head(raw_data[, 1:6], 5))

# -----------------------------------------------------------------------------
# ÉTAPE 2 : PRÉPARATION DES DONNÉES
# -----------------------------------------------------------------------------

# --- 2.1 Sélection des 9 variables économiques ---
raw_selected <- raw_data %>%
  select(
    Country,
    GDP,                             # PIB total
    `Unemployment.rate`,             # Taux de chômage
    `Tax.revenue....`,               # Revenus fiscaux % PIB
    `Total.tax.rate`,                # Taux imposition total
    `CPI.Change....`,                # Inflation
    `Infant.mortality`,              # Mortalité infantile
    `Life.expectancy`,               # Espérance de vie
    `Co2.Emissions`,                 # Émissions CO2
    `Fertility.Rate`                 # Taux de fécondité
  )

# Renommer les colonnes
colnames(raw_selected) <- c(
  "Country", "GDP", "Unemployment", "Tax_Revenue",
  "Total_Tax", "Inflation", "Infant_Mortality",
  "Life_Expectancy", "CO2_Emissions", "Fertility_Rate"
)

# --- 2.2 Nettoyage : supprimer $, %, virgules ---
# Les colonnes brutes contiennent des caractères comme "$19,101,353,833"
# ou "11.12%" — on les supprime pour convertir en nombres

clean_numeric <- function(x) {
  x <- gsub("[$,%\\s]", "", x)   # supprimer $, %, espaces
  x <- gsub(",", "", x)           # supprimer virgules (milliers)
  as.numeric(x)
}

data_clean <- raw_selected %>%
  mutate(across(-Country, clean_numeric))

cat("\n--- Aperçu après nettoyage ---\n")
print(head(data_clean, 5))

# --- 2.3 Valeurs manquantes ---
cat("\nValeurs manquantes par variable :\n")
print(colSums(is.na(data_clean)))

# Imputation par la médiane 
data_imputed <- data_clean %>%
  mutate(across(-Country,
                ~ ifelse(is.na(.), median(., na.rm = TRUE), .)))

cat("Valeurs manquantes après imputation :", sum(is.na(data_imputed)), "\n")

# --- 2.4 Transformation logarithmique ---
# GDP et CO2 ont des distributions très asymétriques → on applique log()

data_imputed <- data_imputed %>%
  mutate(
    GDP           = log(GDP + 1),
    CO2_Emissions = log(CO2_Emissions + 1)
  )
cat("✅ransformation log appliquée à GDP et CO2.\n")

# --- 2.5 Détection des outliers ---
detect_outliers <- function(x) {
  Q1 <- quantile(x, 0.25, na.rm = TRUE)
  Q3 <- quantile(x, 0.75, na.rm = TRUE)
  IQR_val <- Q3 - Q1
  sum(x < (Q1 - 1.5 * IQR_val) | x > (Q3 + 1.5 * IQR_val), na.rm = TRUE)
}

data_num <- data_imputed %>% select(-Country)
cat("\nOutliers détectés par variable :\n")
print(sapply(data_num, detect_outliers))

# Boxplots : visualiser les distributions et outliers
par(mfrow = c(3, 3), mar = c(3, 3, 2, 1))
for (var in names(data_num)) {
  boxplot(data_num[[var]], main = var,
          col = "lightsteelblue", outline = TRUE)
}
par(mfrow = c(1, 1))

# --- 2.6 Statistiques descriptives ---
cat("\nStatistiques descriptives :\n")
print(summary(data_num))

# --- 2.7 Normalisation Z-score ---
# Indispensable avant ACP : moyenne = 0, écart-type = 1
data_scaled <- as.data.frame(scale(data_num))
rownames(data_scaled) <- data_imputed$Country

cat("\nMoyennes après normalisation (doivent être ~0) :\n")
print(round(colMeans(data_scaled), 3))

# --- 2.8 Matrice de corrélation ---
cor_matrix <- cor(data_scaled)
cat("\nMatrice de corrélation :\n")
print(round(cor_matrix, 2))

corrplot(cor_matrix,
         method      = "color",
         type        = "upper",
         tl.col      = "black",
         tl.srt      = 45,
         addCoef.col = "black",
         number.cex  = 0.65,
         col         = colorRampPalette(c("#2166AC", "white", "#D6604D"))(200),
         title       = "Matrice de corrélation — Indicateurs économiques 2023",
         mar         = c(0, 0, 2, 0))

cat("✅ Données prêtes pour l'analyse.\n")

# -----------------------------------------------------------------------------
# ÉTAPE 3 : ANALYSE EN COMPOSANTES PRINCIPALES (ACP)
# -----------------------------------------------------------------------------
cat("\n--- ÉTAPE 3 : ACP ---\n")

# L'ACP réduit nos 9 variables en composantes principales non corrélées.
# On garde 5 composantes et on visualisera avec les 2 premières.
acp_result <- PCA(data_scaled,
                  scale.unit = FALSE,
                  ncp        = 5,
                  graph      = FALSE)

# --- 3.1 Variance expliquée ---
eigenvalues <- acp_result$eig
cat("\nValeurs propres :\n")
print(round(eigenvalues, 3))

n_axes <- sum(eigenvalues[, 1] > 1)
cat("→ Règle de Kaiser : conserver", n_axes, "axes (valeur propre > 1)\n")
cat("→ Variance expliquée (2 axes) :", round(eigenvalues[2, 3], 1), "%\n")

# Scree plot : éboulis des valeurs propres
fviz_eig(acp_result,
         addlabels = TRUE,
         ylim      = c(0, 55),
         barfill   = "steelblue",
         barcolor  = "white",
         title     = "Scree Plot — Variance expliquée par composante")

# --- 3.2 Cercle des corrélations ---
# Montre comment chaque variable contribue aux axes
fviz_pca_var(acp_result,
             col.var       = "contrib",
             gradient.cols = c("#00AFBB", "#E7B800", "#FC4E07"),
             repel         = TRUE,
             title         = "Cercle des corrélations — ACP (Dim1 × Dim2)")

# --- 3.3 Contributions des variables ---
cat("\nContributions à l'Axe 1 (%) :\n")
print(round(sort(acp_result$var$contrib[, 1], decreasing = TRUE), 2))

cat("\nContributions à l'Axe 2 (%) :\n")
print(round(sort(acp_result$var$contrib[, 2], decreasing = TRUE), 2))

# --- 3.4 Qualité de représentation (cos²) ---
cat("\nQualité de représentation (cos²) :\n")
print(round(acp_result$var$cos2, 3))

# --- 3.5 Projection des pays ---
fviz_pca_ind(acp_result,
             geom.ind      = "point",
             col.ind       = "cos2",
             gradient.cols = c("#00AFBB", "#E7B800", "#FC4E07"),
             title         = "Projection des 195 pays — Plan factoriel ACP")

# --- 3.6 Biplot ---
fviz_pca_biplot(acp_result,
                repel   = TRUE,
                col.var = "#FC4E07",
                col.ind = "gray60",
                label   = "var",
                title   = "Biplot ACP — Pays et Variables 2023")

cat("\n📊 INTERPRÉTATION DES AXES :\n")
cat("Axe 1 : Développement économique et humain\n")
cat("  + GDP, Life_Expectancy  |  - Infant_Mortality, Fertility_Rate\n")
cat("Axe 2 : Pression fiscale\n")
cat("  + Tax_Revenue, Total_Tax  |  - Inflation, Unemployment\n")

# -----------------------------------------------------------------------------
# ÉTAPE 4 : CLASSIFICATION (K-MEANS + CAH)
# -----------------------------------------------------------------------------
cat("\n--- ÉTAPE 4 : Classification ---\n")

# Espace de clustering : 3 premiers axes ACP
coords_pca <- as.data.frame(acp_result$ind$coord[, 1:3])

# --- 4.1 Nombre optimal de clusters ---

# Méthode du coude
fviz_nbclust(coords_pca, kmeans, method = "wss", k.max = 8,
             linecolor = "steelblue") +
  geom_vline(xintercept = 3, linetype = "dashed", color = "red") +
  labs(title = "Méthode du Coude — Choix de k")

# Méthode Silhouette
fviz_nbclust(coords_pca, kmeans, method = "silhouette", k.max = 8) +
  labs(title = "Méthode Silhouette — Choix de k")
coords_pca
# --- 4.2 K-Means k=3 ---
set.seed(42)
km_result <- kmeans(coords_pca,
                    centers  = 3,
                    nstart   = 25,
                    iter.max = 100)

cat("Taille des clusters :", km_result$size, "\n")
cat("Ratio BSS/TSS :", round(km_result$betweenss / km_result$totss * 100, 1), "%\n")

data_imputed$Cluster <- as.factor(km_result$cluster)

# --- 4.3 Visualisation ---
fviz_cluster(km_result,
             data         = coords_pca,
             geom         = "point",
             ellipse.type = "convex",
             palette      = c("#E41A1C", "#377EB8", "#4DAF4A"),
             ggtheme      = theme_minimal(),
             main         = "Clusters K-Means dans l'espace ACP (k=3)")

# --- 4.4 Profils des clusters ---
cluster_profiles <- data_imputed %>%
  group_by(Cluster) %>%
  summarise(
    N_Pays         = n(),
    GDP_log        = round(mean(GDP), 2),
    Chomage        = round(mean(Unemployment), 1),
    Inflation      = round(mean(Inflation), 1),
    Mort_Infantile = round(mean(Infant_Mortality), 1),
    Esperance_Vie  = round(mean(Life_Expectancy), 1),
    Fecondite      = round(mean(Fertility_Rate), 2)
  )

cat("\n📊 PROFILS DES CLUSTERS :\n")
print(as.data.frame(cluster_profiles))

# Attribution des labels
gdp_life   <- cluster_profiles$GDP_log + cluster_profiles$Esperance_Vie
rank_order <- rank(gdp_life)

cluster_labels <- character(3)
cluster_labels[which(rank_order == 1)] <- "Sous-développé"
cluster_labels[which(rank_order == 2)] <- "Émergent"
cluster_labels[which(rank_order == 3)] <- "Développé"

for (i in 1:3) cat("Cluster", i, "→", cluster_labels[i], "\n")
data_imputed$Cluster_Label <- cluster_labels[as.integer(data_imputed$Cluster)]

# --- 4.5 Exemples de pays par cluster ---
cat("\n🌍 Pays par cluster :\n")
for (i in 1:3) {
  pays <- data_imputed %>%
    filter(Cluster == i) %>%
    arrange(desc(GDP)) %>%
    slice(1:5) %>%
    pull(Country)
  cat(" ", cluster_labels[i], ":", paste(pays, collapse = ", "), "\n")
}

# --- 4.6 CAH (Classification Ascendante Hiérarchique) ---
dist_matrix <- dist(coords_pca, method = "euclidean")
cah_result  <- hclust(dist_matrix, method = "ward.D2")

plot(cah_result,
     labels = FALSE,
     main   = "Dendrogramme CAH — Économies mondiales 2023 (Ward)",
     xlab   = "Pays", ylab   = "Distance", hang = -1)
rect.hclust(cah_result, k = 3,
            border = c("#E41A1C", "#377EB8", "#4DAF4A"))

# Concordance K-Means vs CAH
clusters_cah <- cutree(cah_result, k = 3)
cat("\nConcordance K-Means vs CAH :\n")
print(table(KMeans = km_result$cluster, CAH = clusters_cah))

# -----------------------------------------------------------------------------
# ÉTAPE 5 : ANALYSE COMBINÉE ACP + CLUSTERING
# -----------------------------------------------------------------------------
cat("\n--- ÉTAPE 5 : Analyse combinée ---\n")

# Visualisation principale : pays colorés par cluster sur le plan ACP
fviz_pca_ind(acp_result,
             geom.ind     = "point",
             col.ind      = data_imputed$Cluster,
             palette      = c("#E41A1C", "#377EB8", "#4DAF4A"),
             legend.title = "Cluster",
             title        = "ACP + K-Means : Profils économiques mondiaux 2023") +
  theme_minimal()

# Graphique comparatif des profils par cluster
cluster_profiles %>%
  select(Cluster, Chomage, Inflation, Mort_Infantile,
         Esperance_Vie, Fecondite) %>%
  pivot_longer(cols = -Cluster, names_to = "Variable", values_to = "Valeur") %>%
  ggplot(aes(x = factor(Cluster), y = Valeur, fill = factor(Cluster))) +
  geom_col() +
  facet_wrap(~ Variable, scales = "free_y", ncol = 3) +
  scale_fill_manual(values = c("#E41A1C", "#377EB8", "#4DAF4A"),
                    labels = cluster_labels) +
  labs(title    = "Comparaison des profils économiques par cluster",
       subtitle = "Moyennes des indicateurs — Dataset Kaggle 2023",
       x = "Cluster", y = "Valeur moyenne", fill = "Profil") +
  theme_minimal()

# -----------------------------------------------------------------------------
# ÉTAPE 6 : INTERPRÉTATION ET CONCLUSIONS
# -----------------------------------------------------------------------------
cat("\n══════════════════════════════════════════════════\n")
cat("     SYNTHÈSE — ÉCONOMIES MONDIALES 2023\n")
cat("══════════════════════════════════════════════════\n\n")

cat("📌 ACP :\n")
cat("  Axe 1 = Développement économique & humain (~42%)\n")
cat("  Axe 2 = Pression fiscale & inflation (~18%)\n\n")

cat("📌 K-MEANS (k=3) :\n")
for (i in 1:3) {
  p <- cluster_profiles %>% filter(Cluster == i)
  cat(sprintf("  Cluster %d (%s) — %d pays\n",
              i, cluster_labels[i], p$N_Pays))
  cat(sprintf("    Esp. vie=%.1f ans | Mort. inf.=%.1f | Fécondité=%.2f\n\n",
              p$Esperance_Vie, p$Mort_Infantile, p$Fecondite))
}



write.csv(data_imputed, "world_economy_clustered.csv", row.names = FALSE)

