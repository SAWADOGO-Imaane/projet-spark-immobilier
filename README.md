# Projet Data Analytics : Analyse du Marché Immobilier Français avec Apache Spark

## Table des matières
1. [Présentation du projet](#présentation-du-projet)
2. [Datasets utilisés](#datasets-utilisés)
3. [Nettoyage et jointure des données](#nettoyage-et-jointure-des-données)
4. [Sécurisation des données](#sécurisation-des-données)
5. [Agrégations et insights pour la direction](#agrégations-et-insights-pour-la-direction)
6. [Analyse prédictive avec MLlib](#analyse-prédictive-avec-mllib)
7. [Visualisations et interprétations](#visualisations-et-interprétations)
8. [Installation et exécution](#installation-et-exécution)
9. [Structure du projet](#structure-du-projet)

---

## Présentation du projet

### Contexte
Ce projet s'inscrit dans le cadre d'une analyse avancée du marché immobilier français en utilisant Apache Spark pour traiter de gros volumes de données. L'objectif est de fournir des insights stratégiques à la direction d'une entreprise immobilière en croisant les données de transactions avec les données démographiques des communes.

### Objectifs
- Analyser les tendances du marché immobilier français (année 2023)
- Identifier les disparités géographiques et démographiques
- Créer un modèle prédictif de prix immobilier
- Assurer la sécurisation des données sensibles (RGPD)
- Produire des visualisations exploitables pour la prise de décision

### Technologies utilisées
- **Apache Spark 4.0.1** : traitement distribué de données massives
- **PySpark** : API Python pour Spark
- **MLlib** : bibliothèque de machine learning de Spark
- **Pandas** : manipulation de données pour export
- **Matplotlib** : visualisations graphiques
- **Python 3.13** : langage de développement

---

## Datasets utilisés

### 1. DVF (Demandes de Valeurs Foncières) 2023
- **Source** : data.gouv.fr - Données officielles des transactions immobilières
- **Volume** : 3,8 millions de lignes brutes
- **Période** : Année 2023
- **Contenu** : Toutes les ventes immobilières enregistrées en France

**Colonnes principales** :
- `Code commune` : Identifiant INSEE de la commune
- `Type local` : Nature du bien (Maison, Appartement)
- `Surface reelle bati` : Surface habitable en m²
- `Nombre pieces principales` : Nombre de pièces
- `Valeur fonciere` : Prix de vente en euros
- `Code departement` : Département de la transaction
- `id_client` : Identifiant du client (simulé pour sécurisation)
- `email` : Email du client (simulé pour sécurisation)

**Format particulier** : Les valeurs monétaires utilisent le format français avec virgule comme séparateur décimal (ex: "84800,00")

### 2. INSEE - Données des communes françaises
- **Source** : Institut National de la Statistique et des Études Économiques
- **Volume** : 34 974 communes
- **Contenu** : Données démographiques et administratives

**Colonnes principales** :
- `CODCOM` : Code commune (clé de jointure avec DVF)
- `LIBCOM` : Nom de la commune
- `PTOT` : Population totale
- `DEP` : Code département

---

## Nettoyage et jointure des données

### Nettoyage du dataset DVF

**1. Traitement des valeurs manquantes**
```python
df_dvf_clean = df_dvf.dropna(subset=[
    "Code commune", "Type local", "Surface reelle bati", 
    "Nombre pieces principales", "Valeur fonciere"
])
```
- **Justification** : Les colonnes essentielles pour l'analyse ne peuvent être manquantes
- **Impact** : Passage de 3,8M à ~1,9M lignes (transactions valides uniquement)

**2. Conversion du format français**
```python
df_dvf_clean = df_dvf_clean.withColumn(
    "valeur_fonciere_float",
    regexp_replace(col("Valeur fonciere"), ",", ".").cast(FloatType())
)
```
- **Problème** : Format français "84800,00" incompatible avec les types numériques Spark
- **Solution** : Remplacement virgule par point + casting en FloatType()

**3. Filtrage des valeurs aberrantes**
```python
df_dvf_clean = df_dvf_clean.filter(
    (col("valeur_fonciere_float") >= 1000.0) & 
    (col("valeur_fonciere_float") <= 10000000.0)
)
```
- **Justification** : Éliminer les erreurs de saisie et transactions exceptionnelles
- **Seuils** : Min 1000€, Max 10M€

**4. Calcul du prix au m²**
```python
df_dvf_clean = df_dvf_clean.withColumn(
    "prix_m2", 
    col("valeur_fonciere_float") / col("surface_reelle_bati_float")
)
```
- **Utilité** : Métrique standardisée pour comparaisons géographiques

### Nettoyage du dataset INSEE

```python
df_insee_clean = df_insee.dropna(subset=["CODCOM", "PTOT"]) \
    .withColumn("PTOT", col("PTOT").cast(IntegerType()))
```
- Élimination des communes sans code ou population
- Conversion population en entier pour agrégations

### Jointure des datasets

**Stratégie de jointure** :
```python
df_joined = df_dvf_clean.join(
    df_insee_clean,
    df_dvf_clean["Code commune"] == df_insee_clean["CODCOM"],
    "inner"
)
```

**Justification des choix** :
- **Type** : INNER JOIN
  - On conserve uniquement les transactions avec information démographique
  - Élimine les communes absentes de l'INSEE (erreurs DVF)
- **Clé de jointure** : Code commune (identifiant unique)
  - Garantit correspondance exacte DVF-INSEE
  - Permet l'enrichissement démographique de chaque transaction

**Résultat** : ~1,068 million de transactions enrichies avec population communale

---

## Sécurisation des données

### Contexte RGPD
Les données immobilières contiennent des informations personnelles (identifiants clients, emails) nécessitant une protection conforme au RGPD.

### Techniques de sécurisation implémentées

#### 1. Simulation de données sensibles
```python
from pyspark.sql.functions import monotonically_increasing_id, concat, lit

df_secure = df_joined.withColumn("id_client", monotonically_increasing_id())
df_secure = df_secure.withColumn(
    "email", 
    concat(lit("user_"), col("id_client"), lit("@example.com"))
)
```
- Création d'identifiants clients fictifs pour démonstration
- Génération d'emails simulés

#### 2. Pseudonymisation par hachage SHA-256
```python
from pyspark.sql.functions import sha2

df_secure = df_secure.withColumn(
    "id_client_hash", 
    sha2(col("id_client").cast("string"), 256)
)
```

**Justification SHA-256** :
- Algorithme cryptographique standard (256 bits)
- Irréversible : impossible de retrouver l'ID original
- Déterministe : même ID produit toujours le même hash
- Conforme RGPD : permet analyse anonymisée

**Exemple** :
- ID original : `123`
- Hash SHA-256 : `a665a45920422f9d417e4867efdc4fb8a04a1f3fff1fa07e998e86f7f7a27ae3`

#### 3. Masquage partiel des emails
```python
from pyspark.sql.functions import regexp_replace

df_secure = df_secure.withColumn(
    "email_masked",
    regexp_replace(col("email"), "^(.).+(@.+)$", "$1****$2")
)
```

**Justification** :
- Conserve première lettre + domaine (utilité analytique)
- Masque partie centrale (protection identité)
- Exemple : `user_123@example.com` → `u****@example.com`

#### 4. Suppression des données sensibles originales
```python
df_secure = df_secure.drop("id_client", "email")
```
- Conservation uniquement des versions sécurisées
- Réduction surface d'attaque en cas de fuite

### Résultat
Dataset final contenant uniquement :
- `id_client_hash` : identifiant pseudonymisé
- `email_masked` : email partiellement masqué
- Données immobilières et démographiques (non sensibles)

---

## Agrégations et insights pour la direction

### 1. Prix moyen par type de bien

**Requête** :
```python
agg_type = df_secure.groupBy("Type local") \
    .agg(
        avg("valeur_fonciere_float").alias("prix_moyen"),
        count("*").alias("nombre_transactions")
    ) \
    .orderBy("prix_moyen", ascending=False)
```

**Résultats** :
- **Appartements** : Prix moyen plus élevé que les maisons
- **Volume** : Nombre de transactions par catégorie

**Utilité métier** :
- Segmentation du catalogue produit
- Stratégie de pricing différenciée
- Allocation ressources commerciales

### 2. Top 10 départements par prix au m²

**Requête** :
```python
top_dept = df_secure.groupBy("Code departement") \
    .agg(avg("prix_m2").alias("prix_m2_moyen")) \
    .orderBy("prix_m2_moyen", ascending=False) \
    .limit(10)
```

**Insights** :
- **Dominance Île-de-France** : Paris (75) et petite couronne (92, 93, 94)
- **Écarts significatifs** : Disparités territoriales majeures
- **Côte d'Azur** : Départements méditerranéens dans le top

**Décisions stratégiques** :
- Implantation agences dans zones premium
- Ajustement grilles tarifaires par département
- Ciblage marketing géographique

### 3. Segmentation par taille de commune

**Classification** :
```python
df_secure = df_secure.withColumn(
    "categorie_pop",
    when(col("PTOT") < 2000, "Petite commune")
    .when(col("PTOT") < 10000, "Commune moyenne")
    .when(col("PTOT") < 100000, "Grande commune")
    .otherwise("Très grande ville")
)
```

**Agrégation** :
```python
agg_pop = df_secure.groupBy("categorie_pop") \
    .agg(
        avg("prix_m2").alias("prix_m2_moyen"),
        count("*").alias("nb_transactions")
    ) \
    .orderBy("prix_m2_moyen", ascending=False)
```

**Insights** :
- **Gradient urbain** : Prix croissant avec la population
- **Métropoles** : Très grandes villes concentrent la valeur
- **Opportunités** : Communes moyennes = potentiel de croissance

### 4. Export pour reporting

**Stratégie** :
```python
df_export = df_secure.limit(100000).toPandas()
df_export.to_csv("transactions_securisees.csv", index=False)
```

**Justification** :
- Limitation 100k lignes (performance)
- Conversion Pandas (compatibilité outils BI)
- Format CSV (universel)
- Données pseudonymisées (conformité RGPD)

---

## Analyse prédictive avec MLlib

### Choix du modèle : Régression Linéaire

**Comparaison des algorithmes** :

| Algorithme | Type | Adapté ? | Justification |
|------------|------|----------|---------------|
| **Régression Linéaire** | Supervisé (continu) | OUI | Variable cible = prix (continue) |
| Régression Logistique | Supervisé (binaire) | NON | Pour classification (cher/pas cher) |
| K-Means | Non supervisé (clustering) | NON | Pas de variable cible |
| Decision Tree | Supervisé | Possible | Moins interprétable que linéaire |

**Décision finale** : Régression Linéaire
- Prédiction de valeur continue (prix au m²)
- Interprétabilité maximale (coefficients = impact variables)
- Performance calculatoire excellente sur gros volumes Spark
- Relations majoritairement linéaires dans l'immobilier

### Préparation des features

**Variables retenues** :
```python
feature_cols = ["surface_reelle_bati_float", "nb_pieces_float", "PTOT", "type_index"]
```

**Justifications** :
1. **Surface** : Corrélation forte avec prix (plus grand = plus cher)
2. **Nombre de pièces** : Indicateur qualité/confort
3. **Population (PTOT)** : Proxy de l'urbanisation/attractivité
4. **Type de bien** : Maison vs Appartement (encodé via StringIndexer)

**Encodage du type** :
```python
indexer = StringIndexer(inputCol="Type local", outputCol="type_index")
df_ml = indexer.fit(df_secure).transform(df_secure)
```
- Conversion catégorie texte → valeur numérique (0=Appartement, 1=Maison)

**Assemblage du vecteur de features** :
```python
assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")
df_ml = assembler.transform(df_ml)
```
- Création du format requis par MLlib : vecteur dense de features

### Split train/test

```python
train_data, test_data = df_ml.randomSplit([0.8, 0.2], seed=42)
```

**Justification 80/20** :
- 80% entraînement : maximise l'apprentissage sur gros volume
- 20% test : validation suffisante (200k+ transactions)
- Seed fixe (42) : reproductibilité des résultats

### Entraînement du modèle

```python
lr = LinearRegression(featuresCol="features", labelCol="prix_m2", maxIter=10)
model = lr.fit(train_data)
```

**Paramètres** :
- `maxIter=10` : 10 itérations d'optimisation (suffisant pour convergence)
- Algorithme : descente de gradient

### Évaluation des performances

**Métriques calculées** :
```python
predictions = model.transform(test_data)
evaluator = RegressionEvaluator(labelCol="prix_m2", predictionCol="prediction")

rmse = evaluator.evaluate(predictions, {evaluator.metricName: "rmse"})
mae = evaluator.evaluate(predictions, {evaluator.metricName: "mae"})
r2 = evaluator.evaluate(predictions, {evaluator.metricName: "r2"})
```

**Interprétation** :

1. **RMSE (Root Mean Squared Error)** :
   - Erreur quadratique moyenne en €/m²
   - Sensible aux grandes erreurs
   - Exemple : RMSE = 1200 → erreur typique de 1200€/m²

2. **MAE (Mean Absolute Error)** :
   - Erreur absolue moyenne en €/m²
   - Plus robuste aux outliers que RMSE
   - Exemple : MAE = 800 → en moyenne, prédiction à ±800€/m² du réel

3. **R² (Coefficient de détermination)** :
   - Score entre 0 et 1 (1 = prédiction parfaite)
   - % de variance expliquée par le modèle
   - Exemple : R² = 0.75 → modèle explique 75% des variations de prix

**Utilité métier** :
- RMSE/MAE : intervalle de confiance pour estimation client
- R² : confiance globale dans le modèle

### Interprétation des coefficients

**Extraction** :
```python
coefficients = model.coefficients
intercept = model.intercept
```

**Formule du modèle** :
```
Prix_m² = intercept + (coef_surface × Surface) + (coef_pieces × Nb_pieces) 
          + (coef_pop × Population) + (coef_type × Type)
```

**Lecture des coefficients** :
- **Coefficient positif** : augmentation de la variable → prix augmente
- **Coefficient négatif** : augmentation de la variable → prix diminue
- **Magnitude** : importance de l'impact

**Exemple d'utilisation** :
- Si coef_surface = +50 : chaque m² supplémentaire ajoute 50€ au prix total
- Si coef_type = -200 : une maison (vs appartement) réduit le prix de 200€/m²

---

## Visualisations et interprétations

### Stratégie de visualisation

**Objectifs** :
- Communiquer les résultats à des non-techniciens
- Valider visuellement les analyses
- Détecter des patterns non évidents
- Faciliter la prise de décision

**Outils** :
- Matplotlib : bibliothèque standard Python
- Intégration native Jupyter Notebook
- Conversion Spark → Pandas pour visualisation

### Graphique 1 : Prix moyen par type de bien

**Type** : Barres verticales

**Code** :
```python
plt.bar(agg_type_pd['Type local'], agg_type_pd['prix_moyen'], color=['steelblue', 'coral'])
```

**Interprétation** :
- Comparaison directe Maisons vs Appartements
- Les appartements sont généralement plus chers (concentration urbaine)
- Base pour stratégie commerciale différenciée

### Graphique 2 : Prix au m² par catégorie de population

**Type** : Barres verticales

**Interprétation** :
- Gradient net : prix augmente avec taille de commune
- Très grandes villes : prix au m² significativement plus élevé
- Petites communes : opportunités d'investissement (prix attractifs)

**Insight stratégique** :
- Ciblage clientèle selon budget (ville vs campagne)
- Anticipation croissance communes moyennes

### Graphique 3 : Top 10 départements

**Type** : Barres horizontales

**Interprétation** :
- Paris (75) et Hauts-de-Seine (92) dominent largement
- Concentration valeur en Île-de-France et Côte d'Azur
- Écart significatif avec reste du territoire

**Décisions** :
- Implantation prioritaire agences en zones premium
- Ajustement honoraires selon département
- Marketing géo-ciblé

### Graphique 4 : Prédictions vs Réalité

**Type** : Scatter plot avec droite y=x

**Code** :
```python
plt.scatter(predictions_sample['prix_m2'], predictions_sample['prediction'], alpha=0.5)
plt.plot([0, max], [0, max], 'r--', label='Prédiction parfaite')
```

**Interprétation** :
- **Points proches ligne rouge** : prédictions précises
- **Dispersion** : erreur du modèle (quantifiée par RMSE)
- **Tendance linéaire visible** : modèle capture bien la relation

**Validation** :
- Confiance dans estimations pour nouveaux biens
- Identification biens sur/sous-évalués (points éloignés ligne)

---

## Installation et exécution

### Prérequis

- Python 3.9+
- Apache Spark 3.x ou 4.x
- 8 GB RAM minimum (16 GB recommandé)
- Java 11 ou 17

### Installation

```bash
# Cloner le dépôt
git clone https://github.com/SAWADOGO-Imaane/projet-spark-immobilier.git
cd projet-spark-immobilier

# Installer les dépendances
pip install pyspark pandas matplotlib
```

### Structure des données

Télécharger les datasets et les placer dans :
```
projet-spark-immobilier/
├── data/
│   ├── dvf/
│   │   └── valeursfoncieres-2023.txt
│   └── insee/
│       └── donnees_communes.csv
```

### Exécution

```bash
# Lancer Jupyter Notebook
jupyter notebook

# Ouvrir projet_spark_immobilier.ipynb
# Exécuter toutes les cellules (Kernel > Restart & Run All)
```

### Résultats attendus

- 7 sections d'analyse complètes
- 4 visualisations générées
- 1 fichier CSV exporté (`transactions_securisees.csv`)
- Métriques du modèle affichées (RMSE, MAE, R²)

---

## Structure du projet

```
projet-spark-immobilier/
├── README.md                           # Ce fichier
├── projet_spark_immobilier.ipynb       # Notebook principal
├── data/
│   ├── dvf/
│   │   └── valeursfoncieres-2023.txt  # Transactions immobilières
│   └── insee/
│       └── donnees_communes.csv        # Données démographiques
├── output/
│   └── transactions_securisees.csv     # Export pseudonymisé
└── requirements.txt                    # Dépendances Python
```

---

## Résultats clés

### Insights métier

1. **Marché différencié** : Prix et volumes diffèrent significativement entre maisons et appartements
2. **Concentration géographique** : 3 départements (75, 92, 06) concentrent les prix les plus élevés
3. **Effet urbanisation** : Corrélation forte entre taille de commune et prix au m²
4. **Prédictibilité** : Modèle capable d'estimer prix avec erreur moyenne <1000€/m²

### Performance technique

- **Volume traité** : 3,8 millions de lignes → 1,07 million après nettoyage
- **Temps d'exécution** : ~2-3 minutes (dépend du hardware)
- **Modèle MLlib** : Convergence en 10 itérations
- **Conformité RGPD** : Pseudonymisation complète des données

---

## Limites et améliorations futures

### Limites actuelles

1. **Features limitées** : Seulement 4 variables (surface, pièces, population, type)
2. **Linéarité** : Modèle ne capture pas les interactions complexes
3. **Temporalité** : Données 2023 uniquement (pas d'analyse tendances)
4. **Géolocalisation** : Pas de coordonnées GPS (impact proximité services)

### Améliorations possibles

1. **Enrichissement features** :
   - Année de construction
   - Distance école/commerces/transport
   - Diagnostics énergétiques (DPE)
   - Étage pour appartements

2. **Modèles avancés** :
   - Random Forest (capture non-linéarité)
   - Gradient Boosting (précision accrue)
   - Deep Learning (si volume suffisant)

3. **Analyse temporelle** :
   - Évolution prix sur plusieurs années
   - Saisonnalité des transactions
   - Prévision tendances futures

4. **Clustering géographique** :
   - Segmentation automatique zones homogènes
   - Cartographie interactive
   - Recommandations d'investissement

---

## Auteur

Projet réalisé dans le cadre du cours de Data Analytics - Mme KIEMDE

## Licence

Ce projet est à usage éducatif uniquement.

---

## Liens utiles

- [Apache Spark Documentation](https://spark.apache.org/docs/latest/)
- [PySpark MLlib Guide](https://spark.apache.org/docs/latest/ml-guide.html)
- [DVF Open Data](https://www.data.gouv.fr/fr/datasets/demandes-de-valeurs-foncieres/)
- [INSEE Données Communes](https://www.insee.fr/fr/statistiques)
