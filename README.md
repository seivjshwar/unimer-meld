# Reconnaissance des émotions dans les dialogues : reproduction d'UniMER sur MELD

Reproduction, en texte seul et sur un Mac, de la méthode **UniMER** (EMNLP 2026) pour reconnaître l'émotion de chaque réplique d'une conversation. Le modèle de langue **Gemma-3-4B** est adapté avec **LoRA** et une perte pondérée contre le déséquilibre des classes.

**Résultat sur le jeu de test MELD (2 610 répliques) : 64,7 % d'accuracy, 64,6 % de F1 pondéré, 46,3 % de F1 macro**, contre 9,3 % de F1 macro pour un modèle qui répond toujours « neutre ».

Projet réalisé dans le cadre du cours de Deep Learning (ING5, semestre 9), par Saifeddine SAYAH, Éloïse HENRY, Valentine BOURY et Ragulan URUTHIRAKUMARAN.

> **Rapport complet des phases 1 et 2 : [RAPPORT.md](RAPPORT.md) (version PDF : [RAPPORT.pdf](RAPPORT.pdf)).**


---

## Sommaire

1. [Le problème](#le-problème)
2. [L'article reproduit](#larticle-reproduit)
3. [Résultats](#résultats)
4. [Démarche : comment on en est arrivé là](#démarche--comment-on-en-est-arrivé-là)
5. [Méthode](#méthode)
6. [Analyse exploratoire des données](#analyse-exploratoire-des-données)
7. [Analyse des erreurs](#analyse-des-erreurs)
8. [Limites et pistes d'amélioration](#limites-et-pistes-damélioration)
9. [Phase 2 : équilibre des classes et émotions jouées](#phase-2--équilibre-des-classes-et-émotions-jouées)
10. [Reproduire les résultats](#reproduire-les-résultats)
11. [Structure du dépôt](#structure-du-dépôt)
12. [Données, licences et références](#données-licences-et-références)

---

## Le problème

La **reconnaissance des émotions dans les conversations** (ERC) consiste à attribuer une émotion à chaque réplique d'un dialogue : neutre, joie, surprise, colère, tristesse, dégoût ou peur.

Le jeu de données **MELD** réunit 13 708 répliques de la série *Friends*. Il est très déséquilibré : 47 % des répliques sont neutres, alors que la peur et le dégoût en représentent chacun 2,7 %, soit un rapport de 18 pour 1. Un modèle qui prédit toujours « neutre » obtient déjà 48 % d'accuracy. C'est pourquoi on mesure aussi le **F1 macro**, qui donne le même poids à chaque émotion et révèle l'échec sur les émotions rares.

Les émotions rares sont pourtant les plus utiles en pratique, par exemple pour détecter une détresse.

## L'article reproduit

> Qin & Anastasiu, *UniMER: Multilingual Multimodal Emotion Recognition with Prototype-Guided Attention Pooling*, EMNLP 2026.

UniMER repose sur trois idées :

1. **Le texte comme interface universelle** : la vidéo, l'audio et les expressions du visage sont décrits en texte par un modèle multimodal. Un seul modèle de langue traite ensuite tout.
2. **Un grand modèle gelé, adapté par LoRA** : Gemma-3-12B, dont seuls 2,4 % des paramètres sont entraînés.
3. **Un traitement du déséquilibre** dans l'architecture (une tête d'attention par émotion, guidée par un « prototype » appris) et dans la perte (poids par classe selon le nombre effectif d'exemples, lissage des étiquettes).

Sur MELD, l'article obtient 71,1 % d'accuracy et 58,7 % de F1 macro avec la vidéo, et 69,9 % et 54,6 % en texte seul.

**But du TP** : reproduire cette approche en texte seul, avec les moyens d'un étudiant, puis comparer honnêtement les résultats à ceux de l'article et expliquer les écarts.

---

## Résultats

### Scores globaux (jeu de test, 2 610 répliques)

| Modèle | Accuracy | F1 pondéré | F1 macro |
|---|---:|---:|---:|
| Toujours « neutre » (référence) | 48,1 | 31,3 | 9,3 |
| **Ce projet : Gemma-3-4B + LoRA, texte seul** | **64,7** | **64,6** | **46,3** |
| Ce projet, sur le jeu de validation (1 109 répliques) | 63,7 | 62,8 | 48,5 |
| Article : sans LoRA (tableau 7) | 66,7 | 65,6 | 49,7 |
| Article : texte seul, Gemma-3-12B (tableau 7) | 69,9 | 69,3 | 54,6 |
| Article : complet avec vidéo, meilleure graine (tableau 3) | 71,1 | 70,7 | 58,7 |

- Par rapport à la référence, le F1 macro est **multiplié par 5** : le modèle reconnaît réellement les sept émotions.
- Par rapport à l'article en texte seul, l'écart est de **5 points d'accuracy et 8 points de F1 macro**, avec un modèle 3 fois plus petit et une seule graine.
- Les scores sur la validation et le test sont proches : pas de sur-apprentissage visible.
- À titre indicatif, ce F1 macro (46,3) dépasse celui de toutes les méthodes antérieures listées dans le tableau 3 de l'article (la meilleure, LR-GCN, atteint 43,3). Ces méthodes utilisent cependant d'autres architectures et parfois d'autres modalités.

### Scores par émotion

| Émotion | Précision | Rappel | F1 | F1 de l'article | Écart | Répliques |
|---|---:|---:|---:|---:|---:|---:|
| neutre | 78,2 | 80,5 | 79,3 | 81,8 | −2,5 | 1 256 |
| joie | 62,6 | 62,9 | 62,8 | 67,8 | −5,0 | 402 |
| surprise | 54,7 | 60,1 | 57,3 | 62,0 | −4,7 | 281 |
| colère | 55,6 | 46,1 | 50,4 | 63,8 | −13,4 | 345 |
| tristesse | 45,7 | 33,2 | 38,4 | 47,7 | −9,3 | 208 |
| dégoût | 17,2 | 29,4 | 21,7 | 48,1 | −26,4 | 68 |
| peur | 13,7 | 14,0 | 13,9 | 39,6 | −25,7 | 50 |

L'écart avec l'article est faible sur les émotions fréquentes (2 à 5 points) et très fort sur les émotions rares (environ 26 points pour la peur et le dégoût). C'est cohérent avec l'article : la vidéo aide surtout là où le texte est ambigu.

<p align="center"><img src="figures/matrice_confusion.png" width="520" alt="Matrice de confusion sur le jeu de test"></p>

La matrice de confusion montre deux phénomènes :

- **L'absorption par « neutre »** : 30 % des cas de peur et 28 % des cas de dégoût sont prédits neutres. L'article observe la même tendance (32 % et 22 %).
- **Les confusions entre émotions négatives** : le dégoût est souvent pris pour de la colère (25 %), la peur pour de la tristesse (20 %) ou de la colère (18 %).

---

## Démarche : comment on en est arrivé là

```mermaid
flowchart LR
    A[Énoncé, article<br>et 2 notebooks fournis] --> B[Analyse critique<br>des notebooks]
    B --> C[Correction du TP<br>Colab GPU]
    C --> D[Version locale<br>détection du matériel]
    D --> E[Analyse exploratoire<br>de MELD]
    E --> F[Entraînement complet<br>6 h 28 sur Mac]
    F --> G[Évaluation et<br>analyse des erreurs]
```

### 1. Point de départ

Le TP fournissait l'article, un énoncé et deux notebooks : un notebook pour Google Colab (Gemma-3-12B compressé en 4 bits sur GPU) et une démonstration sur CPU (Gemma-3-270M sur 800 répliques).

### 2. Analyse critique des notebooks fournis

Avant de lancer quoi que ce soit, j'ai relu le code et vérifié les données. Plusieurs problèmes empêchaient le notebook GPU de fonctionner ou faussaient les conclusions :

| Problème | Conséquence | Correction |
|---|---|---|
| `transformers==4.51.3` imposé | Le modèle multimodal Gemma-3-12B ne se charge pas avec `AutoModel` dans cette version | Version 4.53 ou plus récente |
| Calcul en `float16` sur GPU T4 | Gemma 3 produit des valeurs infinies, donc une perte `nan` | `bfloat16` si le GPU le permet, sinon `float32` |
| Pas de *gradient checkpointing* | L'entraînement ne tient pas en mémoire | Activé, avec la configuration LoRA adaptée |
| Troncature à droite | Si le texte est trop long, c'est la réplique à classer, en fin de chaîne, qui est coupée | Troncature à gauche : on coupe le début du contexte |
| Format d'entrée différent de l'article | Comparaison moins fidèle | Format `[CTX] contexte [UTT] réplique [SEP]` de l'article |
| Comparaison au score avec vidéo | Écart surestimé | Comparaison à la ligne « texte seul » de l'article |
| Démo CPU : test de 200 répliques avec 2 cas de peur et 2 de dégoût | F1 de ces classes quasi aléatoire | Évaluation sur le test complet |

### 3. Passage en local

Le projet a ensuite été adapté pour tourner sur une machine personnelle. Le notebook détecte le matériel et choisit le plus gros modèle qui tient en mémoire :

- **GPU NVIDIA** : compression 4 bits (QLoRA), répartition possible sur plusieurs cartes ;
- **Mac Apple Silicon** : `bfloat16` sur la puce (la compression 4 bits n'existe pas sur Mac) ;
- **CPU** : mode de test rapide uniquement.

Sur le Mac utilisé (32 Go de mémoire unifiée), le notebook a retenu **Gemma-3-4B**.

### 4. Analyse exploratoire

Avant l'entraînement, j'ai étudié les données d'entraînement (voir [plus bas](#analyse-exploratoire-des-données)). Je voulais aussi croiser l'âge des locuteurs avec l'émotion, mais cette information n'existe pas dans MELD. Je l'ai donc reconstruite pour les six personnages principaux à partir de sources extérieures, en documentant ses limites.

### 5. Entraînement

Une époque sur les 9 989 répliques d'entraînement : **6 h 28 sur Mac**, sans aucun pas instable (`nan`), avec une sauvegarde toutes les 50 mises à jour.

### 6. Difficultés rencontrées

- **Accès au modèle** : Gemma est un modèle protégé. Il a fallu accepter sa licence sur Hugging Face (erreur 403 sinon).
- **Téléchargement** : 8,6 Go de poids, 16 minutes au premier lancement.
- **Durée** : environ 3,2 secondes par lot de 2 répliques. Une barre de progression a été ajoutée pour estimer le temps restant.
- **Vitesse irrégulière** : environ 3 s par lot en début et en fin d'entraînement, mais un net ralentissement au milieu, probablement dû à une mise en veille partielle ou à d'autres applications ouvertes. Pour un prochain entraînement long, `caffeinate -i` empêche la mise en veille du Mac.

---

## Méthode

```mermaid
flowchart LR
    A["Réplique + 8 répliques précédentes<br>[CTX] … [UTT] … [SEP]"] --> B["Gemma-3-4B gelé<br>+ adaptateurs LoRA"]
    B --> C["Moyenne des états cachés<br>(sans le remplissage)"]
    C --> D["Couche linéaire<br>2 560 → 7"]
    D --> E["Émotion prédite"]
```

| Paramètre | Article | Ce projet |
|---|---|---|
| Modèle de base | Gemma-3-12B | Gemma-3-4B (choisi selon la mémoire) |
| Précision | bfloat16 | bfloat16 (Mac, pas de compression 4 bits) |
| LoRA | r = 64, α = 128, attention et couches denses | identique |
| Paramètres entraînés | 292 M (2,4 %) | 119 M (2,7 %) |
| Contexte | 40 répliques | 8 répliques |
| Agrégation des tokens | une tête d'attention par émotion (prototypes) | moyenne simple |
| Poids des classes | nombre effectif d'exemples, β = 0,9999 | identique |
| Lissage des étiquettes | 0,15 | identique |
| Lot effectif | 48 (2 × 24) | identique |
| Taux d'apprentissage | 5e-5, cosinus, 10 % de montée progressive | identique |
| Époques | 1 | 1 |
| Graines | 5 | 1 |
| Modalités | texte + descriptions vidéo | texte seul |

**Poids des classes.** Chaque erreur est pondérée selon la rareté de l'émotion :

$$w_k = \frac{1-\beta}{1-\beta^{n_k}}, \quad \beta = 0{,}9999$$

Une erreur sur la peur (poids 2,25) coûte environ 14 fois plus qu'une erreur sur « neutre » (poids 0,16).

---

## Analyse exploratoire des données

Toutes les analyses portent sur le jeu d'entraînement, pour ne pas regarder le test avant l'évaluation.

### Émotions et sentiment

<p align="center"><img src="figures/emotions_et_sentiment.png" width="900" alt="Répartition des émotions et lien avec le sentiment"></p>

Les trois découpages (entraînement, validation, test) ont la même répartition. Le sentiment annoté découle presque entièrement de l'émotion, sauf pour la **surprise**, partagée entre positive (49 %) et négative (51 %) : c'est une émotion ambiguë.

### Locuteur et saison

<p align="center">
<img src="figures/emotion_par_locuteur.png" width="440" alt="Émotions selon le locuteur">
<img src="figures/residus_locuteur_emotion.png" width="440" alt="Écarts à l'indépendance locuteur × émotion">
</p>

Les six personnages principaux prononcent 83 % des répliques. Le lien entre locuteur et émotion est significatif mais très faible (V de Cramér ≈ 0,05). Rachel exprime plus de tristesse, Chandler plus de peur, Monica plus de dégoût.

<p align="center">
<img src="figures/emotion_par_saison.png" width="440" alt="Émotions selon la saison">
<img src="figures/residus_saison_emotion.png" width="440" alt="Écarts à l'indépendance saison × émotion">
</p>

Le lien entre saison et émotion est lui aussi faible (V de Cramér ≈ 0,06). La saison 3 contient plus de tristesse, la saison 5 plus de colère. MELD ne couvre que les saisons 1 à 9, et la saison 2 est très peu représentée (289 répliques).

### Âge des personnages (reconstruit)

MELD ne fournit pas l'âge des locuteurs. Il est reconstruit pour les six personnages principaux (83 % des répliques), de deux façons au choix dans le notebook :

- **âge du personnage** (par défaut) : son âge au premier épisode, plus un an par saison. La série se contredit sur ces âges ; on retient les valeurs les plus citées (Rachel et Monica 24 ans, Joey 25, Ross, Chandler et Phoebe 26) ;
- **âge de l'acteur** au milieu de la saison, à partir de sa date de naissance.

<p align="center">
<img src="figures/emotion_par_tranche_age.png" width="440" alt="Émotions selon la tranche d'âge">
<img src="figures/residus_age_emotion.png" width="440" alt="Écarts à l'indépendance âge × émotion">
</p>

<p align="center"><img src="figures/emotion_selon_age_exact.png" width="700" alt="Part de chaque émotion selon l'âge exact"></p>

Le lien âge × émotion est significatif mais très faible (V de Cramér ≈ 0,05). Les plus jeunes (27 ans ou moins) expriment plus de dégoût et moins de joie et de colère ; les 28-30 ans plus de colère. **Ces écarts ne prouvent pas un effet de l'âge** : avec six personnes, l'âge se confond avec l'identité du personnage, et pour un même personnage il suit exactement la saison. Le lien âge × émotion est d'ailleurs du même ordre que les liens locuteur × émotion et saison × émotion (ci-dessus). Une vraie étude demande un jeu de données avec des âges réels et de nombreux locuteurs.

### Longueur, durée et position

<p align="center"><img src="figures/longueur_duree_position.png" width="900" alt="Longueur, durée et position des répliques selon l'émotion"></p>

**28 % des répliques font trois mots ou moins** (« Oh. », « Yeah! »). Sans la voix ni l'image, leur émotion est souvent indécidable, ce qui justifie l'approche multimodale de l'article. Les émotions rares ne sont pas plus courtes que les autres : médiane de 8 mots, contre 6 pour « neutre ».

### Enchaînement des émotions

<p align="center"><img src="figures/transitions_emotions.png" width="520" alt="Matrice de transition entre émotions"></p>

Une émotion suit beaucoup plus souvent la même émotion que sa fréquence ne le laisserait prévoir : 5,9 fois plus pour le dégoût, 4,3 fois pour la peur, 3,6 fois pour la tristesse. **Le contexte porte donc de l'information**, ce qui justifie de fournir les répliques précédentes au modèle.

<p align="center"><img src="figures/longueur_dialogues.png" width="600" alt="Longueur des dialogues"></p>

Les dialogues comptent 9 répliques en médiane. Avec 8 répliques de contexte, 71 % des répliques voient tout le début de leur dialogue.

---

## Analyse des erreurs

- **La peur est l'émotion la moins bien reconnue** (F1 de 13,9 %, 7 cas détectés sur 50). Elle est confondue avec « neutre » (30 %), la tristesse (20 %) et la colère (18 %).
- **Le dégoût est sur-prédit** : 116 prédictions pour 68 cas réels, d'où un rappel (29 %) supérieur à la précision (17 %). C'est l'effet attendu des poids de classe : se tromper en prédisant « dégoût » coûte moins cher que de manquer un vrai cas.
- **Un exemple parlant** : la réplique *« Look, we have enough, just walk away. »*, annotée « peur », est prédite « colère ». C'est exactement l'exemple que l'article utilise (tableau 1) pour montrer qu'en texte seul cette phrase semble calme. Seuls les indices visuels, comme une forte tension des paupières, révèlent la peur.

---

## Limites et pistes d'amélioration

**Limites**

- **Une seule graine** : l'écart-type de l'article est de 1,3 point de F1 macro. Une partie de l'écart peut venir du hasard.
- **Pas de pooling par prototypes** : cette version utilise une moyenne simple des tokens. L'article mesure un gain de 1,4 point de F1 macro sur MELD avec les prototypes.
- **Tête de classification peu entraînée** : la perte finale (2,2) reste au-dessus du niveau d'un modèle qui répondrait au hasard (ln 7 ≈ 1,95). La tête part de zéro avec le même taux d'apprentissage que LoRA (5e-5), ce qui est probablement trop faible pour elle.
- **Texte seul** : la vidéo apporte 2,7 points de F1 macro dans l'article.

**Pistes, par ordre d'intérêt**

1. Donner à la tête de classification un taux d'apprentissage plus élevé (par exemple 1e-3).
2. Implémenter le pooling par prototypes de l'article et comparer à la moyenne simple.
3. Lancer 3 à 5 graines et rapporter moyenne et écart-type.
4. Utiliser Gemma-3-12B sur un GPU plus grand, et un contexte de 40 répliques.
5. Étudier le lien entre âge et émotion sur un jeu de données qui fournit l'âge réel de nombreux locuteurs.

---

## Phase 2 : équilibre des classes et émotions jouées

> **Rapport complet des phases 1 et 2 : [RAPPORT.md](RAPPORT.md) (version PDF : [RAPPORT.pdf](RAPPORT.pdf)).**


La phase 2 élargit le projet à deux questions, détaillées dans [`docs/PROTOCOLE.md`](docs/PROTOCOLE.md) :

Le projet tourne à deux échelles : celle de l'énoncé (Gemma-3-270M, 800 énoncés d'entraînement, tourne sur un T4) et celle de l'article (Gemma-3-4B, jeux complets, A100 ou L4). Même tâche partout : **7 émotions**, sur MELD (anglais), M3ED (chinois), AkaCE (akan), tous trois joués, et CMU-MOSEI (anglais, spontané).

1. **L'équilibrage aide-t-il, et autant d'un jeu de données à l'autre ?** Perte pondérée, puis pooling par prototypes de classe (S0, S1, S1h, S2), avec 3 graines.
2. **Est-il pertinent de reconnaître les émotions sur des acteurs ?** Transfert entre MELD (joué) et MOSEI (spontané), dépendance au personnage, apport des descriptions de la voix et du visage à la manière de DEVA (Wu et al., AAAI 2025).

| Fichier | Rôle |
|---|---|
| `src/unimer_lib.py` | code commun : données, LoRA, agrégations (moyenne, une tête, prototypes), perte, entraînement avec reprise, métriques |
| `src/mosei_folds.json` | découpage standard de CMU-MOSEI (identifiants de vidéos, SDK CMU) |
| `src/deva_descriptions.py` | descriptions textuelles de la voix (openSMILE) et du visage (OpenFace) |
| `notebooks/UniMER_equilibre_colab.ipynb` | entraînements sur Google Colab (GPU L4), par lots |
| `notebooks/UniMER_kaggle.ipynb` | entraînements sur Kaggle (2 GPU T4, un run par GPU) |
| `scripts/lancer.py` | lance un lot hors notebook (utilisé par le notebook Kaggle) |
| `notebooks/DEVA_descriptions_colab.ipynb` | extraction des descriptions (Colab, CPU) |
| `notebooks/Analyse_resultats.ipynb` | tableaux et figures des deux questions |

Le notebook de la phase 1 (`TP_UniMER_MELD_local.ipynb`) n'est pas modifié : il reste la trace des résultats ci-dessus.

## Reproduire les résultats

**Prérequis** : Python 3.11 ou 3.12, un compte Hugging Face, et la licence Gemma acceptée sur la [page du modèle](https://huggingface.co/google/gemma-3-4b-it).

```bash
git clone https://github.com/seivjshwar/unimer-meld.git
cd unimer-meld
python3.12 -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install -r requirements.txt    # GPU NVIDIA : installer d'abord torch avec CUDA (voir pytorch.org)
hf auth login                      # coller un token Hugging Face de type « Read »
jupyter lab notebooks/TP_UniMER_MELD_local.ipynb
```

- Les données MELD sont téléchargées automatiquement depuis le [dépôt officiel](https://github.com/declare-lab/MELD).
- Mettre `QUICK = True` dans la cellule de configuration pour un test complet en quelques minutes.
- Durées mesurées sur Mac Apple Silicon (32 Go) : téléchargement du modèle 16 min, entraînement 6 h 28, évaluation 33 min.

Pour utiliser le modèle entraîné sans le réentraîner, voir [`model/README.md`](model/README.md).

---

## Structure du dépôt

```
.
├── README.md
├── LICENSE                           # licence MIT
├── requirements.txt
├── docs/
│   └── PROTOCOLE.md                  # plan d'expériences de la phase 2
├── scripts/
│   └── lancer.py                     # lance un lot hors notebook
├── src/
│   ├── unimer_lib.py                 # code commun de la phase 2
│   ├── mosei_folds.json              # découpage standard de CMU-MOSEI
│   └── deva_descriptions.py          # descriptions de la voix et du visage (DEVA)
├── notebooks/
│   ├── TP_UniMER_MELD_local.ipynb   # phase 1 : notebook complet, exécuté, avec ses sorties
│   ├── UniMER_equilibre_colab.ipynb # phase 2 : entraînements sur Colab
│   ├── UniMER_kaggle.ipynb          # phase 2 : entraînements sur Kaggle
│   ├── DEVA_descriptions_colab.ipynb# phase 2 : extraction des descriptions
│   └── Analyse_resultats.ipynb      # phase 2 : analyse
├── results/
│   ├── resultats.csv                 # scores globaux et comparaison à l'article
│   ├── rapport_par_classe.csv        # précision, rappel, F1 par émotion
│   └── predictions_test.csv          # prédiction pour chaque réplique du test
├── figures/                          # graphiques de l'analyse et de l'évaluation
└── model/
    ├── README.md                     # fiche du modèle et code d'utilisation
    └── head.pt                       # tête de classification entraînée (2 560 → 7)
```

Les adaptateurs LoRA (477 Mo) sont publiés sur Hugging Face : [seivd/gemma3-4b-lora-meld](https://huggingface.co/seivd/gemma3-4b-lora-meld).

---

## Données, licences et références

- **MELD** : Poria et al., *MELD: A Multimodal Multi-Party Dataset for Emotion Recognition in Conversations*, ACL 2019. Distribué sous licence GPL-3.0. Les fichiers de données ne sont pas inclus dans ce dépôt : le notebook les télécharge depuis le dépôt officiel.
- **Âges des personnages** : estimations courantes de l'âge des personnages de *Friends* au premier épisode, et dates de naissance publiques des acteurs. Ces valeurs ne font pas partie de MELD.
- **AkaCE** : Sasu et al., *Akan Cinematic Emotions (ACE)*, Findings of ACL 2025. Usage non commercial, redistribution interdite : ce dépôt n'en contient aucune donnée, seulement des scores agrégés.
- **CMU-MOSEI** : Bagher Zadeh et al., ACL 2018. Annotations récupérées depuis un miroir des fichiers du SDK CMU, les liens officiels étant hors service.
- **DEVA** : Wu et al., *Enriching Multimodal Sentiment Analysis through Textual Emotional Descriptions of Visual-Audio Content*, AAAI 2025.
- **Gemma 3** : modèle de Google, utilisé selon les conditions d'utilisation de Gemma.
- **UniMER** : Qin & Anastasiu, *UniMER: Multilingual Multimodal Emotion Recognition with Prototype-Guided Attention Pooling*, EMNLP 2026.
- **Poids par nombre effectif d'exemples** : Cui et al., *Class-Balanced Loss Based on Effective Number of Samples*, CVPR 2019.
- **LoRA** : Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, ICLR 2022.
- **Ce dépôt** : code et analyses sous licence MIT (voir [`LICENSE`](LICENSE)). Le fichier `results/predictions_test.csv` reprend les répliques de MELD, qui restent sous licence GPL-3.0.