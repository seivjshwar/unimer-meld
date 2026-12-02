# Protocole expérimental : équilibre des classes et données jouées

Ce document décrit la deuxième phase du projet. La première phase (README) reproduit UniMER en texte seul sur MELD, avec une seule graine et une agrégation par moyenne.

## 1. Questions de recherche

**Q1. L'équilibrage aide-t-il, et de façon comparable d'un jeu de données à l'autre ?**
On compare des variantes de plus en plus équilibrées (perte, puis architecture) sur plusieurs jeux de données au déséquilibre différent. L'article UniMER affirme que le gain des prototypes augmente avec le déséquilibre : on le vérifie.

**Q2. Est-il pertinent d'analyser le sentiment et les émotions sur des acteurs ?**
MELD (*Friends*), M3ED (séries chinoises) et CH-SIMS (films et séries) sont joués : les émotions sont écrites dans un script et interprétées par des acteurs dont les personnages ont des profils marqués. On compare avec CMU-MOSI, où de vraies personnes donnent leur avis sur YouTube, sans jouer.

## 2. Jeux de données et tâches

| Jeu | Langue | Nature | Tâche utilisée | Classes |
|---|---|---|---|---|
| MELD | anglais | joué (sitcom) | émotion | 7 (Ekman) |
| MELD | anglais | joué (sitcom) | sentiment (colonne `Sentiment`) | 3 |
| CMU-MOSI | anglais | spontané (monologues YouTube) | sentiment | 3 |
| CH-SIMS | chinois | joué (films, séries) | sentiment | 3 |
| M3ED (optionnel) | chinois | joué (séries) | émotion | 7 |

**Sentiment en 3 classes.** CH-SIMS (score de −1 à 1) et MOSI (score de −3 à 3) sont ramenés sur [−1, 1], puis découpés en négatif (< −0,1), neutre ([−0,1 ; 0,1]) et positif (> 0,1). Ce sont les seuils de l'Acc-3 de MMSA pour CH-SIMS. Pour MOSI, ce seuil correspond à ±0,3 sur l'échelle d'origine ; ce choix est documenté et la répartition obtenue est vérifiée. Conséquence : la comparaison avec DEVA porte sur l'Acc-3, l'Acc-2 et le F1, pas sur la MAE ni la corrélation.

**Découpages.** Découpages officiels pour MELD, MOSI et CH-SIMS. Pour M3ED, découpage chronologique 70/15/15 par dialogue, comme l'article.

**Contexte.** Les k énoncés précédents du même dialogue (MELD, M3ED) ou les extraits précédents de la même vidéo (MOSI, CH-SIMS). k = 8.

## 3. Modèle commun

Gemma-3-4B-it gelé, LoRA r = 64, α = 128 sur l'attention et les couches denses, quantifié en 4 bits sur GPU (Colab). Entrée : `[CTX] contexte [UTT] énoncé [MMS] descriptions [SEP]` (le bloc `[MMS]` n'apparaît que si des descriptions sont utilisées).

Correction par rapport à la phase 1 : la tête de classification et le pooling ont leur propre taux d'apprentissage (1e-3), car à 5e-5 la tête restait sous-entraînée.

## 4. Variantes (Q1)

| Code | Pondération des classes | Régularisation KL (λ = 0,02) | Agrégation des tokens |
|---|---|---|---|
| `frozen_lr` | aucune | non | moyenne, modèle gelé + régression logistique (étape 3 de l'énoncé) |
| `S0` | aucune | non | moyenne |
| `S1` | nombre effectif, β = 0,9999 | oui | moyenne |
| `S1h` | nombre effectif | oui | une tête d'attention (référence de l'énoncé) |
| `S2` | nombre effectif | oui | prototypes de classe (équations 3 à 6 de l'article) |

Toutes les variantes LoRA gardent le lissage des étiquettes (0,15). Hyperparamètres identiques : lr LoRA 5e-5, cosinus avec 10 % de warmup, lot effectif 48. Nombre d'époques fixé à l'avance, comme l'article : 1 pour MELD, 3 pour MOSI et CH-SIMS (pas d'arrêt précoce, pour limiter le coût).

## 5. Expériences (Q2)

1. **Transfert joué → spontané.** Entraîner sur MELD-sentiment, tester sur MOSI ; entraîner sur MOSI, tester sur MELD-sentiment. Comparer à l'évaluation dans le même jeu.
2. **Dépendance au personnage (MELD).** (a) Nom du locuteur dans l'entrée ou non. (b) Entraîner sans un personnage principal, tester sur ce personnage, et comparer au modèle entraîné avec lui. (c) Performance par personnage.
3. **Apport des descriptions DEVA.** Sur CH-SIMS (joué) et MOSI (spontané) : texte seul, + audio (AED), + visage (VED), + les deux.
   - AED : openSMILE (eGeMAPS), hauteur, intensité, jitter, shimmer, chacun en low / normal / high selon les tertiles **du jeu d'entraînement** (DEVA les calcule sur tout le jeu, ce qui fait fuiter le test).
   - VED : OpenFace, 16 unités d'action ; une unité est retenue si elle est présente au moins 3 images de suite ; on garde les k = 4 plus longues.
4. **Accord entre modalités (sans entraînement).** CH-SIMS fournit un sentiment annoté séparément pour le texte, l'audio et la vidéo : on mesure leur accord.

**Limite à garder en tête.** Joué et spontané diffèrent aussi par le domaine (dialogues de sitcom contre monologues d'avis). Un écart de transfert ne vient donc pas uniquement du jeu d'acteur : les expériences 2 et 4, internes à un jeu de données, servent à isoler cet effet.

## 6. Évaluation

- Émotion : accuracy, F1 pondéré, F1 macro, F1 par classe, matrice de confusion, part des erreurs absorbées par la classe majoritaire.
- Sentiment : Acc-3, F1 macro, F1 pondéré, Acc-2 (négatif / non négatif).
- 3 graines (42, 123, 456), moyenne ± écart-type. Le test n'est évalué qu'une fois par run ; le choix de la variante retenue pour Q2 se fait sur les résultats de validation de MELD.

## 7. Priorités

1. MELD émotion : `frozen_lr`, `S0`, `S1`, `S1h`, `S2`, 3 graines (exigences de l'énoncé).
2. Q2 : MELD-sentiment, MOSI, transfert, analyse par personnage, CH-SIMS avec descriptions DEVA.
3. M3ED, si les unités Colab le permettent.

Avant tout lancement complet : un run court (`QUICK`) sur Colab pour mesurer la vitesse et la consommation d'unités.
