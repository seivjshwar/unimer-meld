# Protocole expérimental : équilibre des classes et émotions jouées

Ce document décrit la deuxième phase du projet. La première phase (README) reproduit UniMER en texte seul sur MELD, avec une seule graine et une agrégation par moyenne.

**Tâche unique : reconnaître l'une des 7 émotions** (neutre, colère, dégoût, peur, joie, tristesse, surprise) sur chaque énoncé, pour tous les jeux de données.

## 1. Questions de recherche

**Q1. L'équilibrage aide-t-il, et de façon comparable d'un jeu de données à l'autre ?**
On compare des variantes de plus en plus équilibrées (perte, puis architecture) sur quatre jeux au déséquilibre différent. L'article UniMER affirme que le gain des prototypes augmente avec le déséquilibre : on le vérifie.

**Q2. Est-il pertinent de reconnaître les émotions sur des acteurs ?**
MELD, M3ED et AkaCE sont joués : les émotions sont écrites dans un script et interprétées par des acteurs dont les personnages ont des profils marqués. On compare avec CMU-MOSEI, où de vraies personnes s'expriment face caméra sur YouTube, sans jouer.

## 2. Jeux de données

| Jeu | Langue | Nature | Énoncés | Découpage | Vidéo |
|---|---|---|---|---|---|
| MELD | anglais | joué (*Friends*) | 13 708 | officiel | oui (archive de 10 Go) |
| M3ED | chinois | joué (séries) | 24 449 | chronologique 70/15/15 par dialogue, comme l'article | non distribuée |
| AkaCE | akan | joué (21 films) | 6 162 | colonne `split` du dépôt officiel | oui (Google Drive des auteurs) |
| CMU-MOSEI | anglais | spontané (YouTube) | environ 23 000 | découpage standard du SDK CMU | à vérifier |

**MELD, M3ED, AkaCE** fournissent directement les 7 émotions.

**AkaCE.** Le dépôt propose deux découpages. La colonne `split1` (utilisée par le code des auteurs) coupe 34 dialogues entre entraînement et test : avec du contexte, le test verrait des énoncés présents à l'entraînement. On utilise donc la colonne `split`, qui garde chaque dialogue entier (4 489 / 935 / 728 énoncés après retrait des 2 étiquettes hors des 7 émotions et d'un énoncé sans dialogue). L'article UniMER utilise un autre découpage (3 908 / 821 / 837), non documenté : la comparaison à ses chiffres reste indicative. **Licence** : usage non commercial, et aucune redistribution des données, même transformées. On ne publie donc ni textes ni prédictions d'AkaCE, seulement des scores.

**CMU-MOSEI.** Chaque segment porte une note de 0 à 3 pour six émotions (joie, tristesse, colère, surprise, dégoût, peur), et peut en avoir plusieurs à la fois. Conversion en une seule classe : **neutre** si toutes les notes sont nulles, sinon **l'émotion la plus forte** ; les segments où plusieurs émotions sont à égalité au maximum sont retirés et comptés. Cette conversion est une limite : le « neutre » de MOSEI signifie « aucune émotion relevée », ce qui n'est pas exactement le « neutre » de MELD.

**Contexte.** Les 8 énoncés précédents du même dialogue (MELD, M3ED, AkaCE) ou les 8 segments précédents de la même vidéo (MOSEI). Le même k pour tous les jeux, pour que les comparaisons entre jeux ne dépendent pas de ce choix (l'article utilise 40, 20 et 2).

## 3. Deux échelles

Faute de GPU A100 ou L4 disponible sur Colab, le projet est mené d'abord **à l'échelle de l'énoncé**, qui tourne sur n'importe quel GPU (T4 compris) :

| | Échelle de l'énoncé (lots `P_`) | Échelle de l'article (lots `A_` à `E_`) |
|---|---|---|
| Modèle | Gemma-3-270M-it, gelé, sans compression | Gemma-3-4B-it, gelé, 4 bits |
| LoRA | r = 8, α = 16, sur q, k, v, o | r = 64, α = 128, attention et couches denses |
| Contexte | 3 énoncés | 8 énoncés |
| Entraînement | 800 énoncés (graine 42, stratifié), 5 époques, lot effectif 16, lr LoRA 2e-4 | jeu complet (MOSEI et M3ED plafonnés à 5 000), 1 à 3 époques, lot effectif 48, lr 5e-5 |
| Validation / test | 300 énoncés / test complet | complets |
| Graines | 3 pour toutes les variantes | 3 pour S2 et S1h, 1 pour S0 et S1 (MELD) |

À l'échelle de l'énoncé, 800 énoncés font peu de mises à jour par époque : d'où 5 époques, un lot effectif de 16 et un taux d'apprentissage plus élevé pour LoRA (2e-4, valeur courante pour un rang de 8). Le test reste complet : il ne coûte presque rien avec un modèle de cette taille, et un test de 200 énoncés laisserait 5 à 10 exemples pour les émotions rares, trop peu pour une macro-F1 fiable. L'échelle de l'article reste en option, si un A100 ou un L4 se libère.

## 3 bis. Modèle commun (échelle de l'article)

Gemma-3-4B-it gelé, LoRA r = 64, α = 128 sur l'attention et les couches denses, quantifié en 4 bits sur GPU (Colab L4). Entrée : `[CTX] contexte [UTT] énoncé [MMS] descriptions [SEP]` (le bloc `[MMS]` n'apparaît que si des descriptions sont utilisées).

Correction par rapport à la phase 1 : la tête de classification et le pooling ont leur propre taux d'apprentissage (1e-3), car à 5e-5 la tête restait sous-entraînée.

**Machines.** Colab (GPU L4, bfloat16) et Kaggle (2 GPU T4, float32, un run par GPU), toutes deux avec le modèle compressé en 4 bits. Chaque jeu de données est entraîné entièrement sur une seule machine : les variantes comparées entre elles le sont toujours sur le même matériel, enregistré dans chaque résultat. MELD et MOSEI sont sur Colab (le transfert entre eux recharge les poids sur la même machine), AkaCE sur Kaggle.

**Accélérations sans effet sur les résultats.** Lots de 8 énoncés sur L4 (4 sur T4) de longueurs voisines, accumulation jusqu'au même lot effectif de 48 ; attention `sdpa` ; gradient checkpointing seulement quand la mémoire l'exige (T4). Le contexte reste de 8 énoncés.

## 4. Variantes (Q1)

| Code | Pondération des classes | Régularisation KL (λ = 0,02) | Agrégation des tokens |
|---|---|---|---|
| `frozen_lr` | aucune | non | moyenne, modèle gelé + régression logistique (étape 3 de l'énoncé) |
| `S0` | aucune | non | moyenne |
| `S1` | nombre effectif, β = 0,9999 | oui | moyenne |
| `S1h` | nombre effectif | oui | une tête d'attention (référence de l'énoncé) |
| `S2` | nombre effectif | oui | prototypes de classe (équations 3 à 6 de l'article) |

Toutes les variantes LoRA gardent le lissage des étiquettes (0,15). Hyperparamètres identiques : lr LoRA 5e-5, cosinus avec 10 % de warmup, lot effectif 48. Époques fixées à l'avance, sans arrêt précoce : 1 pour MELD, M3ED et MOSEI, 3 pour AkaCE (petit jeu, comme l'article). L'article fait 3 époques sur M3ED ; on se limite à 1 pour le coût.

**Graines.** L'énoncé demande au moins 3 graines pour comparer les prototypes (S2) à la tête unique (S1h) : ces deux variantes ont 3 graines sur MELD. S0 et S1 n'en ont qu'une sur MELD, faute de temps : leurs écarts avec S2 se lisent avec la variation entre graines de S2 comme ordre de grandeur. Sur AkaCE, S1 et S2 ont 3 graines ; sur MOSEI, S2 en a 3 et S1 une.

**Plafonds d'entraînement.** MOSEI et M3ED sont limités à 5 000 énoncés d'entraînement (tirés au hasard, en gardant la répartition naturelle des émotions) ; leurs jeux de test restent complets.

## 5. Expériences (Q2)

1. **Transfert joué ↔ spontané.** Le modèle entraîné sur MELD est évalué sur le test de MOSEI, et inversement, puis comparé à l'évaluation dans le même jeu. MELD et MOSEI sont tous deux en anglais : seule la nature des données (et le domaine) change.
2. **Dépendance au personnage (MELD).** (a) Nom du locuteur dans l'entrée ou non. (b) Entraîner sans un personnage principal (Ross, Phoebe), tester sur ce personnage, et comparer au modèle entraîné avec lui. (c) Performance par personnage.
3. **Apport des descriptions de la voix et du visage, à la manière de DEVA.** Sur MELD et AkaCE (et MOSEI si ses vidéos sont disponibles) : texte seul, + voix (AED), + visage (VED), + les deux. Si les expressions jouées sont exagérées, les descriptions devraient apporter davantage sur les données jouées.
   - AED : openSMILE (eGeMAPS), hauteur, intensité, jitter, shimmer, chacun en low / normal / high selon les tertiles **du jeu d'entraînement** (DEVA les calcule sur tout le jeu, ce qui fait fuiter le test).
   - VED : OpenFace, 16 unités d'action ; une unité est retenue si elle est présente au moins 3 images de suite ; on garde les k = 4 plus longues.
   - Repère : l'article UniMER rapporte +2,7 points de macro-F1 sur MELD et +14,1 sur AkaCE avec ses propres descriptions (générées par un LLM multimodal). Les chiffres de DEVA portent sur le sentiment et ne sont pas comparables.
4. **Répartition des émotions.** Part de neutre, de chaque émotion et confusions typiques, jeux joués contre MOSEI.

**Limites à garder en tête.** Joué et spontané diffèrent aussi par le domaine (dialogues de fiction contre monologues d'avis) et par l'annotation (une émotion unique contre des notes converties). Un écart de transfert ne vient donc pas uniquement du jeu d'acteur ; l'expérience 2, interne à MELD, sert à isoler l'effet des personnages.

## 6. Évaluation

- Accuracy, F1 pondéré, F1 macro, F1 par classe, matrice de confusion, part des énoncés non neutres prédits neutres (« absorption »).
- 3 graines (42, 123, 456), moyenne ± écart-type. Le test n'est évalué qu'une fois par run ; la variante retenue pour Q2 est choisie sur la macro-F1 de **validation** de MELD.

## 7. Plan

**Échelle de l'énoncé (prioritaire)** : `test_petit`, puis `P_enonce` (MELD : référence gelée, S0, S1, S1h, S2 sur 3 graines), `P_equilibre` (AkaCE et MOSEI : S0, S1, S2 sur 3 graines), `P_acteurs` (nom du locuteur, Ross puis Phoebe retirés, 3 graines ; transfert MELD ↔ MOSEI).

**Échelle de l'article (si un A100 ou un L4 est disponible)** :

| Lot | Machine | Contenu |
|---|---|---|
| `test` | Colab et Kaggle | un run court : vérifie l'installation et mesure la vitesse |
| `A_meld` | Colab | référence gelée ; S2 et S1h sur 3 graines ; S1 et S0 sur une graine |
| `B_mosei` | Colab | MOSEI plafonné : S2 sur 3 graines, S1 |
| `C_acteurs` | Colab | nom du locuteur ; Ross puis Phoebe retirés ; transfert MELD ↔ MOSEI |
| `D_akace` | Kaggle | AkaCE : S1 et S2 sur 3 graines, S0 |
| `E_option` | selon le temps restant | M3ED plafonné ; description de la voix (AED) sur AkaCE |

Ordre : `test` sur les deux machines (jour 1), puis `A_meld` et `D_akace` en parallèle, puis `B_mosei` et `C_acteurs`. Le dernier jour est réservé à l'analyse et au rapport. M3ED (annotation à obtenir auprès des auteurs) et les descriptions du visage (compilation d'OpenFace, 10 Go de vidéos MELD) ne sont lancés que s'il reste du temps : ce sont les deux éléments les plus incertains.
