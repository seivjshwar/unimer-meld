# Émotions jouées, émotions vécues

### Équilibre des classes et jeu d’acteur dans la reconnaissance des émotions en conversation : reproduction et extension d’UniMER

**Saifeddine SAYAH · Éloïse HENRY · Valentine BOURY · Ragulan URUTHIRAKUMARAN**
Projet de Deep Learning, ING5, décembre 2026

![H1 partielle](https://img.shields.io/badge/H1_%C2%B7_pond%C3%A9rer_aide-partielle-F5EBDD?style=flat-square)
![H2 confirmée](https://img.shields.io/badge/H2_%C2%B7_prototypes-confirm%C3%A9e-66C2E0?style=flat-square)
![H3 infirmée](https://img.shields.io/badge/H3_%C2%B7_gain_et_d%C3%A9s%C3%A9quilibre-infirm%C3%A9e-FF8A65?style=flat-square)
![H4 confirmée](https://img.shields.io/badge/H4_%C2%B7_transfert-confirm%C3%A9e-66C2E0?style=flat-square)
![H5 infirmée](https://img.shields.io/badge/H5_%C2%B7_personnages-infirm%C3%A9e-FF8A65?style=flat-square)
![H6 inversée](https://img.shields.io/badge/H6_%C2%B7_voix_et_visage-invers%C3%A9e-FF8A65?style=flat-square)

> [!IMPORTANT]
> **En 30 secondes.** Nous reproduisons UniMER, une méthode de reconnaissance des émotions dans les dialogues, puis nous l’étendons à 4 corpus dans 3 langues, dont un corpus de **vraies personnes** (MOSEI) face à trois corpus **joués par des acteurs**. Trois résultats :
> - **Les prototypes d’attention battent la tête unique et sont stables** : 48,1 ± 1,0 de macro-F1 sur MELD, contre 43,4 ± 7,0.
> - **L’équilibrage n’aide que si le modèle a déjà un signal** : son gain diminue quand le déséquilibre augmente, à l’inverse de l’article, et il fait s’effondrer le modèle sur l’akan.
> - **Ce qu’on apprend sur des acteurs ne vaut pas pour des personnes réelles** : le transfert perd 49 à 63 % du score, le modèle n’apprend pas les personnages, et la voix et le visage aident deux fois plus sur le spontané.

## Résumé

La reconnaissance des émotions dans les conversations échoue surtout sur les émotions rares, comme la peur ou le dégoût. UniMER (Qin et Anastasiu, 2026) répond à ce problème avec un grand modèle de langue gelé adapté par LoRA, une perte pondérée par classe et une tête d’attention par émotion, guidée par un « prototype ». Nous reproduisons d’abord cette méthode en suivant les six étapes de l’énoncé (partie I). Nous posons ensuite deux questions que l’article laisse ouvertes (partie II). **Q1** : l’équilibrage des classes aide-t-il de la même façon sur des corpus différents ? **Q2** : peut-on apprendre les émotions sur des corpus joués par des acteurs, alors que ces émotions sont écrites dans un scénario ? Avec Gemma-3-4B, 4 corpus (MELD, M3ED, AkaCE, CMU-MOSEI), 5 variantes et 3 graines, soit 54 entraînements, nous confirmons l’intérêt des prototypes, mais pas la relation entre leur gain et le déséquilibre. Nous montrons aussi que les émotions jouées forment un domaine à part. Le code, les scores de chaque entraînement et les figures sont dans ce dépôt.

## Sommaire

1. [Introduction](#1-introduction)
2. [Partie I : le travail demandé](#2-partie-i--le-travail-demandé)
3. [Partie II : deux questions de recherche](#3-partie-ii--deux-questions-de-recherche)
4. [Q1 : l’équilibrage des classes selon le corpus](#4-q1--léquilibrage-des-classes-selon-le-corpus)
5. [Q2 : émotions jouées contre émotions spontanées](#5-q2--émotions-jouées-contre-émotions-spontanées)
6. [Discussion et pistes](#6-discussion-et-pistes)
7. [Limites et écarts](#7-limites-et-écarts)
8. [Reproductibilité](#8-reproductibilité)
9. [Références](#9-références)
10. [Annexe A : glossaire](#annexe-a--glossaire)
11. [Annexe B : détails techniques](#annexe-b--détails-techniques)

---

## 1. Introduction

**La tâche.** Dans un dialogue, on attribue à chaque réplique l’une de 7 émotions : neutre, colère, dégoût, peur, joie, tristesse, surprise. Les corpus sont très déséquilibrés. Dans MELD, la moitié des répliques est neutre, alors que la peur et le dégoût en représentent moins de 3 % chacun. Un modèle peut donc obtenir une bonne **accuracy** en ignorant les émotions rares. C’est pourquoi nous mesurons surtout la **macro-F1**, qui donne le même poids à chaque émotion (voir le [glossaire](#annexe-a--glossaire)).

**UniMER** repose sur trois idées : décrire la voix et le visage en texte, utiliser un seul modèle de langue gelé adapté par LoRA, et donner à chaque émotion sa propre tête d’attention, guidée par un prototype appris.

**Deux questions restent ouvertes.**
- L’article affirme que le gain des prototypes **augmente avec le déséquilibre** du corpus. Il ne le vérifie que sur trois corpus et avec un seul modèle.
- Tous ses corpus sont **joués** : séries, sitcom, films. Les émotions y sont écrites dans un scénario puis interprétées. Un modèle appris ainsi reconnaît-il les émotions de personnes réelles ?

**Contributions.**
1. Une reproduction des six étapes de l’énoncé, à l’échelle de l’article, avec 3 graines par variante.
2. Une comparaison de 5 variantes d’équilibrage sur 4 corpus et 3 langues (anglais, chinois, akan).
3. Trois expériences qui isolent l’effet du jeu d’acteur : transfert joué ↔ spontané, retrait de personnages, descriptions de la voix et du visage.
4. Les scores de chaque entraînement et un notebook qui refait toutes les analyses sans GPU.

---

## 2. Partie I : le travail demandé

Cette partie suit les six étapes de l’énoncé. Nous les avons réalisées à l’**échelle de l’article** (Gemma-3-4B, MELD complet) et non à l’échelle réduite prévue (Gemma-3-270M, 800 répliques). Cet écart est expliqué en [section 7](#7-limites-et-écarts).

### 2.1 Étape 1 : les données

MELD réunit 13 708 répliques de la série *Friends* (9 989 en entraînement, 1 109 en validation, 2 610 en test), dans le découpage officiel.

| Émotion | Entraînement | Part | Test |
|---|---:|---:|---:|
| neutre | 4 710 | 47,2 % | 1 256 |
| joie | 1 743 | 17,4 % | 402 |
| surprise | 1 205 | 12,1 % | 281 |
| colère | 1 109 | 11,1 % | 345 |
| tristesse | 683 | 6,8 % | 208 |
| dégoût | 271 | 2,7 % | 68 |
| peur | 268 | 2,7 % | 50 |

Ces effectifs sont ceux du tableau 2 de l’article. Le rapport entre la classe la plus fréquente et la plus rare est de **17,6 pour 1**.

**Pourquoi garder le déséquilibre.** C’est le problème que la méthode doit résoudre. Rééquilibrer artificiellement les données rendrait le test plus facile que la réalité, et effacerait l’effet des corrections que nous voulons justement mesurer.

### 2.2 Étape 2 : l’entrée textuelle

Chaque réplique est précédée des 8 répliques précédentes du même dialogue, au format de l’article : `[CTX] contexte [UTT] réplique [SEP]`. Voici les trois premières répliques du premier dialogue du test.

| # | Entrée | Vraie émotion | Prédiction (S2) |
|---|---|---|---|
| 1 | `[CTX] none [UTT] Why do all you’re coffee mugs have numbers on the bottom? [SEP]` | surprise | neutre |
| 2 | `[CTX] Why do all you’re coffee mugs have numbers on the bottom? [UTT] Oh. That’s so Monica can keep track. […] ‘Where’s number 27?!’ [SEP]` | colère | neutre |
| 3 | `[CTX] Why do all […] ‘Where’s number 27?!’ [UTT] Y'know what? [SEP]` | neutre | neutre |

- **Exemple 1, contexte vide** : c’est la première réplique du dialogue, le contexte vaut `none`. Rien dans le texte ne signale la surprise : c’est le ton qui la porte. Le modèle texte seul répond « neutre ». Avec la description de la voix (`low pitch, low loudness, high jitter, high shimmer`), le modèle de la partie II prédit bien « surprise ».
- **Exemple 2** : la colère de Rachel est ironique. Les mots sont calmes, seul le contexte et le `?!` la suggèrent.
- **Exemple 3** : « Y'know what? » est neutre seul, mais pourrait annoncer une émotion. Le contexte de 8 répliques permet au modèle de suivre le fil.

### 2.3 Étape 3 : la référence sans adaptation

Le modèle gelé produit, pour chaque réplique, la moyenne de ses états cachés. Une régression logistique sans pondération apprend à classer ces vecteurs.

| Modèle | Accuracy | F1 pondéré | Macro-F1 |
|---|---:|---:|---:|
| Toujours « neutre » | 48,1 | 31,3 | 9,3 |
| **Référence gelée + régression logistique** | **33,8** | **35,4** | **22,8** |
| LoRA, sans équilibrage (S0) | 61,8 | 56,4 | 33,6 |
| LoRA + prototypes (S2) | 59,3 ± 1,5 | 62,2 ± 1,2 | 48,1 ± 1,0 |

**L’écart entre accuracy et macro-F1.** Le modèle « toujours neutre » a une meilleure accuracy que la référence gelée (48,1 contre 33,8), mais une macro-F1 bien plus faible (9,3 contre 22,8). L’accuracy récompense la classe majoritaire ; la macro-F1 révèle que ce modèle ne reconnaît aucune autre émotion.

**Diagnostic.** La référence gelée prédit une répartition des émotions proche de la vraie (37 % de neutre prédit pour 48 % réels), mais elle se trompe de réplique : ses F1 vont de 5 (peur) à 49 (neutre). Les représentations du modèle gelé, moyennées, séparent mal les émotions. C’est l’adaptation LoRA qui crée cette séparation.

### 2.4 Étape 4 : LoRA

**L’idée.** Au lieu de modifier une grande matrice de poids $W$ (2 560 × 2 560 par exemple), LoRA la garde gelée et apprend une correction de faible rang : $W' = W + \frac{\alpha}{r} B A$, où $A$ a $r$ lignes et $B$ a $r$ colonnes. Avec $r = 64$, on apprend environ 2 × 64 × 2 560 nombres au lieu de 2 560², soit 20 fois moins par matrice. On adapte ainsi un modèle de 4 milliards de paramètres en n’en entraînant qu’une petite fraction.

**Pourquoi B est initialisé à zéro.** Au départ, $BA = 0$ : le modèle adapté est exactement le modèle d’origine. L’entraînement part donc d’un modèle qui fonctionne, et la correction grandit progressivement. Si $A$ et $B$ étaient tous deux aléatoires, la première passe ajouterait du bruit à toutes les couches. $A$ reste aléatoire, sinon le gradient de $B$ serait nul et rien n’apprendrait.

| Paramètres entraînables | Nombre | Part du modèle |
|---|---:|---:|
| LoRA, r = 64, α = 128, attention et couches denses | 119 M | 2,7 % |
| Tête S0 / S1 (moyenne) | 0,02 M | |
| Tête S1h (une tête d’attention) | 19,7 M | |
| Tête S2 (prototypes) | 59,0 M | |

L’énoncé demandait LoRA sur les seules projections q, k, v et o. Nous avons suivi l’article, qui l’applique aussi aux couches denses (gate, up, down).

### 2.5 Étape 5 : les prototypes et la tête unique

Pour chaque émotion $k$, un vecteur appris $p_k$, le **prototype**, sert de requête d’attention sur les états cachés $h_t$ des tokens (équations 3 à 6 de l’article) :

$$e_t^{(k)} = p_k^\top \tanh(W_h h_t + b_h), \qquad \alpha^{(k)} = \mathrm{softmax}_t\big(e^{(k)}\big), \qquad c_k = \sum_t \alpha_t^{(k)} h_t$$

$$s = \mathrm{MLP}\big([c_1; \dots; c_7]\big)$$

Chaque émotion construit ainsi son propre résumé $c_k$ de la réplique, en regardant les tokens qui la concernent. La **tête unique** (S1h) n’a qu’un seul vecteur de requête, partagé par toutes les émotions.

```mermaid
flowchart TB
    H["États cachés h₁ … h_T des tokens"] --> T["tanh(W_h h_t + b_h)"]
    P["Prototype p_k, appris, un par émotion"] --> E
    T --> E["Score de chaque token : e_t = p_kᵀ · tanh(…)"]
    E --> M["Masque : score du remplissage mis à moins l’infini"]
    M --> S["softmax sur les tokens : poids α_t, somme = 1"]
    S --> C["Résumé de l’émotion k : c_k = Σ α_t h_t"]
    H --> C
    C --> K["7 résumés concaténés → MLP → 7 scores"]
```

**Tests.** Sur des données aléatoires, avec une réplique complète et une réplique dont la moitié est du remplissage, nous vérifions que :
- les poids d’attention de chacune des 7 têtes somment à 1 (écart inférieur à 10⁻⁵) ;
- les tokens de remplissage reçoivent un poids exactement nul.

Les deux tests passent, pour S1h comme pour S2 (fonction `check_pooling` de [`src/unimer_lib.py`](src/unimer_lib.py)).

**Poids des classes.** Selon Cui et al. (2019), on pondère chaque classe par l’inverse de son nombre effectif d’exemples, $w_k = \frac{1-\beta}{1-\beta^{n_k}}$ avec $\beta = 0{,}9999$, puis on normalise. Sur MELD :

| neutre | colère | dégoût | peur | joie | tristesse | surprise |
|---:|---:|---:|---:|---:|---:|---:|
| 0,16 | 0,57 | 2,23 | 2,25 | 0,37 | 0,90 | 0,52 |

Une erreur sur la peur coûte donc 14 fois plus qu’une erreur sur « neutre ». La perte ajoute un lissage des étiquettes (0,15) et une régularisation vers la distribution uniforme (λ = 0,02).

### 2.6 Étape 6 : entraîner, évaluer, comparer

Toutes les variantes partagent les mêmes hyperparamètres ([annexe B](#annexe-b--détails-techniques)). Résultats sur le test de MELD, moyenne ± écart-type sur 3 graines (42, 123, 456) :

| Variante | Équilibrage | Agrégation | Accuracy | F1 pondéré | Macro-F1 | Prédits neutres à tort* |
|---|---|---|---:|---:|---:|---:|
| S0 (1 graine) | aucun | moyenne | 61,8 | 56,4 | 33,6 | 51,0 % |
| S1 (1 graine) | pondération + KL | moyenne | 48,3 | 53,2 | 38,9 | 8,9 % |
| S1h | pondération + KL | une tête | 52,6 ± 8,9 | 55,7 ± 9,3 | 43,4 ± 7,0 | 9,5 % |
| **S2** | pondération + KL | **prototypes** | **59,3 ± 1,5** | **62,2 ± 1,2** | **48,1 ± 1,0** | 10,8 % |
| Phase 1 (1 graine) | pondération | moyenne | 64,7 | 64,6 | 46,3 | |
| Article, texte seul (12B) | complet | prototypes | 69,9 | 69,3 | 54,6 | |

\* Part des répliques non neutres que le modèle prédit « neutre » (absorption par la classe majoritaire).

- **Les prototypes sont les meilleurs et les plus stables.** La tête unique s’effondre sur une graine (35,3), les prototypes jamais (47,0 à 48,7).
- **Sans équilibrage, le modèle absorbe la moitié des émotions dans « neutre »** : il a la meilleure accuracy et la pire macro-F1.
- **Les émotions rares passent de 0 à 20-27 de F1** (figure 8).

<p align="center"><img src="figures/rapport/fig8_f1_classe.png" width="760" alt="F1 par émotion selon la variante sur MELD"></p>
<p align="center"><sub><b>Figure 8.</b> F1 par émotion sur MELD. Sans équilibrage (S0), le dégoût et la peur ne sont jamais reconnus. Les prototypes (S2) les portent à 27 et 20.</sub></p>

<p align="center"><img src="figures/rapport/fig7_confusion.png" width="520" alt="Matrice de confusion de S2 sur MELD"></p>
<p align="center"><sub><b>Figure 7.</b> Matrice de confusion de S2 sur MELD (3 graines cumulées, en % par ligne). Les confusions restent entre émotions proches : colère et dégoût, tristesse et peur.</sub></p>

**Les têtes regardent-elles des tokens différents ?** Oui. La divergence de Jensen-Shannon moyenne entre les distributions d’attention des 7 têtes vaut 0,34 à 0,55 selon la graine (0 = têtes identiques ; ln 2 ≈ 0,69 = têtes totalement disjointes). Sur l’exemple 1, la tête « surprise » regarde les mots de contenu (*mugs, coffee, bottom, numbers*), la tête « neutre » le début de la séquence. Plusieurs têtes se concentrent toutefois sur des marqueurs de format (`]`, `?`, `[SEP]`). Cette analyse reste donc qualitative.

> [!TIP]
> **À retenir (partie I).** La méthode est reproduite : les prototypes atteignent 48,1 ± 1,0 de macro-F1, au-dessus de la phase 1 (46,3), et rendent visibles les émotions rares. L’écart avec l’article (54,6) s’explique en partie par un modèle 3 fois plus petit et un contexte 5 fois plus court.

---

## 3. Partie II : deux questions de recherche

### 3.1 De la phase 1 à la phase 2

La phase 1 avait reproduit UniMER sur MELD, en texte seul, avec une agrégation par moyenne et une seule graine (46,3 de macro-F1, entraînée en 6 h 28 sur un Mac). Trois choses restaient impossibles à conclure : avec une graine, un écart peut venir du hasard ; les prototypes et l’équilibrage n’étaient pas comparés ; et un seul corpus, joué, ne dit rien des autres.

### 3.2 Questions et hypothèses

| Question | Hypothèse | Comment la tester |
|---|---|---|
| **Q1.** L’équilibrage aide-t-il, et pareil sur chaque corpus ? | **H1.** Pondérer les classes fait mieux que rien (S1 > S0). | S1 − S0 sur 4 corpus |
| | **H2.** Un prototype par émotion fait mieux qu’une tête unique (S2 > S1h). | S2 contre S1h sur MELD, 3 graines |
| | **H3.** Ce gain croît avec le déséquilibre (affirmé par l’article). | S2 − S1 selon le déséquilibre |
| **Q2.** Peut-on apprendre les émotions sur des acteurs ? | **H4.** Un modèle appris sur du joué se transfère mal au spontané, et inversement. | MELD → MOSEI et MOSEI → MELD |
| | **H5.** Le modèle s’appuie sur l’identité et le style des personnages. | Retirer Ross puis Phoebe de l’entraînement ; ajouter le nom du locuteur |
| | **H6.** La voix et le visage aident plus sur le joué, aux expressions plus marquées. | Gain des descriptions DEVA sur joué et spontané |

### 3.3 Corpus

| Corpus | Langue | Nature | Taille | Découpage | Déséquilibre |
|---|---|---|---:|---|---:|
| MELD | anglais | joué (sitcom *Friends*) | 13 708 | officiel | 17,6 : 1 |
| M3ED | chinois | joué (56 séries) | 24 449 | 70/15/15 par dialogue | 25,4 : 1 |
| AkaCE | akan (Ghana) | joué (21 films) | 6 147 | colonne `split`, dialogues entiers | 32,5 : 1 |
| CMU-MOSEI | anglais | **spontané** (vlogs YouTube) | 20 027 | standard du SDK CMU | 27,5 : 1 |

<p align="center"><img src="figures/rapport/fig1_corpus.png" width="760" alt="Répartition des émotions dans les 4 corpus"></p>
<p align="center"><sub><b>Figure 1.</b> Répartition des émotions à l’entraînement. Dans MOSEI, la joie domine et le neutre est rare : c’est l’inverse des corpus joués.</sub></p>

**MOSEI** donne pour chaque segment une note de 0 à 3 pour six émotions. Nous la convertissons en une seule classe : « neutre » si toutes les notes sont nulles, sinon l’émotion la plus notée. Les 2 871 segments où plusieurs émotions sont à égalité sont retirés.

### 3.4 Protocole

- **Modèle commun** : Gemma-3-4B-it gelé, compressé en 4 bits (QLoRA), LoRA r = 64, contexte de 8 répliques, 1 époque (3 pour AkaCE, plus petit), lot effectif de 48.
- **Variantes** : référence gelée, S0, S1, S1h et S2 (tableau de l’étape 6).
- **Graines** : 3 (42, 123, 456) pour les variantes comparées entre elles ; S0, et S1 sur MELD, n’en ont qu’une.
- **Descriptions DEVA** (Wu et al., 2025) : la voix et le visage sont résumés en une phrase ajoutée à l’entrée (`[MMS] …`).
  - Voix : hauteur, intensité, jitter et shimmer (openSMILE), classés bas, normal ou haut selon les tertiles du jeu d’entraînement.
  - Visage : unités d’action d’OpenFace présentes au moins 3 images de suite ; on garde les 4 plus longues.
  - MELD et AkaCE : voix depuis l’audio. MOSEI : voix et visage depuis les caractéristiques fournies par ses auteurs.
- **Matériel** : une carte NVIDIA H100 louée (RunPod), 7 à 14 minutes par entraînement.

```mermaid
flowchart TB
    A["Dialogue<br>8 répliques de contexte"] --> T["Entrée texte<br>[CTX] … [UTT] … [MMS] … [SEP]"]
    V["Audio et visage<br>(openSMILE, OpenFace, COVAREP)"] --> D["Descriptions DEVA<br>« low pitch, raises brows… »"]
    D --> T
    T --> G["Gemma-3-4B gelé<br>4 bits + LoRA r = 64"]
    G --> P["Agrégation<br>moyenne · une tête · prototypes"]
    P --> L["7 scores<br>perte pondérée + lissage + KL"]
```

---

## 4. Q1 : l’équilibrage des classes selon le corpus

<p align="center"><img src="figures/rapport/fig2_variantes.png" width="760" alt="Macro-F1 par corpus et par variante"></p>
<p align="center"><sub><b>Figure 2.</b> Macro-F1 sur le test pour chaque corpus et chaque variante. Les ronds orange indiquent l’article en texte seul, le losange la phase 1, la ligne pointillée le hasard.</sub></p>

| Macro-F1 | S0 | S1 | S2 | S1 − S0 | S2 − S1 |
|---|---:|---:|---:|---:|---:|
| MELD | 33,6 | 38,9 | **48,1 ± 1,0** | +5,3 | +9,2 |
| M3ED | 30,2 | 37,0 ± 1,0 | **39,2 ± 0,9** | +6,8 | +2,3 |
| MOSEI | 23,9 | 24,7 ± 1,3 | **25,5 ± 1,2** | +0,8 | +0,9 |
| AkaCE | 14,2 | 11,8 ± 4,5 | 12,0 ± 0,6 | −2,5 | +0,2 |

**H1, partielle.** Pondérer aide nettement sur MELD et M3ED, à peine sur MOSEI, et fait pire sur AkaCE.

**H2, confirmée.** Sur MELD, S2 fait mieux que S1h (48,1 contre 43,4), et surtout sans effondrement : l’écart-type passe de 7,0 à 1,0.

**H3, infirmée.** Le gain des prototypes **diminue** quand le déséquilibre augmente, alors que l’article le voit croître (figure 3). Avec 4 corpus, ce n’est pas une loi. Les corpus les plus déséquilibrés sont aussi ceux où le modèle a le moins de signal : le déséquilibre et la difficulté se confondent.

<p align="center"><img src="figures/rapport/fig3_gain.png" width="600" alt="Gain des prototypes selon le déséquilibre"></p>
<p align="center"><sub><b>Figure 3.</b> Gain des prototypes selon le déséquilibre. Notre comparaison (S2 − S1) et celle de l’article (prototypes contre multi-têtes, Gemma-3-12B) ne mesurent pas exactement la même chose, mais les tendances sont opposées.</sub></p>

**Le cas AkaCE.** Toutes les variantes restent au niveau du hasard (14,3), en validation comme en test. Il n’y a pas d’erreur de données : nous avons vérifié les étiquettes et le découpage. Le modèle ne tire presque aucune émotion du texte en akan.
- Sans pondération (S0), il prédit « neutre » 84 % du temps.
- Avec pondération, il bascule sur la classe la plus rare : 60 % de ses prédictions sont « dégoût », qui ne fait que 4 % du test.

Nous avons testé la configuration de l’article pour AkaCE (contexte de 2 répliques, lot de 24, soit deux fois plus de mises à jour) : **13,9 ± 2,1**, toujours au niveau du hasard. L’écart avec l’article (26,9 en texte seul) vient donc plutôt de la taille du modèle (4B contre 12B) ou du découpage (nos films de test sont tous inédits).

> [!TIP]
> **À retenir (Q1).** Les prototypes stabilisent l’entraînement et aident là où le modèle comprend la langue. Mais l’équilibrage redistribue un signal existant : sans signal, il ne fait que pousser le modèle vers les classes rares.

---

## 5. Q2 : émotions jouées contre émotions spontanées

### 5.1 Transfert joué ↔ spontané (H4)

<p align="center"><img src="figures/rapport/fig4_transfert.png" width="780" alt="Transfert entre MELD et MOSEI"></p>
<p align="center"><sub><b>Figure 4.</b> À gauche, la macro-F1 quand on entraîne sur un corpus et teste sur l’autre. À droite, la F1 par émotion après transfert.</sub></p>

Hors de son corpus d’origine, le modèle perd **49 %** de son score (MELD → MOSEI : 12,9 contre 25,5) et **63 %** dans l’autre sens (MOSEI → MELD : 17,9 contre 48,1). Deux émotions expliquent beaucoup :
- **la joie** fait 48 % de MOSEI, mais un modèle appris sur MELD ne la reconnaît qu’à 9 de F1 : la joie d’un vlog ne ressemble pas à celle d’une sitcom ;
- **le neutre** tombe à 6 de F1 de MOSEI vers MELD : le « neutre » de MOSEI signifie « aucune émotion notée », ce qui n’est pas le neutre de MELD.

**H4 confirmée**, avec une réserve : MOSEI diffère aussi par le domaine (monologues d’opinion) et par l’annotation (notes converties). Les deux expériences suivantes, internes ou ciblées, servent à isoler l’effet du jeu d’acteur.

### 5.2 Les personnages (H5)

<p align="center"><img src="figures/rapport/fig5_personnages.png" width="680" alt="Effet des personnages"></p>
<p align="center"><sub><b>Figure 5.</b> Pour « Ross retiré » et « Phoebe retirée », l’écart est mesuré sur les seules répliques du personnage (373 et 291 répliques de test), entre un modèle entraîné avec lui et un modèle entraîné sans lui, à graine égale. Pour le nom du locuteur, l’écart porte sur tout le test.</sub></p>

Si le modèle apprenait le style d’un acteur, le retirer de l’entraînement ferait baisser le score sur ses répliques. Ce n’est pas le cas : −0,6 ± 1,1 pour Ross, +0,5 ± 1,8 pour Phoebe. Ajouter le nom du locuteur dans l’entrée n’aide pas non plus (+0,5). Les scores par personnage varient pourtant, de 43,6 (Monica) à 51,8 (Ross) : certains rôles sont plus faciles, mais le modèle ne s’appuie pas sur leur identité. **H5 infirmée.**

### 5.3 La voix et le visage (H6)

<p align="center"><img src="figures/rapport/fig6_deva.png" width="680" alt="Gain des descriptions de la voix et du visage"></p>
<p align="center"><sub><b>Figure 6.</b> Gain de macro-F1 apporté par les descriptions DEVA, graine par graine.</sub></p>

| Corpus | Descriptions | Texte seul | Avec descriptions | Gain moyen | Graines en gain |
|---|---|---:|---:|---:|---:|
| MELD (joué) | voix | 48,1 ± 1,0 | 49,2 ± 1,3 | +1,0 | 2 sur 3 |
| AkaCE (joué) | voix | 12,0 ± 0,6 | 13,0 ± 2,0 | +1,0 | 2 sur 3 |
| MOSEI (spontané) | voix + visage | 25,5 ± 1,2 | 27,5 ± 1,4 | **+2,0** | **3 sur 3** |
| MOSEI, graine 42 | voix seule / visage seul | 24,5 | 25,8 / 26,1 | +1,3 / +1,6 | |

Nous attendions l’inverse : des expressions jouées, plus marquées, devaient profiter davantage des descriptions. Elles aident en fait **deux fois plus sur le spontané**, et de façon régulière (3 graines sur 3). **H6 inversée.** Le visage seul et la voix seule y contribuent chacun.

> [!TIP]
> **À retenir (Q2).** Dans un corpus joué, l’émotion est d’abord écrite dans le scénario : le texte suffit presque, et le modèle n’a pas besoin des acteurs. Chez des personnes réelles, l’émotion passe davantage par la voix et le visage. Les corpus joués sont fiables en interne, mais forment un domaine à part.

---

## 6. Discussion et pistes

**Ce que nos résultats révèlent, au-delà des deux questions.**
1. **La variance compte autant que la moyenne.** Selon la graine, la tête unique passe de 35,3 à 48,1. Un seul entraînement, comme en phase 1, ne permet pas de conclure.
2. **Pondérer sans signal fait basculer le modèle.** Sur AkaCE, la pondération envoie 60 % des prédictions vers « dégoût ». Un équilibrage appliqué sans vérification peut faire pire que rien.
3. **Pour une langue peu dotée, le goulot est le modèle de base.** Ni l’équilibrage, ni l’architecture, ni la configuration de l’article ne compensent une langue mal comprise.
4. **Une étiquette change de sens d’un corpus à l’autre.** Le « neutre » ne se transfère pas entre MOSEI et MELD.
5. **Le modèle gelé ne sépare pas les émotions.** La référence gelée reste à 22,8 : c’est l’adaptation qui fait le travail.

**Pistes.**
- **Isoler le jeu d’acteur dans un même corpus.** IEMOCAP (Busso et al., 2008) réunit des scènes scénarisées et improvisées, jouées par les mêmes acteurs. On comparerait joué et improvisé sans changer ni de domaine ni d’annotation.
- **Décrire le visage dans les corpus joués**, en repérant qui parle dans les scènes à plusieurs visages, pour tester H6 jusqu’au bout.
- **Garder plusieurs émotions par segment dans MOSEI** : prédire les intensités plutôt qu’une émotion dominante convertie.
- **Pour l’akan**, un modèle plus gros ou multilingue, ou une traduction préalable vers l’anglais.
- **Un équilibrage prudent** : ajuster les logits après l’entraînement plutôt qu’une pondération fixe, et vérifier d’abord qu’un signal existe.

---

## 7. Limites et écarts

**Écarts avec l’énoncé.** L’énoncé prévoyait Gemma-3-270M, 800 répliques d’entraînement, LoRA r = 8 sur q, k, v, o et un contexte de 3, pour travailler sans GPU. Disposant d’un GPU, nous avons travaillé à l’échelle de l’article : Gemma-3-4B, corpus complets, LoRA r = 64 sur toutes les couches, contexte de 8. Les six étapes sont toutes couvertes, avec un modèle plus grand.

**Écarts avec l’article.**
- Modèle 4B au lieu de 12B, compressé en 4 bits.
- Contexte de 8 répliques au lieu de 40 (MELD) et 20 (M3ED).
- Une époque sans arrêt précoce, 3 graines au lieu de 5.

**Limites des données.**
- **MOSEI** : la conversion en émotion dominante simplifie des annotations multi-émotions, et 2 871 segments ex æquo sont retirés.
- **AkaCE** : le découpage par film diffère de celui de l’article, qui n’est pas documenté.
- **M3ED** : découpage 70/15/15 par dialogue, dans l’ordre du fichier.

**Limites des descriptions.**
- Le visage n’est décrit que sur MOSEI, à partir des caractéristiques OpenFace fournies.
- La voix de MOSEI vient de COVAREP (hauteur et intensité seulement), et non d’openSMILE comme pour MELD et AkaCE.

**Limites statistiques.** S0, ainsi que S1 sur MELD, n’ont qu’une graine. Un seul modèle de base est testé.

---

## 8. Reproductibilité

- **Code** : [`src/unimer_lib.py`](src/unimer_lib.py) (données, modèle, variantes, entraînement, évaluation) et [`scripts/lancer.py`](scripts/lancer.py) pour lancer un lot d’expériences (`python scripts/lancer.py --lot A_meld --racine <dossier>`).
- **Descriptions DEVA** : `scripts/deva_audio.py` (MELD), `scripts/deva_akace.py`, `scripts/deva_mosei.py`.
- **Analyse sans GPU** : [`notebooks/Analyse_resultats.ipynb`](notebooks/Analyse_resultats.ipynb) refait les tableaux et figures à partir de [`results/phase2/runs/`](results/phase2/runs), qui contient les scores de chacun des 54 entraînements.
- **Protocole complet** : [`docs/PROTOCOLE.md`](docs/PROTOCOLE.md).
- **Matériel et coût** : une NVIDIA H100 80 Go louée sur RunPod, environ 35 $ au total. La reprise après coupure est vérifiée : un entraînement repris donne exactement les mêmes poids.
- **Adaptateurs** : sur Hugging Face, dans un dépôt privé disponible sur demande.
- **Licences** : la licence d’AkaCE interdit toute redistribution. Le dépôt ne contient donc ni texte, ni prédiction, ni description de ce corpus, seulement des scores.

---

## 9. Références

- Bagher Zadeh, A. et al. (2018). Multimodal Language Analysis in the Wild: CMU-MOSEI Dataset and Interpretable Dynamic Fusion Graph. *ACL*.
- Busso, C. et al. (2008). IEMOCAP: Interactive emotional dyadic motion capture database. *Language Resources and Evaluation*.
- Cui, Y., Jia, M., Lin, T.-Y., Song, Y. et Belongie, S. (2019). Class-Balanced Loss Based on Effective Number of Samples. *CVPR*.
- Dettmers, T., Pagnoni, A., Holtzman, A. et Zettlemoyer, L. (2023). QLoRA: Efficient Finetuning of Quantized LLMs. *NeurIPS*.
- Gemma Team (2025). Gemma 3 Technical Report.
- Hu, E. J. et al. (2022). LoRA: Low-Rank Adaptation of Large Language Models. *ICLR*.
- Poria, S. et al. (2019). MELD: A Multimodal Multi-Party Dataset for Emotion Recognition in Conversations. *ACL*.
- Qin et Anastasiu (2026). UniMER: Multilingual Multimodal Emotion Recognition with Prototype-Guided Attention Pooling. *EMNLP*.
- Sasu, D. et al. (2025). Akan Cinematic Emotions (ACE). *Findings of ACL*.
- Wu et al. (2025). Enriching Multimodal Sentiment Analysis through Textual Emotional Descriptions of Visual-Audio Content (DEVA). *AAAI*.
- Zhao, J. et al. (2022). M3ED: Multi-modal Multi-scene Multi-label Emotional Dialogue Database. *ACL*.

---

## Annexe A : glossaire

| Terme | Explication |
|---|---|
| **Absorption par « neutre »** | Part des répliques porteuses d’une émotion que le modèle classe « neutre ». Symptôme typique d’un modèle qui suit la classe majoritaire. |
| **Accuracy** | Part des répliques bien classées. Trompeuse quand une classe domine : prédire toujours « neutre » donne 48 % sur MELD. |
| **Agrégation (pooling)** | Façon de résumer les vecteurs de tous les tokens en un seul vecteur pour classer la réplique : moyenne, une tête d’attention, ou un prototype par émotion. |
| **Annotation** | Étiquettes posées par des humains sur les données. Deux corpus peuvent annoter différemment la même émotion. |
| **Attention** | Mécanisme qui attribue un poids à chaque token : le modèle « regarde » davantage les tokens importants. Les poids somment à 1. |
| **Classe** | L’une des 7 émotions à prédire. |
| **Contexte** | Les répliques qui précèdent celle à classer dans le dialogue (ici les 8 précédentes). |
| **Corpus joué / spontané** | Joué : émotions écrites dans un scénario et interprétées par des acteurs (MELD, M3ED, AkaCE). Spontané : personnes réelles qui s’expriment librement (MOSEI). |
| **Découpage (split)** | Séparation des données en entraînement, validation et test. Le test n’est jamais vu pendant l’entraînement. |
| **Déséquilibre** | Rapport entre le nombre d’exemples de la classe la plus fréquente et celui de la plus rare (17,6 : 1 pour MELD). |
| **DEVA** | Méthode qui décrit la voix (hauteur, intensité, jitter, shimmer) et le visage (unités d’action) en une phrase de texte ajoutée à l’entrée. |
| **Domaine** | Le type de données : sitcom, films, vlogs… Un modèle généralise moins bien hors de son domaine d’entraînement. |
| **Écart-type (±)** | Mesure de la dispersion des résultats entre graines. 48,1 ± 1,0 signifie que les scores varient d’environ 1 point autour de 48,1. |
| **Époque** | Un passage complet sur les données d’entraînement. |
| **F1** | Moyenne harmonique de la précision (parmi les prédictions d’une émotion, combien sont justes) et du rappel (parmi les vraies répliques de cette émotion, combien sont trouvées). |
| **F1 pondéré** | Moyenne des F1 des émotions, pondérée par leur fréquence. Proche de l’accuracy, il favorise les classes fréquentes. |
| **Gain** | Différence de score entre deux variantes, en points de macro-F1. « S2 − S1 = +9,2 » : les prototypes font 9,2 points de mieux que la moyenne. |
| **Gelé (modèle)** | Modèle dont on ne modifie pas les poids d’origine. On n’entraîne que les adaptateurs LoRA et la tête. |
| **Graine (seed)** | Nombre qui fixe le hasard d’un entraînement : initialisation, ordre des exemples. Changer de graine montre si un résultat est solide ou dû à la chance. |
| **Hasard (niveau du)** | Score d’un modèle qui répondrait au hasard. Avec 7 classes, environ 14,3 de macro-F1. |
| **Hyperparamètre** | Réglage choisi avant l’entraînement : taux d’apprentissage, taille de lot, rang LoRA… |
| **Jitter / shimmer** | Petites irrégularités de la fréquence (jitter) et de l’amplitude (shimmer) de la voix, liées par exemple au stress ou à l’émotion. |
| **Lissage des étiquettes** | On remplace la cible « 100 % cette émotion » par « 85 % cette émotion, le reste réparti ». Limite l’excès de confiance du modèle. |
| **LoRA** | Adaptation d’un grand modèle par une petite correction de faible rang ajoutée à ses matrices, au lieu de modifier tous ses poids. |
| **Lot (batch)** | Groupe d’exemples traités ensemble avant une mise à jour des poids. Le lot effectif est le nombre d’exemples par mise à jour. |
| **Macro-F1** | Moyenne simple des F1 des 7 émotions. Chaque émotion compte autant, rare ou non : c’est notre mesure principale. |
| **Matrice de confusion** | Tableau qui croise vraie émotion et émotion prédite. Elle montre quelles émotions le modèle confond. |
| **Mise à jour** | Une modification des poids du modèle, après chaque lot effectif. |
| **Nombre effectif d’exemples** | Correction de Cui et al. (2019) : au-delà d’un certain nombre, des exemples supplémentaires d’une classe apportent de moins en moins d’information. Sert à calculer les poids des classes. |
| **Pondération des classes** | Une erreur sur une émotion rare coûte plus cher pendant l’entraînement (14 fois plus pour la peur que pour « neutre » sur MELD). |
| **Prototype** | Vecteur appris propre à chaque émotion, qui sert de requête d’attention : chaque émotion choisit les tokens qui la concernent. |
| **Référence gelée** | Modèle non adapté dont on moyenne les états cachés, suivi d’une régression logistique : sert de point de comparaison. |
| **Signal** | Information réellement présente dans les données et exploitable par le modèle pour distinguer les émotions. Sans signal (AkaCE), le modèle ne fait pas mieux que le hasard. |
| **Token** | Morceau de texte (mot, partie de mot, ponctuation) que le modèle traite comme une unité. |
| **Transfert** | Évaluer sur un corpus un modèle entraîné sur un autre. |
| **Unité d’action (AU)** | Mouvement élémentaire du visage (lever les sourcils, plisser le nez…), codé selon le système FACS. |
| **Validation** | Données mises à part pour régler et surveiller l’entraînement, distinctes du test. |
| **Variante** | Une configuration du modèle comparée aux autres : S0, S1, S1h, S2, référence gelée. |

---

## Annexe B : détails techniques

<details>
<summary><b>Hyperparamètres communs</b></summary>

| Paramètre | Valeur |
|---|---|
| Modèle | Gemma-3-4B-it, gelé, 4 bits NF4 (QLoRA), calcul en bfloat16 |
| LoRA | r = 64, α = 128, q, k, v, o, gate, up, down |
| Contexte | 8 répliques (AkaCE, configuration article : 2) |
| Longueur maximale | 512 tokens, troncature à gauche |
| Optimiseur | AdamW, lr LoRA 5·10⁻⁵, lr de la tête 2·10⁻⁴, cosinus, 10 % de montée progressive |
| Lot effectif | 48 (lots de 8 × 6) ; AkaCE, configuration article : 24 |
| Époques | 1 (MELD, M3ED, MOSEI), 3 (AkaCE) |
| Perte | entropie croisée pondérée (β = 0,9999), lissage 0,15, KL vers l’uniforme λ = 0,02 (S1, S1h, S2) |
| Normalisation | LayerNorm des états cachés avant l’agrégation, pour toutes les variantes |
| Graines | 42, 123, 456 |

</details>

<details>
<summary><b>Tous les résultats par corpus (accuracy, F1 pondéré, macro-F1)</b></summary>

| Corpus | Variante | Accuracy | F1 pondéré | Macro-F1 | Graines |
|---|---|---:|---:|---:|---:|
| MELD | S0 | 61,8 | 56,4 | 33,6 | 1 |
| MELD | S1 | 48,3 | 53,2 | 38,9 | 1 |
| MELD | S1h | 52,6 ± 8,9 | 55,7 ± 9,3 | 43,4 ± 7,0 | 3 |
| MELD | S2 | 59,3 ± 1,5 | 62,2 ± 1,2 | 48,1 ± 1,0 | 3 |
| M3ED | S0 | 51,2 | 46,8 | 30,2 | 1 |
| M3ED | S1 | 40,0 ± 2,2 | 43,9 ± 2,0 | 37,0 ± 1,0 | 3 |
| M3ED | S2 | 45,6 ± 0,8 | 47,9 ± 1,1 | 39,2 ± 0,9 | 3 |
| MOSEI | S0 | 51,7 | 44,7 | 23,9 | 1 |
| MOSEI | S1 | 33,7 ± 2,1 | 38,7 ± 2,0 | 24,7 ± 1,3 | 3 |
| MOSEI | S2 | 35,5 ± 3,1 | 40,3 ± 2,1 | 25,5 ± 1,2 | 3 |
| AkaCE | S0 | 34,5 | 26,1 | 14,2 | 1 |
| AkaCE | S1 | 13,8 ± 4,6 | 17,0 ± 5,6 | 11,8 ± 4,5 | 3 |
| AkaCE | S2 | 16,1 ± 1,2 | 18,8 ± 1,1 | 12,0 ± 0,6 | 3 |
| AkaCE, config. article | S0 | 36,0 | 26,6 | 13,2 | 1 |
| AkaCE, config. article | S2 | 16,3 ± 2,6 | 19,3 ± 3,1 | 13,9 ± 2,1 | 3 |

</details>

<details>
<summary><b>Problèmes rencontrés et corrections</b></summary>

- **Perte initiale de plusieurs dizaines** : les états cachés de Gemma 3 ont des valeurs de plusieurs centaines. Une LayerNorm avant l’agrégation et un taux d’apprentissage de la tête ramené à 2·10⁻⁴ ont stabilisé l’entraînement.
- **Le mot akan « Na »** était lu comme une valeur manquante par pandas : lecture corrigée.
- **M3ED et MOSEI d’abord plafonnés à 5 000 répliques** pour le coût : environ 100 mises à jour seulement, scores trop bas (M3ED à 32). Les plafonds ont été retirés.
- **Saturation de la mémoire GPU** quand deux entraînements avec descriptions tournaient ensemble : ils ont été enchaînés.
- **Film 13 d’AkaCE** : heures mal saisies dans l’annotation, relues au bon format.

</details>
