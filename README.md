<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:f12711,100:f5af19&height=200&section=header&text=RNN%20vs%20LSTM&fontSize=56&fontColor=ffffff&animation=fadeIn&fontAlignY=38&desc=Classification%20de%20sentiments%20sur%20IMDb%20%C2%B7%20dashboard%20Streamlit%20explicable&descSize=19&descAlignY=60" alt="Bannière RNN vs LSTM" width="100%">

<img src="https://readme-typing-svg.herokuapp.com?font=Fira+Code&weight=600&size=20&pause=1200&color=F12711&center=true&vCenter=true&width=800&lines=50+000+critiques+IMDb+%C2%B7+RNN+vs+LSTM;LSTM+84%2C30+%25+vs+RNN+73%2C24+%25+(%2B11%2C06+pts);Dashboard+Streamlit+%C2%B7+6+onglets;IA+explicable+%C2%B7+incertitude+%C2%B7+analyse+par+phrase" alt="Texte animé">

<br>

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0-EE4C2C?logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging_Face-Datasets-FFD21E?logo=huggingface&logoColor=black)
![Streamlit](https://img.shields.io/badge/Streamlit-1.22-FF4B4B?logo=streamlit&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebooks-F37626?logo=jupyter&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-yellow)

**Projet Master 2 · Data Science · NLP et Deep Learning**

*Un réseau à mémoire longue (LSTM) justifie-t-il vraiment son coût face à un RNN simple ? Mesure, comparaison et dashboard pour s'en assurer.*

</div>

---

> **En 30 secondes.** Deux réseaux récurrents bidirectionnels (RNN et LSTM) sont entraînés sur **50 000 critiques IMDb**. Le **LSTM atteint 84,30 %** d'accuracy contre 73,24 % pour le RNN, soit **+11,06 points** et **41 % d'erreurs en moins**, au prix d'un temps d'inférence **2,2 fois plus long**. Un **dashboard Streamlit à 6 onglets** permet de tester les deux modèles en direct, avec incertitude, mots influents et analyse phrase par phrase.

### 🏅 Résultats clés

| | RNN bidirectionnel | **LSTM bidirectionnel** | Écart |
|---|:---:|:---:|:---:|
| **Accuracy (test)** | 73,24 % | **84,30 %** | **+11,06 pts** |
| **F1-Score** | 0,7337 | **0,8393** | +0,1056 |
| **Taux d'erreur** | 26,76 % | **15,70 %** | −41 % |
| **Temps d'inférence** | 73 s | 161 s | × 2,2 |

<p align="center">
  <img src="images/dashboard-accueil.png" alt="Dashboard Streamlit : page d'accueil" width="90%">
</p>

---

## 📑 Table des matières

| | Section | | Section |
|---|---------|---|---------|
| 1 | [Contexte et objectif](#-contexte-et-objectif) | 8 | [Analyse critique](#-analyse-critique) |
| 2 | [Le problème central](#-le-problème-central) | 9 | [Installation](#-installation) |
| 3 | [Description du projet](#-description-du-projet) | 10 | [Structure du projet](#-structure-du-projet) |
| 4 | [Pipeline](#-pipeline) | 11 | [Stack technique](#-stack-technique) |
| 5 | [Résultats](#-résultats) | 12 | [Compétences démontrées](#-compétences-démontrées) |
| 6 | [Contrôle de cohérence](#-contrôle-de-cohérence) | 13 | [Limites et perspectives](#-limites-et-perspectives) |
| 7 | [Démonstration commentée](#-démonstration-commentée) | 14 | [Ce que les captures démontrent](#-ce-que-les-captures-démontrent) |

---

## 🎯 Contexte et objectif

L'analyse de sentiments sert à trier automatiquement des avis clients, à modérer des contenus ou à suivre une image de marque. Deux familles de réseaux récurrents sont classiques pour cette tâche : le **RNN** simple, rapide mais qui « oublie » le début d'un long texte, et le **LSTM**, qui garde une mémoire plus longue au prix d'un calcul plus lourd.

**Objectif :** mesurer ce que le LSTM apporte réellement par rapport au RNN, puis le rendre **testable et compréhensible** par un utilisateur non technique grâce à une application web.

| # | Objectif spécifique |
|---|---------------------|
| 1 | Construire un pipeline NLP complet (nettoyage, tokenisation, padding) |
| 2 | Entraîner un RNN et un LSTM bidirectionnels sur 10 epochs |
| 3 | Comparer leurs performances (accuracy, F1-Score) et leur coût (temps d'inférence) |
| 4 | Déployer un dashboard Streamlit pour tester les modèles en direct |
| 5 | Rendre les prédictions **explicables** (mots influents, analyse par phrase) |
| 6 | Afficher l'**incertitude** de chaque modèle, pas seulement un verdict |

## 🧩 Le problème central

> **Comment savoir si une architecture plus complexe justifie son coût face à un modèle simple, et comment rendre ses prédictions assez transparentes pour qu'un utilisateur puisse leur faire confiance ?**

| Difficulté | Pourquoi c'est difficile | Réponse apportée |
|------------|--------------------------|------------------|
| **Gain réel ou apparent ?** | Un seul chiffre peut tromper | Accuracy **et** F1-Score sur le jeu de test |
| **Coût du gain** | Un meilleur modèle est souvent plus lent | Temps d'inférence mesuré pour chaque modèle |
| **Dépendances longues** | Un RNN perd l'information des mots éloignés (*vanishing gradient*) | LSTM à portes, couches bidirectionnelles |
| **Boîte noire** | Un réseau de neurones ne dit pas pourquoi il décide | Mots influents, explication en langage naturel, analyse par phrase |
| **Niveau de certitude** | Un verdict binaire cache l'hésitation du modèle | Incertitude affichée pour chaque modèle |
| **Textes hors domaine** | Le modèle n'a vu que de l'anglais | Avertissement sur la langue (à fiabiliser, voir l'analyse critique) |
| **Utilisabilité** | Un notebook ne sert pas un utilisateur final | Dashboard Streamlit multi-onglets |

## 📖 Description du projet

| **Élément** | **Détail** |
|-------------|------------|
| **Tâche** | Classification de sentiments binaire (positif / négatif) |
| **Modèles** | RNN bidirectionnel vs LSTM bidirectionnel |
| **Dataset** | IMDb Reviews (Hugging Face), 50 000 critiques |
| **Vocabulaire** | 20 000 mots |
| **Padding** | 200 tokens |
| **Entraînement** | 10 epochs |
| **Seuil de décision** | 0,50 |

## 🔄 Pipeline

```mermaid
flowchart LR
    A["📄 IMDb<br/>50 000 critiques"] --> B["🧹 Nettoyage"]
    B --> C["🔤 Tokenisation<br/>vocabulaire de 20 000 mots"]
    C --> D["📏 Padding<br/>200 tokens"]
    D --> E["🔴 RNN bidirectionnel"]
    D --> F["🔵 LSTM bidirectionnel"]
    E --> G["📊 Évaluation<br/>accuracy · F1 · temps"]
    F --> G
    G --> H["🖥️ Dashboard Streamlit<br/>prédiction · incertitude · explication"]
```

## 📊 Résultats

| **Modèle** | **Accuracy** | **F1-Score** | **Taux d'erreur** | **Temps d'inférence** |
|------------|-------------:|-------------:|------------------:|----------------------:|
| **RNN** | 73,24 % | 0,7337 | 26,76 % | 73 s |
| **LSTM** | **84,30 %** | **0,8393** | **15,70 %** | 161 s |

> ✅ **Conclusion :** le LSTM surpasse le RNN de **+11,06 points d'accuracy**, soit **41 % d'erreurs en moins**. Cela confirme sa supériorité pour les dépendances longues (problème du *vanishing gradient*).

**Lecture des résultats**

- **Qualité contre coût :** le LSTM est environ **2,2 fois plus lent** en inférence (161 s contre 73 s). Le compromis est favorable quand la précision prime sur la vitesse.
- **Équilibre des erreurs :** accuracy et F1-Score sont très proches pour chaque modèle (écart de 0,001 à 0,004), donc les erreurs sont **réparties** entre critiques positives et négatives.
- **Convergence :** le LSTM est devant à chaque epoch affiché dans le dashboard.

| Epoch | RNN | LSTM | Avance du LSTM |
|:-----:|----:|-----:|---------------:|
| 1 | 57,28 % | 64,20 % | +6,92 pts |
| 5 | 75,57 % | 86,56 % | +10,99 pts |
| 10 | 86,50 % | 95,04 % | +8,54 pts |

## 🧪 Contrôle de cohérence

Les chiffres des différentes vues se recoupent. Ces vérifications sont calculées à partir des valeurs visibles sur les captures.

| Contrôle | Calcul | Résultat |
|----------|--------|----------|
| Gain d'accuracy | 84,30 − 73,24 | 11,06 pts ✅ |
| Réduction des erreurs | (26,76 − 15,70) / 26,76 | −41,3 % ✅ |
| Rapport des temps | 161 / 73 | × 2,2 ✅ |
| F1 proche de l'accuracy | 0,7337 vs 0,7324 · 0,8393 vs 0,8430 | Écarts de 0,001 et 0,004 ✅ |
| Confiance combinée (cas positif) | (94,46 + 99,87) / 2 | 97,2 % ✅ |
| Confiance combinée (cas négatif) | (6,29 + 0,25) / 2 | 3,3 % ✅ (mais voir l'analyse critique) |
| Longueur du texte positif | comptage des mots | 31 mots ✅ |
| Longueur du texte négatif | comptage des mots | 26 mots ✅ |
| Langue d'un texte anglais | affichée « inconnue » | ❌ défaut de la détection |
| Explication d'un texte positif | « aucun mot fortement positif » | ❌ incohérent avec les mots influents |
| Incertitude d'un même texte négatif | 1,74 % / 0,11 % (analyse simple) · 1,95 % / 0,28 % (onglet Intelligence) | ⚠️ valeurs différentes : estimation stochastique ? |

## 📸 Démonstration commentée

Les captures suivent le parcours d'un utilisateur : **accueil → saisie → résultats → comparaison → analyse avancée → intelligence → interprétation**. Chacune est expliquée : ce qu'on **observe**, ce que ça **signifie**, et ce qu'il **reste à corriger**.

Le dashboard compte **6 onglets** :

| Onglet | Rôle |
|--------|------|
| 🔍 **Analyse simple** | Saisie d'une critique et prédiction immédiate des deux modèles |
| 📊 **Mode batch** | Analyse de plusieurs critiques à la suite |
| 🔬 **Analyse avancée** | Mots les plus influents, nuage de mots, analyse phrase par phrase |
| 🧠 **Intelligence** | Langue, incertitude, détection de sarcasme, suggestions d'amélioration, test A/B |
| 📋 **Interprétation** | Explication en langage naturel de la prédiction |
| 📜 **Historique & Tests** | Suivi des analyses effectuées |

> Les onglets « Mode batch » et « Historique & Tests » ne sont pas illustrés par les captures ci-dessous.

### Étape 1 · Page d'accueil

<p align="center">
  <img src="images/dashboard-accueil.png" alt="Page d'accueil du dashboard" width="90%">
</p>

| | |
|---|---|
| 👁️ **Observation** | À gauche, la barre latérale résume le projet : modèles comparés (**RNN**, réseau récurrent simple, et **LSTM**, réseau à mémoire longue), dataset (IMDb, 50 000 critiques), performances sur le jeu de test (RNN 73,24 %, LSTM 84,30 %) et un tableau d'évolution de l'accuracy par epoch. Au centre, les six onglets, un sélecteur d'exemples (« Personnalisé »), une zone de saisie avec compteur de mots et le bouton rouge **« Analyser le sentiment »**. À droite, les statistiques du pipeline : vocabulaire de **20 000 mots**, longueur maximale de **200 mots**, classes Positif / Négatif, seuil de **0,50**. |
| 🧠 **Interprétation** | Tout le contexte est visible avant de tester. Le tableau par epoch montre un LSTM devant à chaque étape (+6,92, +10,99 puis +8,54 points). Mais les valeurs de l'epoch 10 (86,50 % et 95,04 %) **dépassent** l'accuracy mesurée sur le test (73,24 % et 84,30 %) de **13,26 et 10,74 points**. Si ce sont des accuracy d'entraînement, cela indique un **début de sur-apprentissage**, plus marqué pour le RNN (voir l'analyse critique). |
| 🎓 **Compétence** | Conception d'une interface pédagogique qui expose le contexte et les métriques |

### Étape 2 · Saisie d'une critique négative

<p align="center">
  <img src="images/texte%20n%C3%A9gatif.png" alt="Saisie d'une critique négative" width="90%">
</p>

| | |
|---|---|
| 👁️ **Observation** | Une critique négative est saisie : *« This movie was terrible. The plot was boring, the acting was poor, and the characters were uninteresting. I regretted watching it and would not recommend it. »* (**26 mots**). Un bandeau jaune affiche : *« Langue détectée : INCONNUE. Le modèle est optimisé pour l'anglais. »* Les onglets portent ici d'anciens noms (« Batch de modes », « Renseignement »), ce qui montre une version antérieure de l'interface. |
| 🧠 **Interprétation** | Le texte est pourtant **clairement en anglais** : l'avertissement est donc un **faux positif**. L'idée est bonne (prévenir l'utilisateur d'un texte hors du domaine d'entraînement), mais la détection de langue ne fonctionne pas sur cette entrée et doit être corrigée. |
| ⚠️ **À corriger** | Fiabiliser la détection de langue, et ne pas afficher d'avertissement quand elle n'est pas sûre |

### Étape 3 · Résultat d'une critique positive

<p align="center">
  <img src="images/resultat-positif.png" alt="Résultat d'une critique positive" width="90%">
</p>

| | |
|---|---|
| 👁️ **Observation** | Pour la critique *« This movie was absolutely fantastic. The acting was excellent, … would highly recommend it to everyone. »* (**31 mots**), les deux modèles prédisent **POSITIF** : **RNN 94,46 %** (incertitude 0,84 %) et **LSTM 99,87 %** (incertitude 0,06 %). Un bandeau vert annonce une **confiance combinée de 97,2 %**. Le bandeau jaune de langue affiche ici « UNKNOWN ». |
| 🧠 **Interprétation** | Les deux modèles s'accordent, mais le LSTM est **plus tranché** et son incertitude est environ **14 fois plus faible** que celle du RNN. La confiance combinée est la **moyenne des deux probabilités positives** (vérifié : 97,165 %). L'avertissement de langue est de nouveau un faux positif, et il apparaît en anglais (« UNKNOWN ») ici et en français (« INCONNUE ») à l'étape 2. |
| 🎓 **Compétence** | Comparaison de modèles sur un même texte, avec quantification de l'incertitude |

### Étape 4 · Résultat d'une critique négative

<p align="center">
  <img src="images/resultat-negatif.png" alt="Résultat d'une critique négative" width="90%">
</p>

| | |
|---|---|
| 👁️ **Observation** | Les deux modèles prédisent **NÉGATIF** : le RNN attribue **6,29 %** de probabilité positive (incertitude 1,74 %) et le LSTM **0,25 %** (incertitude 0,11 %). Un bandeau rouge affiche pourtant **« ❌ Confiance combinée faible : 3,3 % »**. |
| 🧠 **Interprétation** | Les deux classes sont traitées de façon symétrique, et le LSTM est encore le plus tranché. Mais le bandeau est **trompeur** : « 3,3 % » est la probabilité *positive* moyenne, alors que les modèles sont très sûrs d'un avis négatif. La confiance dans la classe prédite est en réalité d'environ **96,7 %** (RNN 93,7 %, LSTM 99,75 %). |
| ⚠️ **À corriger** | Calculer la confiance sur la classe prédite : `max(p, 1 − p)` |

### Étape 5 · Comparaison visuelle RNN vs LSTM

<table>
  <tr>
    <td width="50%" valign="top">
      <b>Cas positif</b><br><br>
      <img src="images/comparaison-modeles.png" alt="Comparaison RNN vs LSTM, cas positif" width="100%"><br><br>
      RNN <b>94,5 %</b> et LSTM environ <b>99,9 %</b>, avec barres d'incertitude et ligne de seuil à 0,50. Les deux modèles sont du bon côté du seuil, le LSTM plus loin. <i>Défaut visible : l'étiquette du LSTM chevauche le titre du graphique.</i>
    </td>
    <td width="50%" valign="top">
      <b>Cas négatif</b><br><br>
      <img src="images/comparaison1.png" alt="Comparaison RNN vs LSTM, cas négatif" width="100%"><br><br>
      RNN <b>6,3 %</b> et LSTM <b>0,2 %</b>, très en dessous du seuil. Le LSTM est de nouveau le plus extrême, et le RNN garde une marge d'incertitude plus visible.
    </td>
  </tr>
</table>

| | |
|---|---|
| 🧠 **Interprétation** | Ces deux graphiques montrent le même phénomène dans les deux sens : le LSTM est **plus décisif**, et les barres d'incertitude sont plus fines. La comparaison porte sur un **exemple concret** et pas seulement sur une moyenne de test, ce qui rend l'écart de qualité immédiatement lisible. |
| ⚠️ **À corriger** | Étendre l'axe vertical à 1,1 pour que l'étiquette du LSTM ne chevauche plus le titre |

### Étape 6 · Analyse avancée

#### 6.1 · Mots les plus influents

<p align="center">
  <img src="images/mots-influents.png" alt="Mots les plus influents" width="90%">
</p>

| | |
|---|---|
| 👁️ **Observation** | Pour la critique positive, les mots sont classés par **impact** sur la prédiction : *this* (0,16 %), *excellent* (0,07 %), *fantastic* (0,04 %), *the* (0,04 %), *acting* (0,02 %), *the* (0,02 %), *story*, *enjoyed*, *recommend* et *visuals* (0,02 % chacun). |
| 🧠 **Interprétation** | Les mots porteurs de sentiment (*excellent*, *fantastic*, *enjoyed*, *recommend*) figurent bien dans la liste. Les impacts sont **minuscules** parce que le modèle est déjà saturé à 99,9 % : retirer un mot change à peine la probabilité. On remarque que **chaque occurrence** d'un mot est évaluée séparément (*the* apparaît deux fois). |
| ⚠️ **À corriger** | Un mot neutre (*this*) arrive en tête, et des mots vides (*the*) sont présents : l'explication gagnerait à filtrer les *stop words* et à mesurer l'impact en logit plutôt qu'en probabilité saturée |

#### 6.2 · Nuage de mots

<p align="center">
  <img src="images/nuage-mots.png" alt="Nuage de mots" width="85%">
</p>

| | |
|---|---|
| 👁️ **Observation** | Le nuage met en avant *fantastic*, *absolutely*, *movie*, *excellent*, *acting* et *story*, puis *engaging*, *visuals*, *stunning*, *highly*, *recommend*, *enjoyed*, *everyone*, *every* et *minute*. Aucun mot vide (*the*, *this*, *was*) n'apparaît. |
| 🧠 **Interprétation** | Le champ lexical est massivement positif : le nuage donne une **lecture immédiate** du vocabulaire, même pour un utilisateur non technique. Mais le mot neutre *movie* est parmi les plus grands : la taille ne mesure donc **pas la polarité**, et le nuage **décrit** le texte sans **expliquer** la prédiction. Il est aussi filtré différemment de la liste d'impact, qui contient des mots vides. |

#### 6.3 · Analyse phrase par phrase

<table>
  <tr>
    <td width="50%" valign="top">
      <b>Critique positive</b><br><br>
      <img src="images/analyse-phrases.png" alt="Sentiment par phrase, critique positive" width="100%"><br><br>
      Probabilités positives d'environ <b>0,68</b>, <b>0,99</b> et <b>0,98</b>. Les trois phrases dépassent le seuil de 0,50.
    </td>
    <td width="50%" valign="top">
      <b>Critique négative</b><br><br>
      <img src="images/Analysez%20les%20phrases.png" alt="Sentiment par phrase, critique négative" width="100%"><br><br>
      Probabilités positives d'environ <b>0,015</b>, proche de <b>0</b> et <b>0,08</b>. Les trois phrases sont très en dessous du seuil.
    </td>
  </tr>
</table>

| | |
|---|---|
| 🧠 **Interprétation** | Cette granularité est utile pour les textes **mitigés**, où le sentiment change au fil de la critique. Ici, toutes les phrases vont dans le même sens. **Observation intéressante :** la phrase courte *« This movie was terrible. »* est classée très négative (≈ 0,015), alors que la phrase courte *« This movie was absolutely fantastic. »* n'atteint que ≈ 0,68. Le modèle semble donc **moins tranché sur les courtes phrases positives**. L'hypothèse « phrase courte, peu de contexte » ne suffit pas à l'expliquer : à investiguer (effet du padding, asymétrie du jeu d'entraînement). |
| ⚠️ **À corriger** | Les deux graphiques graduent l'axe des phrases en décimales (0,5 / 1,0 / 1,5…) : utiliser des graduations entières 1, 2, 3 |

### Étape 7 · Onglet Intelligence

<p align="center">
  <img src="images/Renseignement.png" alt="Onglet Intelligence" width="90%">
</p>

| | |
|---|---|
| 👁️ **Observation** | Pour la critique négative, l'onglet regroupe quatre modules : **Détection de langue** (« Non détectée »), **Incertitude de prédiction** (RNN 1,95 %, LSTM 0,28 %), **Détection de sarcasme** (« Sarcasme faible : 0 % ») et **Suggestions d'amélioration** (remplacer *boring* et *terrible* par des termes plus positifs, ajouter des adjectifs comme *amazing* ou *excellent*). Une section **« Test A/B – RNN vs LSTM »** commence en bas de la capture. |
| 🧠 **Interprétation** | L'application va **au-delà du verdict** : elle donne la fiabilité, le risque d'ironie (qui piège souvent les modèles de sentiments) et des conseils. L'incertitude du LSTM est environ **7 fois plus faible** que celle du RNN. Le sarcasme à 0 % est plausible pour un texte aussi littéral, mais la méthode n'est pas documentée (règles ou modèle ?), donc la valeur ne peut pas être validée. |
| ⚠️ **À corriger** | Langue encore « non détectée » sur un texte anglais ; suggestions redondantes (*boring* / *terrible*) avec des exemples français (« bon ») pour un texte anglais ; incertitudes différentes de celles de l'étape 4 pour le même texte (1,95 % / 0,28 % contre 1,74 % / 0,11 %) |

### Étape 8 · Interprétation de la prédiction

<p align="center">
  <img src="images/explication-prediction.png" alt="Explication de la prédiction" width="90%">
</p>

| | |
|---|---|
| 👁️ **Observation** | Après un clic sur « Interpréter », le dashboard affiche : sentiment prédit **POSITIF**, niveau de confiance **« très confiant (99,9 %) »**, puis la rubrique **« Facteurs déterminants »**, un graphique à barres des mots qui orientent la décision, et un **résumé** : *« Cette critique est POSITIVE avec une probabilité de 99,9 % »* et *« Prédiction fiable : le modèle est très confiant »*. |
| 🧠 **Interprétation** | C'est la partie **IA explicable** du projet : l'utilisateur voit pourquoi la décision est prise et peut juger si elle est crédible. C'est un critère important en pratique, par exemple en modération de contenu ou en service client. |
| ⚠️ **À corriger** | Le texte dit **« aucun mot fortement positif »** puis **« ces mots contribuent à orienter la critique vers un avis favorable »**, alors que la critique contient *fantastic* et *excellent* : l'explication se contredit. Le graphique est aussi très petit, avec ses valeurs rejetées loin à droite |

## ✅ Ce que les captures démontrent

| Capacité | Illustrée par |
|----------|---------------|
| Comparaison de deux modèles sur un même texte | Étapes 3, 4 et 5 |
| Prédiction symétrique, positif **et** négatif | Étapes 3 et 4 |
| Incertitude affichée pour chaque modèle | Étapes 3, 4 et 7 |
| Explication par les mots influents | Étapes 6.1 et 8 |
| Analyse à la granularité de la phrase | Étape 6.3 |
| Fonctions d'aide à la décision (langue, sarcasme, suggestions, A/B) | Étape 7 |
| Avertissement sur les limites du modèle | Étapes 2 et 3 (à fiabiliser) |
| **Esprit critique** : défauts identifiés et documentés | Analyse critique |

## 🔬 Analyse critique

Un projet d'IA ne se juge pas seulement à ses meilleurs chiffres. Voici les défauts observés sur les captures, leur cause probable et le correctif prévu.

| Constat | Où | Cause probable (hypothèse) | Correctif prévu |
|---------|-----|----------------------------|-----------------|
| **Détection de langue défaillante** : un texte anglais est « INCONNUE », « UNKNOWN » ou « Non détectée » | Étapes 2, 3 et 7 | Bibliothèque de détection absente ou inadaptée aux textes courts | Tester `langdetect`, `langid` ou fastText ; ne pas avertir si la détection est incertaine |
| **Confiance combinée trompeuse** : « ❌ faible 3,3 % » pour un avis négatif très sûr | Étape 4 | Moyenne des probabilités *positives* | Afficher `max(p, 1 − p)` |
| **Explication contradictoire** : « aucun mot fortement positif » puis « ces mots contribuent… » | Étape 8 | Texte généré à partir d'un seuil ou d'un lexique, sans lien avec la liste d'impact | Construire la phrase à partir des mots réellement affichés |
| **Mot neutre en tête des influents** (*this*), mots vides présents | Étape 6.1 | Mesure par retrait de mot, saturée à 99,9 % et sensible à la position | Filtrer les *stop words*, mesurer en logit |
| **Graphiques à finaliser** : étiquette qui chevauche le titre, graduations 0,5 / 1,5 sur l'axe des phrases, graphique d'explication minuscule | Étapes 5, 6.3 et 8 | Paramètres d'affichage matplotlib | `ylim(0, 1.1)`, `xticks` entiers, `figsize` et `bbox_inches="tight"` |
| **Incertitude différente pour un même texte** (1,74 % / 0,11 % puis 1,95 % / 0,28 %) | Étapes 4 et 7 | Estimation stochastique (par exemple dropout actif à l'inférence) | Fixer la graine, documenter la méthode et le nombre d'échantillons |
| **Écart entraînement / test** : 13,3 pts (RNN) et 10,7 pts (LSTM) à l'epoch 10, si le tableau est bien l'accuracy d'entraînement | Étape 1 | Sur-apprentissage | Dropout, régularisation L2, *early stopping*, courbes train / validation / test séparées |
| **Asymétrie sur les phrases courtes** : 0,015 pour la négative, 0,68 pour la positive | Étape 6.3 | Effet du padding ou déséquilibre d'entraînement | Tester sur un jeu de phrases courtes équilibré |
| **Détection de sarcasme non documentée** | Étape 7 | Méthode non précisée (règles ou modèle) | Décrire la méthode et la valider sur un jeu annoté |
| **Deux versions de l'interface** (« Batch de modes » et « Renseignement » contre « Mode batch » et « Intelligence » ; « INCONNUE » contre « UNKNOWN ») | Étapes 2 et 3 | Évolutions successives de `app.py` | Harmoniser les libellés et refaire les captures anciennes |
| **Dépôt à nettoyer** : fichier `Resultat` sans extension, dossier `timages` (faute de frappe), noms d'images avec espaces et accents | Dossier `images/` | Renommages successifs | Supprimer les doublons, renommer en minuscules sans accents |

> Ces défauts sont **assumés et documentés**. Le cœur du projet, la comparaison RNN / LSTM, reste solide, et l'identification de ces limites fait partie de la rigueur attendue d'un data scientist.

## 🚀 Installation

<details open>
<summary><b>📦 Étapes d'installation</b></summary>

**1. Cloner le dépôt**

```bash
git clone https://github.com/kabangesylvain-ui/nlp-rnn-lstm-sentiment-analysis.git
cd nlp-rnn-lstm-sentiment-analysis
```

**2. Créer un environnement virtuel**

```bash
python -m venv venv

# Windows (CMD / PowerShell)
venv\Scripts\activate

# Windows (Git Bash)
source venv/Scripts/activate

# macOS / Linux
source venv/bin/activate
```

**3. Installer les dépendances**

```bash
pip install -r requirements.txt
```

**4. Lancer le dashboard Streamlit**

```bash
streamlit run app.py
```

</details>

## 📁 Structure du projet

<details>
<summary><b>Afficher l'arborescence</b></summary>

```
nlp-rnn-lstm-sentiment-analysis/
├── app.py                # Dashboard Streamlit (6 onglets)
├── dataset.ipynb         # Préparation des données
├── evaluation.ipynb      # Évaluation et comparaison des modèles
├── requirements.txt      # Dépendances
├── images/               # Captures d'écran du dashboard
├── LICENSE               # Licence MIT
└── README.md
```

</details>

## 🔧 Stack technique

| Catégorie | Outils |
|-----------|--------|
| **Langage** | Python 3.10 |
| **Deep Learning** | PyTorch 2.0 (RNN et LSTM bidirectionnels) |
| **Données** | Hugging Face Datasets (IMDb) |
| **Application** | Streamlit 1.22 |
| **Visualisation** | matplotlib, WordCloud |
| **Expérimentation** | Jupyter Notebook |

## 🏆 Compétences démontrées

| Compétence | Dans ce projet |
|------------|----------------|
| **NLP de bout en bout** | Nettoyage, tokenisation, vocabulaire de 20 000 mots, padding à 200 tokens |
| **Deep Learning (PyTorch)** | RNN et LSTM bidirectionnels entraînés et comparés |
| **Évaluation rigoureuse** | Accuracy, F1-Score, temps d'inférence, courbe de convergence par epoch |
| **IA explicable (XAI)** | Mots influents, explication en langage naturel, analyse par phrase |
| **Quantification de l'incertitude** | Incertitude affichée pour chaque modèle |
| **Développement d'application** | Dashboard Streamlit multi-onglets prêt à l'emploi |
| **Esprit critique** | Contrôle de cohérence des chiffres, défauts identifiés et documentés |

## 🚧 Limites et perspectives

**Limites**

- Le modèle est entraîné sur de l'**anglais** uniquement : sa fiabilité sur d'autres langues n'est pas garantie, et la détection de langue actuelle ne permet pas encore de le signaler correctement.
- Un RNN et un LSTM de base restent loin des modèles pré-entraînés : 84,30 % est un bon résultat pour des réseaux entraînés de zéro, mais pas un état de l'art.
- L'écart entre les accuracy par epoch et l'accuracy de test suggère un **début de sur-apprentissage**.
- Les explications (mots influents) sont limitées par la **saturation** du modèle sur des textes très marqués.
- Le temps d'inférence est donné sans préciser le matériel ni la taille de l'échantillon mesuré.

**Perspectives**

- Corriger la détection de langue et la confiance combinée (`max(p, 1 − p)`)
- Régulariser l'entraînement (dropout, *early stopping*) et tracer les courbes train / validation / test
- Répéter l'entraînement avec plusieurs graines et rapporter moyenne et écart-type
- Comparer avec des modèles pré-entraînés (**BERT**, **DistilBERT**) pour viser plus de 90 % d'accuracy
- Remplacer l'explication par retrait de mot par une méthode plus robuste (gradients intégrés, SHAP)
- Étendre à d'autres langues avec un modèle multilingue
- Conteneuriser et déployer le dashboard (Docker, Streamlit Community Cloud)

## 📄 Licence

Ce projet est distribué sous licence **MIT**. Voir le fichier [LICENSE](LICENSE).

---

<div align="center">

### 👤 Auteur

**Sylvain Kabange Mbuya**
*Data Scientist · AI Engineer · Développeur Full Stack*

Étudiant en Master 2 Big Data & Data Science Engineering, Horizon School of Digital Technologies (Tunisie)

Spécialisé en **RAG / LLM (LangChain, FAISS, fine-tuning Mistral 7B)**, **NLP et Deep Learning (PyTorch)** et **MLOps (Docker, MLflow, FastAPI)**.

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Sylvain_Kabange_Mbuya-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://linkedin.com/in/kabange-mbuya-sylvain-a662983b2)
[![Portfolio](https://img.shields.io/badge/Portfolio-kabangesylvain--ui.github.io-181717?style=for-the-badge&logo=githubpages&logoColor=white)](https://kabangesylvain-ui.github.io/portfolio)
[![Email](https://img.shields.io/badge/Email-kabangembuya99@gmail.com-D14836?style=for-the-badge&logo=gmail&logoColor=white)](mailto:kabangembuya99@gmail.com)

📍 Sousse, Tunisie · 🎓 À la recherche d'un **stage PFE 2027**

⭐ *Si ce projet vous plaît, n'hésitez pas à lui donner une étoile.*

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:f5af19,100:f12711&height=100&section=footer" alt="" width="100%">

</div>
