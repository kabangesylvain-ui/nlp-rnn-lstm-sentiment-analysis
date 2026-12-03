<div align="center">

# 🧠 NLP · RNN vs LSTM pour la classification de sentiments
### Comparaison de deux réseaux récurrents sur 50 000 critiques IMDb, avec un dashboard Streamlit interactif et explicable

[![Python](https://img.shields.io/badge/Python-3.10-blue?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0-red?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Hugging Face](https://img.shields.io/badge/Hugging_Face-Datasets-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.22-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](LICENSE)

</div>

---

## 🎯 En bref

Ce projet répond à une question simple : **un LSTM apporte-t-il vraiment un gain par rapport à un RNN classique pour comprendre le sentiment d'un texte ?**

Il va de la donnée brute jusqu'à une **application web interactive** : nettoyage, tokenisation, entraînement de deux modèles, évaluation, puis déploiement d'un dashboard qui compare les modèles, mesure leur incertitude et **explique leurs prédictions**.

### 🏅 Résultats clés

| | RNN bidirectionnel | **LSTM bidirectionnel** |
|---|---|---|
| **Accuracy (test)** | 73,24 % | **84,30 %** |
| **F1-Score** | 0,7337 | **0,8393** |

Le LSTM gagne **+11,06 points d'accuracy** sur le jeu de test.

<p align="center">
  <img src="images/dashboard-accueil.png" alt="Dashboard Streamlit - page d'accueil" width="90%">
</p>

---

## 📑 Sommaire

1. [Description](#-description)
2. [Objectifs](#-objectifs)
3. [Résultats](#-résultats)
4. [Structure du projet](#-structure-du-projet)
5. [Dashboard Streamlit](#-dashboard-streamlit)
6. [Compétences démontrées](#-compétences-démontrées)
7. [Limites et pistes d'amélioration](#-limites-et-pistes-damélioration)
8. [Installation](#-installation)
9. [Stack technique](#️-stack-technique)
10. [Licence](#-licence)
11. [Auteur](#-auteur)

---

## 📌 Description

Ce projet compare deux architectures de réseaux de neurones récurrents sur une tâche de classification de sentiments binaire (positif / négatif) à partir des critiques de films **IMDb**.

| **Élément** | **Détail** |
|-------------|------------|
| **Tâche** | Classification de sentiments (Sentiment Analysis) |
| **Modèles** | RNN bidirectionnel vs LSTM bidirectionnel |
| **Dataset** | IMDb Reviews (HuggingFace), 50 000 critiques |
| **Vocabulaire** | 20 000 mots |
| **Padding** | 200 tokens |
| **Seuil de décision** | 0,50 |

---

## 🎯 Objectifs

- Construire un pipeline NLP complet (nettoyage → tokenisation → padding)
- Entraîner deux modèles (RNN et LSTM) sur 10 epochs
- Évaluer et comparer leurs performances
- Déployer une application de démonstration interactive avec Streamlit

---

## 📊 Résultats

| **Modèle** | **Accuracy** | **F1-Score** | **Temps d'inférence** |
|------------|--------------|--------------|-----------------------|
| **RNN** | 73.24% | 0.7337 | 73 s |
| **LSTM** | **84.30%** | **0.8393** | 161 s |

> ✅ **Conclusion** : le LSTM surpasse le RNN de **+11,06 points d'accuracy**, ce qui confirme sa supériorité pour la gestion des dépendances longues (problème du *vanishing gradient*).

**Lecture des résultats :**
- **Qualité contre coût :** le LSTM est environ **2,2 fois plus lent** en inférence (161 s contre 73 s), pour un gain de 11 points d'accuracy. Le compromis est favorable quand la précision prime sur la vitesse.
- **Cohérence des métriques :** l'accuracy et le F1-Score sont très proches pour chaque modèle, donc les erreurs sont **équilibrées** entre critiques positives et négatives.
- **Convergence :** le dashboard affiche l'évolution par epoch. Le LSTM démarre plus haut et progresse plus vite que le RNN (epoch 1 : 64,20 % contre 57,28 % ; epoch 5 : 86,56 % contre 75,57 %).

---

## 📁 Structure du projet

```
nlp-rnn-lstm-sentiment-analysis/
├── app.py                # Dashboard Streamlit
├── requirements.txt      # Dépendances
├── images/               # Captures d'écran du dashboard
├── LICENSE               # Licence MIT
└── README.md
```

---

## 📸 Dashboard Streamlit

Le dashboard permet de tester les deux modèles en direct sur n'importe quelle critique en anglais. Il comporte **6 onglets** :

| Onglet | Rôle |
|---|---|
| 🔍 **Analyse simple** | Saisie d'une critique et prédiction immédiate des deux modèles |
| 📊 **Mode batch** | Analyse de plusieurs critiques à la suite |
| 🔬 **Analyse avancée** | Mots les plus influents, nuage de mots, analyse phrase par phrase |
| 🧠 **Intelligence** | Indicateurs de confiance et d'incertitude |
| 📋 **Interprétation** | Explication en langage naturel de la prédiction |
| 📜 **Historique & Tests** | Suivi des analyses effectuées |

### 1. Page d'accueil

![Page d'accueil](images/dashboard-accueil.png)

**Description :** à gauche, la barre latérale résume le projet : modèles comparés (RNN et LSTM), dataset (IMDb, 50 000 critiques), performances sur le jeu de test (RNN 73,24 %, LSTM 84,30 %) et tableau d'évolution de l'accuracy par epoch. Au centre, la zone de saisie permet de coller une critique ou de choisir un exemple prédéfini. À droite, les statistiques du pipeline : vocabulaire de 20 000 mots, longueur maximale de 200 mots, classes positif / négatif, seuil de 0,50.

**Interprétation :** la page d'accueil donne tout le contexte avant de tester. Le tableau par epoch montre que le LSTM apprend plus vite que le RNN (epoch 10 : 95,04 % contre 86,50 %). Ces valeurs dépassent l'accuracy mesurée sur le jeu de test (84,30 % et 73,24 %), ce qui suggère qu'elles correspondent à l'**accuracy d'entraînement** et qu'il existe un **début de sur-apprentissage**, discuté dans la section [Limites](#-limites-et-pistes-damélioration).

### 2. Comparaison RNN vs LSTM

![Comparaison RNN vs LSTM](images/comparaison-modeles.png)

**Description :** diagramme à barres comparant la probabilité de sentiment positif prédite par chaque modèle sur une même critique, avec des **barres d'incertitude** et une ligne en pointillé pour le **seuil de 0,50**. Ici, le RNN donne environ 94,5 % et le LSTM environ 99,9 %.

**Interprétation :** les deux modèles s'accordent sur la classe (positif), mais le LSTM est **plus confiant** et son incertitude est plus faible. Au-delà du seuil de 0,50, la prédiction bascule en positif. Cette vue montre la supériorité du LSTM sur un exemple concret, pas seulement sur une moyenne de test.

### 3. Résultat positif

![Résultat positif](images/resultat-positif.png)

**Description :** pour une critique positive de 20 mots, le dashboard affiche le sentiment prédit par chaque modèle : **RNN 94,46 %** (incertitude 0,84 %) et **LSTM 99,87 %** (incertitude 0,06 %). Un bandeau indique une confiance combinée de **97,2 %**. Un avertissement précise que la langue détectée est inconnue et que le modèle est optimisé pour l'anglais.

**Interprétation :** les deux modèles prédisent POSITIF avec une très faible incertitude, ce qui rend la prédiction **fiable**. L'avertissement sur la langue montre que le dashboard prévoit les **limites du modèle** (entraîné sur de l'anglais uniquement) au lieu de les cacher à l'utilisateur.

### 4. Résultat négatif

![Résultat négatif](images/resultat-negatif.png)

**Description :** pour une critique négative, les deux modèles prédisent **NÉGATIF** : le RNN attribue 6,29 % de probabilité positive (incertitude 1,74 %) et le LSTM 0,25 % (incertitude 0,11 %). Le bandeau de confiance combinée affiche 3,3 %, ce qui correspond à la probabilité positive moyenne des deux modèles.

**Interprétation :** les deux modèles détectent correctement le sentiment négatif, et le LSTM est de nouveau le plus tranché (0,25 % contre 6,29 %). L'application gère donc **les deux classes** de façon symétrique. L'indicateur de confiance combinée est calculé à partir de la probabilité positive, donc il apparaît « faible » ici alors que les modèles sont très sûrs d'un avis négatif. Cela fait partie des pistes d'amélioration.

### 5. Explication de la prédiction

![Explication de la prédiction](images/explication-prediction.png)

**Description :** après un clic sur « Interpréter », le dashboard génère une explication en langage naturel : sentiment prédit (POSITIF), niveau de confiance (très confiant, 99,9 %), facteurs déterminants et graphique à barres des mots qui orientent la décision. Un **résumé** final conclut : « Cette critique est POSITIVE avec une probabilité de 99,9 % » et « Prédiction fiable : le modèle est très confiant ».

**Interprétation :** c'est la partie **IA explicable** du projet. Un modèle de deep learning est souvent une boîte noire, et ici l'utilisateur voit pourquoi la décision est prise et peut juger si elle est crédible. C'est un critère important en pratique, par exemple en modération de contenu ou en service client.

### 6. Mots les plus influents

![Mots les plus influents](images/mots-influents.png)

**Description :** pour la critique « This movie was absolutely fantastic. The acting was excellent, the story was engaging, and the visuals were stunning… », l'onglet *Analyse avancée* classe les mots par **impact** sur la prédiction : *this* (0,16 %), *excellent* (0,07 %), *fantastic* (0,04 %), *the* (0,04 %), puis *acting*, *story*, *enjoyed*, *recommend* et *visuals* (0,02 % chacun).

**Interprétation :** les mots porteurs de sentiment (*excellent*, *fantastic*, *enjoyed*, *recommend*) figurent bien parmi les plus influents, ce qui est cohérent avec la prédiction positive. Les impacts sont faibles en valeur absolue parce que le modèle est déjà **saturé à 99,9 %** : retirer un seul mot change peu la probabilité. La présence de mots vides comme *this* et *the* montre qu'un filtrage des *stop words* améliorerait la lisibilité de l'explication.

### 7. Nuage de mots

![Nuage de mots](images/nuage-mots.png)

**Description :** nuage de mots de la critique analysée. La taille d'un mot reflète son poids : *fantastic*, *absolutely*, *movie*, *excellent*, *acting* et *story* dominent, suivis de *engaging*, *visuals*, *stunning*, *highly*, *recommend* et *enjoyed*.

**Interprétation :** le nuage donne une **lecture visuelle immédiate** du vocabulaire. Le champ lexical est massivement positif (*fantastic*, *excellent*, *stunning*, *recommend*), ce qui confirme et rend lisible le verdict du modèle, même pour un utilisateur non technique.

### 8. Analyse par phrases

![Analyse par phrases](images/analyse-phrases.png)

**Description :** graphique de l'**évolution du sentiment phrase par phrase**. Pour cette critique de trois phrases, la première obtient une probabilité positive d'environ 0,68, et les deux suivantes environ 0,99. Une ligne rouge marque le seuil de 0,50.

**Interprétation :** les trois phrases sont au-dessus du seuil, donc la critique est positive de bout en bout. La première est la moins tranchée, probablement parce qu'elle est **courte** et contient moins de contexte, alors que les phrases plus longues et plus détaillées sont classées avec plus de certitude. Cette granularité est utile pour les textes **mitigés**, où le sentiment change au fil de la critique.

---

## 💼 Compétences démontrées

| Compétence | Dans ce projet |
|---|---|
| **NLP de bout en bout** | Nettoyage, tokenisation, vocabulaire de 20 000 mots, padding à 200 tokens |
| **Deep Learning (PyTorch)** | RNN et LSTM bidirectionnels entraînés et comparés |
| **Évaluation rigoureuse** | Accuracy, F1-Score, temps d'inférence, courbe de convergence par epoch |
| **IA explicable (XAI)** | Mots influents, explication en langage naturel, analyse par phrases |
| **Quantification de l'incertitude** | Incertitude affichée pour chaque modèle |
| **Développement d'application** | Dashboard Streamlit multi-onglets prêt à l'emploi |
| **Esprit critique** | Avertissement sur la langue, limites identifiées et pistes d'amélioration |

---

## 🔬 Limites et pistes d'amélioration

| Constat | Piste |
|---|---|
| **Écart entre l'entraînement et le test** : les accuracies par epoch (86,50 % et 95,04 %) dépassent l'accuracy test (73,24 % et 84,30 %) | Dropout, régularisation L2, *early stopping*, validation croisée |
| **Modèle limité à l'anglais** | Détection de langue plus robuste, modèles multilingues |
| **Confiance combinée calculée sur la probabilité positive** : elle apparaît faible pour un avis négatif très sûr | Afficher la confiance relative à la classe prédite : `max(p, 1 - p)` |
| **Mots vides (*the*, *this*) parmi les plus influents** | Filtrer les *stop words* dans l'explication |
| **RNN / LSTM de base** | Comparer avec des modèles pré-entraînés (BERT, DistilBERT) pour viser plus de 90 % d'accuracy |

---

## 🔧 Installation

```bash
# Cloner le dépôt
git clone https://github.com/kabangesylvain-ui/nlp-rnn-lstm-sentiment-analysis.git
cd nlp-rnn-lstm-sentiment-analysis

# Créer un environnement virtuel
python -m venv venv
source venv/bin/activate  # Sur Windows : venv\Scripts\activate

# Installer les dépendances
pip install -r requirements.txt

# Lancer le dashboard Streamlit
streamlit run app.py
```

---

## 🛠️ Stack technique

| Catégorie | Outils |
|---|---|
| Langage | Python 3.10 |
| Deep Learning | PyTorch 2.0 |
| Données | Hugging Face Datasets (IMDb) |
| Application | Streamlit 1.22 |
| Visualisation | matplotlib, WordCloud |

---

## 📄 Licence

Ce projet est distribué sous licence **MIT**. Voir le fichier [LICENSE](LICENSE).

---

## 👤 Auteur

**Sylvain KABANGE MBUYA**
*Data Scientist · AI Engineer · Développeur Full Stack*
Étudiant en Master 2 Big Data & Data Science Engineering, Horizon School of Digital Technologies (Tunisie)

Spécialisé en **RAG / LLM (LangChain, FAISS, fine-tuning Mistral 7B)**, **NLP et Deep Learning (PyTorch)** et **MLOps (Docker, MLflow, FastAPI)**.

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Sylvain_KABANGE_MBUYA-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://linkedin.com/in/kabange-mbuya-sylvain-a662983b2)
[![Portfolio](https://img.shields.io/badge/Portfolio-kabangesylvain--ui.github.io-181717?style=for-the-badge&logo=githubpages&logoColor=white)](https://kabangesylvain-ui.github.io/portfolio)
[![Email](https://img.shields.io/badge/Email-kabangembuya99@gmail.com-D14836?style=for-the-badge&logo=gmail&logoColor=white)](mailto:kabangembuya99@gmail.com)

📍 Sousse, Tunisie · 🎓 À la recherche d'un **stage PFE 2027**

---

<div align="center">

⭐ *Si ce projet vous plaît, n'hésitez pas à lui donner une étoile.*

</div>
