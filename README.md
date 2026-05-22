# Mini GPT from scratch

![Training loss](data/loss_gpt.png)

<p align="center">
  <img src="https://img.shields.io/badge/LLM-111827?style=for-the-badge" alt="LLM">
  <img src="https://img.shields.io/badge/GPT-0F766E?style=for-the-badge" alt="GPT">
  <img src="https://img.shields.io/badge/Transformer-2563EB?style=for-the-badge" alt="Transformer">
  <img src="https://img.shields.io/badge/Causal_Attention-7C3AED?style=for-the-badge" alt="Causal Attention">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white&style=for-the-badge" alt="PyTorch">
  <img src="https://img.shields.io/badge/NLP-0891B2?style=for-the-badge" alt="NLP">
  <img src="https://img.shields.io/badge/Next--token_Prediction-4B5563?style=for-the-badge" alt="Next-token Prediction">
  <img src="https://img.shields.io/badge/Synthetic_Data-65A30D?style=for-the-badge" alt="Synthetic Data">
</p>

Ce projet construit un petit modèle de langage de type GPT depuis les bases.
L'objectif n'est pas de créer un chatbot généraliste, mais de comprendre toute la chaîne:
texte brut, nettoyage, tokenisation, séquences, batches, embeddings, attention causale,
blocs Transformer, entraînement, évaluation et génération.

Le projet reste volontairement compact pour être lisible et manipulable, tout en allant
plus loin qu'un exemple minimal: il contient un dataset synthétique séparé en train/validation,
un baseline bigramme, plusieurs configurations GPT et un modèle final sauvegardé.

## Structure du projet

```text
.
├── README.md
├── llm_notebook.ipynb
├── config.yml
├── data/
│   ├── train_dataset.txt
│   ├── val_dataset.txt
│   └── loss_gpt.png
└── models/
    └── gpt_final.pth          # local checkpoint, non versionné
```

## Goal

Construire et entraîner un mini modèle autorégressif qui prédit le prochain token à partir
des tokens précédents.

Le notebook couvre les étapes principales:

```text
text -> tokens -> sequences -> batches -> model -> logits -> loss -> gradients -> evaluation -> generation
```

## Why this project

Ce projet sert à comprendre concrètement ce qui se passe dans un modèle de langage:

- comment un texte devient une suite d'identifiants numériques;
- pourquoi les entrées `x` et les cibles `y` sont décalées d'un token;
- comment l'attention causale empêche le modèle de regarder le futur;
- comment la loss mesure la qualité de prédiction du prochain token;
- comment comparer un baseline simple et un modèle Transformer;
- quelles limites restent présentes avec un petit corpus et un petit modèle.

## Méthodologie et données synthétiques

Le dataset est synthétique et original. Il mélange des dialogues, petits récits,
procédures, reformulations, messages pratiques, résumés et exemples de raisonnement simple.
Il est conçu pour être assez varié pour apprendre des motifs de langage, mais assez léger
pour rester exploitable dans un projet d'apprentissage.

| Fichier | Rôle | Taille approx. | Mots approx. |
|---|---:|---:|---:|
| `data/train_dataset.txt` | Entraînement | 787 500 caractères | 125 475 |
| `data/val_dataset.txt` | Validation | 95 949 caractères | 15 286 |

Le notebook teste deux approches de tokenisation:

| Tokenisation | Vocabulaire | Longueur train encodée | Longueur validation encodée |
|---|---:|---:|---:|
| Character-level | 66 tokens | 683 753 | 83 154 |
| BPE avec `tiktoken` | 50 257 tokens | 210 527 | 25 565 |

## Modèles

| Modèle | Idée | Configuration principale |
|---|---|---|
| Bigram | Baseline simple qui prédit avec peu de contexte | `block_size=32`, `batch_size=32` |
| GPT | Mini Transformer character-level | `n_embd=128`, `n_layer=4`, `n_head=4` |
| GPT high | Version plus large character-level | `n_embd=256`, `n_layer=8`, `n_head=8` |
| LLM final | Version BPE chargée depuis checkpoint | `n_embd=512`, `n_layer=12`, `n_head=8` |

## Results

Résultats observés dans le notebook.

| Modèle | Perplexity | Next-token accuracy | Commentaire |
|---|---:|---:|---|
| Bigram | 9.51 | 0.2917 | Baseline faible mais utile pour comparer |
| GPT | 1.32 | 0.9040 | Améliore fortement la prédiction locale |
| LLM final | 1.25 | 0.9300 | Meilleur score observé dans le notebook |

Comparaison directe:

| Comparaison | Gain observé |
|---|---:|
| Perplexity GPT vs Bigram | 7.21x meilleure |
| Accuracy GPT vs Bigram | 3.10x meilleure |

Exemple de génération observée:

```text
Prompt: Bonjour, je vous écris pour refuser car
Generated response: Bonjour, je vous écris pour refuser careation, vérification et correction.
```

La génération montre que le modèle apprend des motifs locaux et le style du corpus,
mais elle reste imparfaite. Les résultats ne doivent pas être interprétés comme une preuve
de raisonnement général.

## How to run

Créer un environnement Python:

```bash
python -m venv .venv
```

Activer l'environnement:

```bash
.venv\Scripts\activate
```

Installer les dépendances principales:

```bash
pip install torch matplotlib tqdm tiktoken notebook
```

Ouvrir le notebook:

```bash
jupyter notebook llm_notebook.ipynb
```

Exécuter les cellules dans l'ordre. Le notebook contient l'implémentation complète:
chargement des données, nettoyage, tokenisation, dataset, batches, baseline bigramme,
architecture Transformer, entraînement, évaluation et génération.

## Notes

- `models/gpt_final.pth` est un checkpoint local sauvegardé du modèle final. Il n'est pas versionné car il dépasse la limite GitHub de 100 MB.
- `data/loss_gpt.png` contient la courbe de loss utilisée en haut du README.
- `config.yml` est présent mais vide pour le moment.
- Le projet est pédagogique: il privilégie la compréhension du pipeline plutôt que la performance.
- Un petit modèle entraîné sur un corpus compact peut reproduire un style, mais ne remplace pas un LLM généraliste.
