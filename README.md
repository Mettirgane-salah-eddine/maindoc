# MaintiDoc

Assistant documentaire pour techniciens de maintenance. Il répond à des
questions à partir d'un PDF technique (texte, tableaux, images), avec des
références vérifiables : page, section, extrait, image.

Ce dépôt couvre les **quatre étapes** du sujet : ingestion et RAG multimodal
(étape 1), fine-tuning (étape 2), orchestration agentique et MCP (étape 3),
clients web/bots, sécurité et déploiement (étape 4).

## Captures d'écran

Interface Streamlit avec la pile Docker démarrée (`maindoc-app-1`,
`maindoc-mcp-1`, `maindoc-db`).

### Réponse sourcée (RAG direct)

![Réponse avec références de page et sources vérifiables](docs/screenshots/01-reponse-sourcee.jpg)

La réponse cite la page (`[p.3]`) et la section « Sources vérifiables »
liste les passages utilisés.

### Mode agent et outils

![Trace des outils de l'agent](docs/screenshots/02-outils-agent.jpg)

L'agent appelle `analyser_photo`, `historique_interventions` (MCP),
`chercher_image` et `preparer_ticket`.

### Ticket préparé, en attente

![Ticket en attente de validation humaine](docs/screenshots/03-ticket-en-attente.jpg)

Le serveur MCP prépare un brouillon ; l'approbation reste réservée à une
personne.

### Ticket approuvé

![Ticket approuvé avec le nom de la personne](docs/screenshots/04-ticket-approuve.jpg)

Après saisie du nom, le ticket passe à `approuve` ; la décision est
nominative.

## Ce qui est en place

- analyse du PDF avec **LlamaIndex** (`PyMuPDFReader`) et extraction du
  texte, des tableaux (Markdown) et des images ;
- découpage par page et par section, sans jamais mélanger deux pages ;
- embeddings open source (`BAAI/bge-m3`) stockés dans **PostgreSQL + pgvector** ;
- descriptions d'images hors ligne via un modèle de vision Ollama ;
- **embeddings CLIP** (`openai/clip-vit-base-patch32`) pour retrouver une image
  à partir d'une phrase ou d'une photo, avec filtrage par document ;
- recherche de passages en ligne de commande, pour vérifier l'index ;
- génération de réponse sourcée par Qwen avec références `[p.N]` ;
- recherche **hybride** BM25 + vecteurs (fusion RRF) ;
- agent LangChain qui choisit ses outils : `chercher_texte`,
  `chercher_image`, `images_similaires` (CLIP), `lire_page`, et les outils MCP ;
- envoi d'une **photo** dans l'interface : description par le modèle de vision,
  recherche CLIP puis réponse sourcée et historique via MCP ;
- serveur MCP exposant l'historique des interventions et la préparation
  de ticket (brouillon uniquement) ;
- approbation et rejet réservés à une personne, depuis l'interface ;
- interface Streamlit avec sources, trace des outils et gestion des tickets ;
- garde-fous contre l'injection d'instruction dans les questions ;
- bots Telegram et Discord (sans commande d'approbation) ;
- Dockerfile et Compose pour le déploiement ;
- fine-tuning LoRA d'un Qwen 0,5 B pour la décision « ticket / pas de ticket ».

Le corpus de démonstration est un manuel synthétique du convoyeur C3,
avec figure de panneau, tableau des voyants et procédures. Les références
`[p.N]` sont filtrées : une page non récupérée dans les extraits est retirée
de la réponse.

Les deux PDF (`attention.pdf` et `manuel_maintenance.pdf`) sont indexés dans
PGVector (74 morceaux au total). Seuls manquent des corpora de maintenance
réels extérieurs au projet.

## Démarrage

```powershell
cd maindoc
uv venv --python 3.11 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

Placer un PDF dans `data/raw/`, puis :

```powershell
uv run python scripts/ingest.py data/raw/attention.pdf --reset
uv run python scripts/query.py "multi-head attention" --top-k 5
```

La première exécution télécharge le modèle d'embeddings (~2,3 Go).

## Base de données

Par défaut, le projet démarre un **PostgreSQL embarqué** (`pgserver`) dans
`data/pgdata`, avec l'extension `vector` déjà incluse. Aucun Docker, aucun
droits administrateur.

Pour utiliser Docker à la place :

```powershell
docker compose up -d
Copy-Item .env.example .env
# décommenter DATABASE_URL dans .env
```

## Images

```powershell
ollama serve
ollama pull qwen2.5vl:3b
uv run python scripts/describe_images.py attention
uv run python scripts/ingest.py data/raw/attention.pdf --reset
```

## Serveur MCP

```powershell
uv run python mcp_server.py
```

Il écoute sur `http://127.0.0.1:8000/mcp` et expose trois outils :
`search_interventions`, `get_intervention`, `prepare_ticket`.
**L'approbation n'est pas exposée au serveur MCP.**

## Interface

```powershell
uv run streamlit run app.py
```

Le serveur écoute sur `http://localhost:8501`. La case « Mode agent »
active l'agent LangChain ; sinon l'application utilise le pipeline RAG direct.
En bas de page, les tickets préparés sont listés : une personne saisit son
nom et approuve ou rejette avec un motif.

## Corpus de démonstration

Le manuel `data/raw/manuel_maintenance.pdf` est produit à partir du HTML
`data/raw/manuel_maintenance.html` et de la figure générée par
`scripts/make_manual_figure.py`. Il contient 3 pages, 4 tableaux et une
image de panneau de commande avec voyant orange.

```powershell
uv run python scripts/make_manual_figure.py
# puis impression du HTML en PDF via Edge --headless --print-to-pdf
uv run python scripts/describe_images.py manuel-maintenance
uv run python scripts/ingest.py data/raw/manuel_maintenance.pdf --reset
```

Le téléchargement d'un manuel externe a été abandonné : les hébergeurs
consultés bloquent l'accès (Cloudflare, 403). Le corpus synthétique est
reproductible et correspond à l'exemple du sujet.

## Bots

```powershell
$env:TELEGRAM_TOKEN = "..."
uv run python bots.py telegram

$env:DISCORD_TOKEN = "..."
uv run python bots.py discord
```

Les bots posent des questions et affichent la réponse sourcée. Ils n'ont
aucune commande d'approbation.

## Fine-tuning (étape 2)

```powershell
powershell -File scripts\install_train.ps1
uv run python scripts/train_lora.py
uv run python -c "from maindoc.tuned import decide_ticket; print(decide_ticket('Le voyant orange est allumé sur C3'))"
```

PyPI ne fournit pas de build CUDA de torch 2.15 : le script installe
`torch 2.11.0+cu128`, le seul wheel récent compatible avec la RTX 5070.

La tâche est volontairement étroite : produire `DECISION` et `PRIORITE`
à partir d'une observation. Le jeu contient 38 exemples synthétiques dont
8 réservés au contrôle. Résultats mesurés sur ces 8 exemples :

| Modèle | Sortie exacte | Décision juste | Priorité juste |
|---|---|---|---|
| Qwen 0,5 B de base | 0/8 | 0/8 | 1/8 |
| Après LoRA | **4/8** | **5/8** | **4/8** |

Ces chiffres montrent que l'adaptateur apprend le format et une partie
de la décision. Ce n'est pas un modèle de production : 30 exemples
d'entraînement ne peuvent pas couvrir la variété des interventions réelles.

## Déploiement

```powershell
docker compose up --build
```

Compose démarre PostgreSQL + pgvector, le serveur MCP et l'interface sur
le port 8501. Ollama reste sur la machine hôte : `OLLAMA_URL` pointe vers
`host.docker.internal`.

La configuration a été validée avec `docker compose config`, et la pile
(`maindoc-db`, `maindoc-mcp-1`, `maindoc-app-1`) est démarrée. Après une
modification du code source, reconstruire les images :

```powershell
docker compose up -d --build
```

Les descriptions sont enregistrées dans
`data/images/<document>/descriptions.json` et deviennent le texte indexé
des images.

## Structure

```
maindoc/
  config.py      réglages (.env)
  db.py          PostgreSQL embarqué ou Docker
  extract.py     PDF -> texte, tableaux, images
  chunking.py    découpage + métadonnées de citation
  store.py       embeddings + PGVector
  ingest.py      pipeline complet
  describe.py    descriptions d'images (Ollama)
  clip.py        embeddings CLIP + recherche par image/photo
  answer.py      réponse sourcée (RAG direct, hybride + photo)
  agent.py       agent LangChain + outils (+ outil CLIP)
  mcp_client.py  outils LangChain branchés sur le serveur MCP
  mcp_server.py  serveur MCP (lecture + brouillon)
  ops.py         historique et tickets (SQLite)
  trace.py       journal des appels d'outils
  security.py    validation des questions et des chemins
  tuned.py       chargement de l'adaptateur LoRA
bots.py          clients Telegram et Discord
scripts/
  ingest.py
  query.py
  describe_images.py
data/
  raw/           PDF source
  images/        images extraites + descriptions
```

## Limites connues

- le découpage est structurel (page, titre), pas sémantique ;
- les tableaux très larges sont coupés tous les 40 lignes ;
- la recherche hybride utilise une fusion RRF, sans modèle de reranking
  appris (cross-encoder) ;
- CLIP sert à la similarité visuelle ; la génération de la réponse reste
  textuelle (les images sont fournies au LLM via leur description) ;
- les conteneurs doivent être reconstruits après une modification du code
  source (`docker compose up -d --build`) car les fichiers sont copiés dans
  l'image, hors du volume `data/`.
