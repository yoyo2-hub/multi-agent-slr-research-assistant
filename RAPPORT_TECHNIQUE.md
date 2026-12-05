# Rapport Technique — ResearchForge : Système Multi-Agent pour la Revue Systématique de Littérature (SLR)

**Dépôt :** `multi-agent-slr-research-assistant` (Branche `Kammoun`)  
**Technologies principales :** Python, LangGraph, LangChain, Groq (`llama-3.3-70b-versatile`), Qdrant, BM25 (`rank_bm25`), Sentence Transformers (`all-MiniLM-L6-v2`), PyMuPDF, Pydantic, SQLite.

---

## 1. Contexte, Problématique et Objectifs

### 1.1 Problématique
Les grands modèles de langage (LLMs) utilisés seuls pour l'aide à la recherche scientifique présentent trois limites majeures :
1. **Hallucinations bibliographiques :** invention de références, d'auteurs ou de résultats expérimentaux.
2. **Manque de traçabilité :** impossibilité de relier une affirmation générée à un passage exact d'un article (page, section, DOI).
3. **Analyse superficielle :** un prompt unique ne permet pas de mener rigoureusement toutes les étapes d'une Revue Systématique de la Littérature (*Systematic Literature Review* — SLR).

### 1.2 Solution proposée (`ResearchForge`)
Le projet met en place une **architecture Multi-Agent orchestrée par LangGraph**, couplée à un **système RAG Scientifique Hybride** et à un **registre de preuves (`EvidenceStore`)**. L'objectif est d'automatiser l'évaluation et l'amélioration d'une idée de recherche en informatique (IA, Data Science, Cybersécurité) en garantissant que chaque information extraite des articles est **vérifiable et sourcée**.

---

## 2. Architecture Globale du Système

Le projet suit une architecture modulaire en **4 couches** clairement séparées :

1. **Couche Acquisition & SLR (`build_dataset.py`, `slr/`) :** collecte les publications scientifiques (arXiv, OpenAlex) et normalise leurs métadonnées.
2. **Couche RAG Scientifique Hybride (`rag/`) :** extrait le texte des PDFs, le découpe en chunks, génère les embeddings, indexe dans Qdrant + BM25, fusionne les résultats (RRF) et stocke les preuves dans SQLite.
3. **Couche Agents IA (`agents/`) :** agents spécialisés utilisant un LLM avec des sorties structurées strictes (Pydantic) et des garde-fous programmatiques.
4. **Couche Orchestration (`graph/`) :** graphe d'états **LangGraph** (`StateGraph`) qui fait circuler l'état partagé (`ResearchState`) entre les nœuds.

```mermaid
flowchart LR
    subgraph Offline["1. Acquisition & Indexation (RAG)"]
        A["build_dataset.py<br/>(arXiv + 12 seeds)"] --> B["data/pdfs/ + data/papers.json"]
        B --> C["rag/ingestion.py<br/>(PyMuPDF page par page)"]
        C --> D["rag/chunking.py<br/>(200 mots, overlap 40)"]
        D --> E["rag/embeddings.py<br/>(all-MiniLM-L6-v2, 384d)"]
        E --> F["rag/indexing.py<br/>(Qdrant local, COSINE)"]
        D --> G["rag/retriever.py<br/>(Index lexical BM25)"]
    end

    subgraph Online["2. Orchestration LangGraph & Agents IA"]
        U["Idée de recherche"] --> WF["graph/workflow.py<br/>(StateGraph + ResearchState)"]
        WF --> AG1["Agent 1 : idea_analyzer.py<br/>(IdeaProfile Pydantic)"]
        AG1 --> AG2["Agent 2.1 : literature_explorer.py<br/>(QueryPlan : 6-8 requêtes)"]
        AG2 -. "slr/search.py (OpenAlex)" .-> B
        AG3["Agent 3 : paper_analyzer.py<br/>(7 questions / article)"] --> RET["HybridRetriever<br/>(Qdrant + BM25 + RRF)"]
        F --> RET
        G --> RET
        RET --> EV["rag/evidence.py<br/>(EvidenceStore SQLite : E001...)"]
        EV --> AG3
        AG3 --> VER["check_profile()<br/>(Vérification des citations)"]
    end
```

---

## 3. Description Détaillée de Chaque Fichier Implémenté

### 3.1 Racine du projet

| Fichier | Rôle exact |
| :--- | :--- |
| `build_dataset.py` | **Constructeur du corpus arXiv.** Télécharge les PDFs dans `data/pdfs/` et sauvegarde les métadonnées dans `data/papers.json`. Il combine **12 articles fondateurs (*SEEDS*)** sur le RAG et les Agents (ex. *RAG, Self-RAG, HyDE, ReAct, Reflexion, Toolformer*) ainsi que **7 requêtes thématiques (*THEMES*)** en IA, cybersécurité et data science (`PER_THEME = 8`). Il respecte une pause de `3.0` secondes entre requêtes arXiv et ignore les PDFs déjà téléchargés. |
| `requirements.txt` | Liste des dépendances Python du projet (`langgraph`, `langchain`, `langchain-groq`, `langchain-qdrant`, `qdrant-client`, `sentence-transformers`, `rank_bm25`, `pymupdf`, `pydantic`, `requests`, etc.). |
| `.gitignore` | Exclut les fichiers sensibles (`.env`), environnements virtuels (`venv/`, `.venv/`), caches Python et données générées volumineuses (`data/*`, `*.sqlite`, `*.db`, `*.pdf`, `reports/`). |
| `README.md` | Documentation générale du projet `ResearchForge` présentant la vision cible à 7 agents et les instructions d'installation. |
| `app.py` | Point d'entrée prévu pour l'interface utilisateur Streamlit (actuellement vide sur cette branche). |

---

### 3.2 Couche SLR — Recherche Bibliographique (`slr/`)

#### `slr/search.py`
* **But :** Interroger l'API académique **OpenAlex** pour rechercher des publications scientifiques à partir des requêtes générées par l'Agent 2.
* **Fonctionnement détaillé :**
  * `search_openalex(query, year_min, max_results)` : interroge `https://api.openalex.org/works` avec pagination par curseur (`cursor = "*"`), en filtrant sur la date de publication (`from_publication_date`), le type `article`, et la présence d'un résumé (`has_abstract:true`).
  * `reconstruct_abstract(inverted_index)` : OpenAlex fournit les résumés sous forme d'index inversé (`mot -> [positions]`). Cette fonction trie les paires `(position, mot)` pour reconstituer le texte complet du résumé.
  * `parse_work(work)` : nettoie l'identifiant, le DOI, la liste des auteurs et l'URL, et retourne un objet structuré `Paper` (défini dans `graph/schemas.py`).
  * `search_papers(queries, ...)` : exécute une liste de requêtes et agrège tous les objets `Paper` trouvés.

---

### 3.3 Couche RAG Scientifique Hybride (`rag/`)

Cette couche constitue le moteur de recherche et de traçabilité documentaire. Elle fonctionne en **6 étapes** :

#### 1. `rag/ingestion.py` — Extraction de texte
* **But :** Lire tous les articles inclus (`included=True`) dans `data/papers.json`.
* **Fonctionnement :**
  * `extract_pdf(pdf_path)` : utilise **PyMuPDF (`pymupdf`)** pour extraire le texte **page par page**, en conservant le numéro exact de la page (`[{'page': 1, 'text': '...'}, ...]`).
  * `ingest_all(papers_json)` : associe les métadonnées (`paper_id`, `title`, `doi`, `year`) à chaque page (`section="fulltext"`). **Mécanisme de repli :** si le PDF n'existe pas ou est illisible, le système utilise l'`abstract` de l'article (`page=0, section="abstract"`).

#### 2. `rag/chunking.py` — Découpage en segments (*Chunks*)
* **But :** Découper les textes longs en passages courts et cohérents pour la recherche sémantique, puis sauvegarder le résultat dans `data/chunks.json`.
* **Paramètres et fonctionnement :**
  * `split_words()` découpe par fenêtre glissante avec **`CHUNK_WORDS = 200` mots**, un chevauchement de **`OVERLAP_WORDS = 40` mots** (évite de couper une idée entre deux chunks) et un seuil minimal **`MIN_WORDS = 30` mots** (élimine les fragments inutiles comme les pieds de page).
  * `make_chunks(documents)` génère un identifiant unique par chunk (`<paper_id>::c0001`) tout en préservant toutes les métadonnées sources (article, DOI, année, section, page).

#### 3. `rag/embeddings.py` — Vectorisation sémantique
* **But :** Transformer chaque passage et chaque question en un vecteur numérique capturant son sens sémantique.
* **Choix technique :**
  * Utilise le modèle **`sentence-transformers/all-MiniLM-L6-v2`** (vecteurs de **384 dimensions**, léger, exécutable en local sans GPU).
  * `embed_texts()` et `embed_query()` activent `normalize_embeddings=True` : les vecteurs étant normalisés (norme = 1), le produit scalaire (`similarity()`) équivaut directement à la similarité cosinus.

#### 4. `rag/indexing.py` — Base vectorielle Qdrant
* **But :** Stocker les vecteurs et leurs métadonnées dans la base vectorielle **Qdrant** en mode local (`data/qdrant`, collection `scientific_chunks`, distance `COSINE`).
* **Fonctions clés :**
  * `build_index(chunks_json, batch_size=256)` : lit `data/chunks.json`, calcule les embeddings par lots et insère les points dans Qdrant avec un UUID déterministe (`uuid.uuid5(uuid.NAMESPACE_URL, chunk_id)`) pour éviter les doublons.
  * `vector_search(question, top_k, year_min, paper_id, section)` : effectue une recherche par similarité cosinus avec **filtrage par métadonnées** (année minimale, identifiant d'article précis, ou section).

#### 5. `rag/retriever.py` — Recherche Hybride et Fusion RRF
* **But :** Compenser les limites de la recherche vectorielle seule en combinant recherche par **sens** et recherche par **mots-clés exacts**.
* **Fonctionnement de `HybridRetriever` :**
  * **Recherche vectorielle (Qdrant) :** trouve les synonymes et formulations proches (*« attaque »* ↔ *« intrusion »*).
  * **Recherche lexicale (`bm25_search` via `rank_bm25.BM25Okapi`) :** tokenise le texte (`tokenize`), supprime les mots vides (`STOPWORDS`) et repère les termes techniques exacts, acronymes ou sigles (ex. *« HyDE »*, *« CVE-2021 »*) que les embeddings capturent parfois moins bien.
  * **Fusion RRF (*Reciprocal Rank Fusion*, `RRF_K = 60`) :** dans `search()`, chaque méthode attribue un score de `1 / (60 + rang)` à ses `candidates` (20 par défaut). Les scores des deux listes sont additionnés par `chunk_id`, propulsant en tête les passages pertinents selon **les deux** critères.

#### 6. `rag/evidence.py` — Registre des preuves (`EvidenceStore`)
* **But :** Garantir la **traçabilité** de chaque passage utilisé par les agents et **détecter les hallucinations**.
* **Fonctionnement :**
  * Stocke les passages récupérés dans une base **SQLite** (`data/evidence.db`) avec un identifiant court et stable (`E001`, `E002`, ...) et un score normalisé entre `0` et `1` (`MAX_SCORE = 2.0 / (RRF_K + 1)`).
  * `collect(retriever, question, top_k, **filters)` : exécute la recherche hybride et enregistre immédiatement les passages trouvés dans SQLite (sans créer de doublon si un `chunk_id` existe déjà).
  * `format_for_prompt(evidences)` : formate les preuves avec leur ID `[E001]` et leur source (`titre, paper_id, page`) pour les injecter dans le prompt du LLM.
  * `find_unknown_citations(text)` : détecte les identifiants `[E###]` inventés par le LLM qui n'existent pas dans la base.

---

### 3.4 Couche Agents IA (`agents/`)

#### `agents/llm.py` — Configuration centralisée du LLM
* **But :** Fournir un point d'accès unique (`get_llm(temperature=0.0)`) au modèle de langage via **Groq** (`ChatGroq`).
* **Choix technique :** Utilise `llama-3.3-70b-versatile` par défaut (modifiable via `.env`) avec `temperature=0.0` pour obtenir des réponses déterministes et reproductibles.

#### `agents/idea_analyzer.py` — Agent 1 : Research Idea Analyzer
* **But :** Transformer une idée de recherche libre (même rédigée en français) en une fiche structurée en anglais.
* **Patron agentique :** *Structured Output / Schema-Guided Extraction*.
* **Fonctionnement :** `analyze_research_idea(idea)` chaîne le prompt système et `get_llm().with_structured_output(IdeaProfile)` (Pydantic). `IdeaProfile` impose 7 champs : `problem`, `objectives`, `methods`, `concepts`, `research_questions`, `keywords` (6 à 10 termes techniques anglais) et `expected_contributions` (formulées comme hypothèses potentielles, jamais comme faits prouvés).

#### `agents/literature_explorer.py` — Agent 2 (Étape 2.1) : Literature Explorer
* **But :** Planifier des requêtes de recherche bibliographique pertinentes à partir de la fiche produite par l'Agent 1.
* **Patron agentique :** *Query Planning (Decomposition) + Guardrails*.
* **Fonctionnement et garde-fous :**
  * `generate_search_queries(idea_profile)` génère jusqu'à `MAX_QUERIES = 8` requêtes courtes (`2` à `6` mots) réparties en 4 intentions (`QueryPlan` / `SearchQuery`) : `core`, `broader`, `synonym`, `method`.
  * **Isolation anti-biais (`_profile_to_text`) :** n'envoie volontairement **pas** le champ `methods` de l'Agent 1 au LLM afin d'éviter de propager d'éventuels outils supposés dans les requêtes.
  * **Normalisation (`normalize_query`) :** remplace les tirets spéciaux Unicode (`\u2010`–`\u2014`, `\u2212`) et espaces insécables générés par les LLMs, supprime les guillemets et déduplique.
  * **Filet de sécurité :** si aucune requête valide n'est obtenue, l'agent se rabat automatiquement sur les `keywords` bruts de l'Agent 1.

#### `agents/paper_analyzer.py` — Agent 3 : Scientific Paper Analyzer
* **But :** Produire une fiche de lecture complète et strictement sourcée pour un article donné du corpus (`analyze_paper(paper_id)`).
* **Patron agentique :** *Agentic RAG + Grounded Verification (Self-Check)*.
* **Fonctionnement en 3 temps :**
  1. **Collecte (`collect_passages`) :** pose **7 questions ciblées** (`ASPECT_QUESTIONS` : problème, méthode, contributions, datasets, métriques/résultats, limitations, travaux futurs) au `HybridRetriever` filtré sur ce `paper_id` (`PASSAGES_PER_QUESTION = 2`), et enregistre les preuves dans `EvidenceStore` sans doublon.
  2. **Extraction structurée :** le LLM remplit `PaperProfile` uniquement à partir des passages numérotés (`E001`, ...). Chaque information est encapsulée dans un objet `Finding(text, evidence_ids)`.
  3. **Vérification programmatique (`check_profile` / `_valid_ids`) :** du code Python vérifie que chaque `evidence_id` cité existe réellement dans l'ensemble `allowed_ids` des passages fournis au LLM. **Toute affirmation sans preuve valide est automatiquement retirée** (ou remplacée par `"Not stated in the retrieved passages."`) et comptabilisée dans `removed_unsupported`.

#### `agents/comparison_agent.py`
* **Statut :** Fichier réservé à l'Agent 4 (actuellement vide sur la branche `Kammoun`, en cours d'intégration depuis les branches de l'équipe).

---

### 3.5 Couche Orchestration LangGraph (`graph/`)

#### `graph/schemas.py`
* **But :** Définit le modèle Pydantic `Paper` (`paper_id`, `title`, `authors`, `abstract`, `doi`, `year`, `url`, `included`), utilisé comme format standard d'échange entre la couche SLR et les agents.

#### `graph/state.py`
* **But :** Définit **`ResearchState(TypedDict, total=False)`**, l'état partagé qui circule dans tout le graphe LangGraph.
* **Champs prévus :** `research_idea` (entrée utilisateur), `idea_profile` (Agent 1), `search_results` (Agent 2), `paper_profiles` (Agent 3), `comparison_results` (Agent 4), `research_gaps` (Agent 5), `critical_review` (Agent 6), `improvements` (Agent 7), `final_report`.

#### `graph/nodes.py`
* **But :** Contient les fonctions *nodes* (nœuds du graphe) qui font le pont entre `ResearchState` et les agents.
* **Implémentation actuelle :** `idea_analyzer_node(state)` lit `state["research_idea"]`, exécute `analyze_research_idea()`, et retourne uniquement la mise à jour partielle `{"idea_profile": profile}`. Les emplacements des 6 autres nœuds y sont documentés pour l'assemblage final.

#### `graph/workflow.py`
* **But :** Construit et compile le graphe d'orchestration LangGraph (`StateGraph`).
* **Fonctionnement :**
  1. Instancie `builder = StateGraph(ResearchState)`.
  2. Ajoute le nœud `idea_analyzer` (`builder.add_node`).
  3. Définit les transitions (`START -> idea_analyzer -> END`).
  4. Compile le graphe (`workflow = builder.compile()`).
  5. Fournit un bloc `__main__` exécutant `workflow.invoke({"research_idea": idea})` pour tester le workflow complet de bout en bout sur l'Agent 1.

---

## 4. Notions Clés d'Ingénierie Agentique Mises en Œuvre

1. **Orchestration par Graphe d'États (LangGraph) :** Le `ResearchState` centralise les résultats intermédiaires et découple les agents les uns des autres.
2. **Sorties Structurées (Pydantic) :** Chaque frontière entre modules impose un contrat typé (`IdeaProfile`, `QueryPlan`, `Paper`, `PaperProfile`), éliminant les erreurs de parsing sur du texte libre.
3. **RAG Hybride (Qdrant + BM25 + RRF) :** Associe compréhension sémantique et précision lexicale sur les termes scientifiques.
4. **Anti-Hallucination par Preuve Vérifiée (`EvidenceStore` + `check_profile`) :** Le LLM ne peut pas affirmer un fait sans citer un ID de passage existant ; un contrôle Python déterministe sanctionne et supprime toute citation invalide.

---

## 5. Guide de Test et d'Exécution Modulaire

Chaque brique implémentée est testable indépendamment depuis la racine du projet :

```bash
# 1. Construire le corpus arXiv (télécharge PDFs + papers.json)
python build_dataset.py

# 2. Découper les articles en chunks (génère data/chunks.json)
python -m rag.chunking

# 3. Tester les embeddings localement
python -m rag.embeddings

# 4. Indexer les chunks dans Qdrant (génère data/qdrant)
python -m rag.indexing

# 5. Tester la recherche hybride (Qdrant + BM25 + RRF)
python -m rag.retriever

# 6. Tester l'EvidenceStore et la détection de citations inventées
python -m rag.evidence

# 7. Tester individuellement chaque Agent IA
python -m agents.idea_analyzer
python -m agents.literature_explorer
python -m agents.paper_analyzer

# 8. Exécuter le workflow LangGraph
python -m graph.workflow
```
