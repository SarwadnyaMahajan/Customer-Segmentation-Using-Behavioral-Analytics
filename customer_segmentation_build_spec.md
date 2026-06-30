# Project Build Specification
## Customer Segmentation Using Behavioral Analytics

**Audience:** This document is written to be handed directly to an agentic coding tool (Antigravity) as its build spec. It assumes the tool will plan, scaffold, and implement in stages — so it is structured as stages with explicit acceptance criteria and guardrails, not just a feature list.

---

## 1. Project Summary

A deep-learning-driven customer segmentation platform that goes beyond demographic and RFM-only clustering. It combines an ensemble of clustering methods, an autoencoder-learned behavioral embedding, neural collaborative filtering for personalization, and SHAP-based explainability — exposed through a FastAPI backend and a React + shadcn/ui dashboard.

**Problem statement:** Companies need deeper customer segmentation beyond demographics for personalized marketing.

**Track:** ML / Field Project / Intermediate-to-Advanced.

**Evaluation weighting to design against:** Model quality (40%), Business applicability (30%), Documentation (30%). Every stage below maps to one of these three buckets — keep that mapping visible in the README so grading is easy to trace.

---

## 2. Non-Negotiable Guardrails

These apply across every stage. The agent must not violate these even if a later instruction seems to imply otherwise — flag a conflict instead of silently overriding a guardrail.

### 2.1 Data integrity guardrails
- If no real dataset is provided, generate a **synthetic dataset** and label it as synthetic everywhere (README, dashboard footer, model card). Never present synthetic output as if it came from real transactions.
- Document every assumption baked into the synthetic generator (distributions used, correlation structure, seed). Store this in `data/SYNTHETIC_DATA_ASSUMPTIONS.md`.
- No data leakage: features used for clustering must not include the target-adjacent fields used for any downstream evaluation (e.g., don't cluster on a field that's just a relabeled outcome).

### 2.2 Model integrity guardrails
- Do not report a single "best" cluster count or model without showing the comparison that justifies it (silhouette score, Davies-Bouldin index, business interpretability). A single unjustified K-means run with `k=4` chosen by eyeballing a plot is not acceptable.
- Every cluster must have a minimum population threshold (e.g., ≥3% of customers) before being treated as a real segment — flag and merge or discard tiny clusters that are likely noise rather than presenting them as personas.
- SHAP explanations must be computed on a held-out sample, not the training data used to fit the explainer's surrogate classifier.
- The autoencoder and NCF models must report train/validation loss curves in the artifacts directory — no "trust me" results without logged metrics.

### 2.3 Bias / fairness guardrail
- Explicitly check whether learned clusters are acting as a proxy for protected or sensitive demographic attributes (e.g., if age or location wasn't a clustering input but clusters perfectly partition by it anyway, that's a flag). Document this check and its outcome in the model card, even if the result is "no significant proxy effect found."

### 2.4 Scope guardrails
- Do not silently add unrequested third-party services (analytics SDKs, ad trackers, telemetry) to the dashboard.
- Do not call any external paid API without a clearly isolated config flag and a documented fallback (e.g., LLM persona generation must degrade gracefully to a templated persona description if no API key is set).
- Keep PII handling out of scope unless explicitly extended — synthetic data only, no real customer identifiers.

### 2.5 UI guardrail
- Dashboard must use **shadcn/ui** components exclusively for UI primitives (buttons, cards, tabs, dialogs, tables, badges) — no ad hoc component libraries mixed in, no raw unstyled HTML where a shadcn primitive exists for it.
- No mock/fake loading states that misrepresent real computation as instant — show actual loading states tied to real async calls.

---

## 3. Tech Stack

| Layer | Choice | Notes |
|---|---|---|
| Data processing | Python, pandas, numpy | |
| Clustering | scikit-learn (K-means, GMM), hdbscan | Ensemble comparison required |
| Deep learning | PyTorch | Autoencoder + NCF |
| Explainability | SHAP | |
| Backend API | FastAPI | Serves predictions, personas, dashboard data |
| Vector store | Qdrant or FAISS | Behavioral embedding similarity search |
| Frontend | React + Vite | |
| UI components | **shadcn/ui** (on top of Tailwind + Radix) | See section 6 |
| Dimensionality reduction (viz) | UMAP | For 2D cluster scatter |
| Persona generation | LLM API (Claude or Gemini), with templated fallback | Optional, gated by env flag |

---

## 4. Build Stages

### Stage 0 — Repo scaffold
- Monorepo layout:
  ```
  /backend      (FastAPI app, ML pipeline, models)
  /frontend     (React + shadcn/ui dashboard)
  /data         (synthetic generator + generated data, gitignored raw output)
  /notebooks    (exploratory analysis, kept separate from production code)
  /docs         (model card, architecture diagram, README)
  ```
- Acceptance: `docker-compose up` (or equivalent) brings up backend + frontend + vector store locally.

### Stage 1 — Synthetic data generation (Business applicability + Model quality)
- Generate a realistic e-commerce behavioral dataset: customer_id, transaction history, session/clickstream events, category views, cart adds/abandons, returns, discount usage, timestamps.
- Target distribution should include at least 4-6 plausible underlying behavioral archetypes baked into the generator (so later clustering has real signal to recover, not pure noise).
- Acceptance: `data/SYNTHETIC_DATA_ASSUMPTIONS.md` exists and documents every distribution/assumption. Dataset passes a basic sanity-check script (no impossible values, no leakage columns).

### Stage 2 — Feature engineering (Model quality)
- Compute RFM features.
- Compute extended behavioral features: funnel conversion ratio, cart abandonment rate, category affinity vector, time-of-day/day-of-week activity histogram, discount sensitivity, return rate, engagement trend slope (recent vs. historical activity).
- Acceptance: feature table with documented schema in `docs/FEATURE_DICTIONARY.md`; unit tests confirming no NaNs/infinities leak into the modeling stage.

### Stage 3 — Modeling ensemble (Model quality — primary weight here)
- Train and compare: K-means, GMM, HDBSCAN, and autoencoder-embedding + clustering.
- Log silhouette score, Davies-Bouldin index, and cluster size distribution for each method.
- Select final method with documented justification (not just "best score" — note interpretability tradeoffs).
- Train NCF model on implicit interaction data (views/cart/purchase) for the personalization/recommendation layer.
- Acceptance: `artifacts/model_comparison.json` with all metrics; `artifacts/training_curves/` with loss plots for autoencoder and NCF.

### Stage 4 — Explainability + personas (Business applicability)
- Train a SHAP-explainable surrogate classifier to predict cluster membership from raw features.
- Generate per-cluster SHAP summary plots.
- Generate persona cards per cluster (name, key traits, top SHAP drivers, recommended marketing action). LLM-generated with templated fallback per guardrail 2.4.
- Run the bias/proxy check from guardrail 2.3 and document outcome.
- Acceptance: `docs/MODEL_CARD.md` includes the bias check result; persona JSON schema defined and populated for every retained cluster.

### Stage 5 — Backend API (FastAPI)
Endpoints to implement:
- `POST /predict-segment` — given a customer's feature vector, return predicted cluster + confidence.
- `GET /segments` — list all segments with persona metadata.
- `GET /segments/{id}/customers` — paginated customer list for a segment.
- `GET /segments/migration` — month-to-month segment transition data (for Sankey diagram).
- `POST /similar-customers` — vector similarity search via Qdrant/FAISS given a customer embedding.
- `POST /whatif-simulator` — accepts a hypothetical change to a customer's behavior (e.g., +1 purchase, discount applied) and returns the predicted resulting segment.
- Acceptance: OpenAPI docs auto-generated and accurate; every endpoint has at least one integration test.

### Stage 6 — Dashboard (shadcn/ui — see Section 6 for component mapping)
Pages/views:
1. **Overview** — total customers, number of segments, summary cards.
2. **Segment Explorer** — UMAP scatter plot of clusters (colored by segment), filterable.
3. **Persona Detail** — persona card with SHAP driver chart and sample customer table.
4. **Segment Migration** — Sankey diagram of customers moving between segments over time.
5. **What-If Simulator** — form to adjust a synthetic customer's behavior and see predicted segment shift.
6. **Similarity Search** — pick a customer, see nearest-neighbor customers via vector search.
- Acceptance: every page reachable from a shadcn `NavigationMenu`/sidebar; all data-fetching states (loading/error/empty) handled with shadcn primitives, not custom one-off markup.

### Stage 7 — Documentation (Documentation — 30% weight)
- `README.md` — setup, architecture overview, how each rubric criterion is addressed.
- `docs/ARCHITECTURE.md` — diagram + component descriptions (data flow from raw events to dashboard).
- `docs/MODEL_CARD.md` — model details, limitations, bias check, intended use, synthetic data disclosure.
- `docs/FEATURE_DICTIONARY.md` — every feature, its definition, and source.
- Acceptance: a reader unfamiliar with the project can set it up and understand it end-to-end from docs alone.

---

## 5. Evaluation Criteria Cross-Reference

| Rubric item | Weight | Primarily addressed by |
|---|---|---|
| Model quality | 40% | Stage 3 (ensemble comparison, logged metrics), Stage 4 (explainability) |
| Business applicability | 30% | Stage 4 (personas), Stage 6 (Segment Migration, What-If Simulator) |
| Documentation | 30% | Stage 7, plus `SYNTHETIC_DATA_ASSUMPTIONS.md` and `FEATURE_DICTIONARY.md` from earlier stages |

---

## 6. shadcn/ui Component Mapping

Use the shadcn CLI to add components incrementally as needed, rather than bulk-installing everything upfront.

| UI need | shadcn component(s) |
|---|---|
| Page navigation | `navigation-menu` or `sidebar` |
| Summary stat cards | `card` |
| Segment list / customer tables | `table`, `pagination` |
| Persona detail layout | `card`, `tabs`, `badge` (for trait tags) |
| What-If Simulator form | `form`, `input`, `slider`, `select`, `button` |
| Loading states | `skeleton` |
| Errors / empty states | `alert` |
| Segment filters | `dropdown-menu`, `checkbox`, `popover` |
| Similarity search picker | `command` (searchable combobox) |
| Confirmations / detail drill-down | `dialog` or `sheet` |
| Toasts (e.g., "prediction complete") | `sonner` (shadcn's recommended toast) |
| Charts (UMAP scatter, Sankey, SHAP bars) | `recharts`, wrapped in shadcn `chart` primitives where applicable; Sankey may need a custom D3/recharts component styled to match shadcn theme tokens |

Theming: define the dashboard's CSS variables (colors, radius, font) once in `globals.css` per shadcn conventions, and reuse consistently — don't override component styles ad hoc per page.

---

## 7. Out of Scope (explicitly, to prevent agent scope creep)

- User authentication / multi-tenant accounts
- Real payment or transaction processing
- Production-grade horizontal scaling / load testing
- Mobile-native app (web-responsive dashboard only)
- Any handling of real PII

---

## 8. Suggested Build Order for Antigravity

1. Stage 0 (scaffold) → 2. Stage 1 (synthetic data) → 3. Stage 2 (features) → 4. Stage 3 (modeling) → 5. Stage 5 (API, can start in parallel with Stage 4) → 6. Stage 4 (explainability/personas) → 7. Stage 6 (dashboard) → 8. Stage 7 (docs, written incrementally throughout, not only at the end).

Documentation should not be left to the last stage in practice — each stage's acceptance criteria already requires its own doc artifact, so by Stage 7 the work is mostly assembly and a final read-through, not first-draft writing.
