# YouTubeAI

Developer-focused AI feed aggregator and daily brief app — combining **Top 20 AI YouTube channels**, **AI engineering blogs**, **arXiv papers (`cs.AI`, `cs.CL`, `cs.LG`)**, **GitHub Releases (`releases.atom`)**, **Hacker News (`points >= 100`)**, and **GitHub Trending** — powered by **FastAPI, PostgreSQL + pgvector, Gemini/Groq/OpenAI, and Resend**.

## Features

- **PostgreSQL + pgvector Engine**: Single database engine (`pgvector/pgvector:pg16` locally in Docker, matching Neon Postgres in production) with 768-dim `gemini-embedding-001` embeddings, HNSW vector index, and generated `STORED` `tsvector` + GIN full-text search index.
- **Expanded Curated Sources**: 20 AI YouTube channels, core AI lab/engineering blogs, arXiv (`cs.AI`, `cs.CL`, `cs.LG`), 8 core AI GitHub Releases (`releases.atom`) feeds, Hacker News (`points >= 100`), and GitHub Trending (AI).
- **Batched Short Summaries & Compact View**: Generates 1-line `short_summary` entries from descriptions or YouTube transcripts in validated Pydantic batches, alongside on-demand 10-sentence summaries.
- **Cached Ranking & Cosine Deduplication**: Computes and caches feed rankings after each sync (`0.5 ** (age_hours / 24)` recency decay, configurable weights, cosine similarity clustering with multi-source badges) and retains 90 days of items via automatic pruning.
- **Balanced Stored Daily Brief**: Samples with balanced per-source-kind quotas (preventing undated feeds from crowding out dated items), groups `Trending (3+ sources)` first followed by `Models`, `Agents`, `Engineering`, `Research`, and `Systems`, stores the brief in `daily_briefs`, and serves `/api/brief` with zero LLM calls per request.
- **Grounded Ask the Feed (`POST /api/ask`)**: Hybrid retrieval fusing pgvector cosine similarity and Postgres `ts_rank` via Reciprocal Rank Fusion (RRF), strict citation ID validation, and Postgres-backed per-IP hourly rate limiting.
- **RSS 2.0 Output (`GET /feed.xml`)**: Exposes the top 50 ranked active items as a valid RSS 2.0 XML feed (`?tag=` and `?q=` supported).
- **Daily Email & Automated Sync**: Runs `python -m app.jobs.sync --send-email` via GitHub Actions at `0 13 * * *` UTC, with Resend email delivery and secret-protected `/api/cron/sync` and `/api/cron/email` backup endpoints.

---

## Local Development (PostgreSQL + pgvector)

### 1. Start PostgreSQL + pgvector in Docker

```bash
docker compose up -d db
```

This starts `pgvector/pgvector:pg16` on `localhost:5432` with database `youtubeai` (`postgres:postgres`).

### 2. Configure Environment & Run FastAPI

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# Edit .env and set DATABASE_URL=postgresql://postgres:postgres@localhost:5432/youtubeai
# Add GEMINI_API_KEY (for summaries, 768-dim embeddings, and Ask the Feed) and optional GROQ_API_KEY / OPENAI_API_KEY
uvicorn app.main:app --reload
```

Open [http://localhost:8000](http://localhost:8000) (or Swagger UI at [http://localhost:8000/docs](http://localhost:8000/docs)).

### 3. Run the CLI Sync Job

To run the full sync pipeline (fetch feeds, prune items older than 90 days, backfill `short_summary` and embeddings, rebuild `ranked_feed_cache`, generate Today's Brief) from the command line:

```bash
python -m app.jobs.sync
```

Pass `--send-email` to deliver the stored Daily Brief via Resend after syncing, or `--source-type youtube|blog` to restrict to one source type:

```bash
python -m app.jobs.sync --send-email
```

### 4. Run Full Stack with Docker Compose

```bash
cp .env.example .env
docker compose up --build
```

---

## Key Endpoints

- `GET /` — Main feed UI (cards & compact views, client-side `localStorage` personalization, Today's Brief, Ask the Feed)
- `GET /sources` — Manage tracked YouTube channels and RSS/Atom feeds
- `GET /feed.xml` — Top 50 ranked active items in RSS 2.0 XML format (supports `?tag=` and `?q=`)
- `GET /api/feed/ranked` — Cached ranked and clustered items (`?ids=`, `?item_type=`, `?days=`, `?tag=`, `?q=`)
- `GET /api/items` — Filtered feed items (`?ids=`, `?item_type=`, `?days=`, `?source_id=`, `?tag=`, `?q=`)
- `GET /api/brief` & `POST /api/brief` — Stored Daily Brief (zero LLM calls per request)
- `POST /api/ask` — Grounded Q&A over feed items with verified citations and per-IP rate limiting
- `POST /api/sync` — Trigger full sync pipeline manually
- `GET|POST /api/cron/sync` — Secret-protected sync endpoint (`Authorization: Bearer <secret>` or `X-Sync-Secret`)
- `POST /api/cron/email` — Secret-protected Daily Brief email trigger via Resend

---

## Cloud Deployment (Vercel + Neon + GitHub Actions)

### 1. Vercel + Neon PostgreSQL

1. Push this repository to GitHub and import it into [Vercel](https://vercel.com/new) (`vercel.json` and `api/index.py` are pre-configured).
2. Connect a **Neon** PostgreSQL database under Vercel **Storage** (ensure the `vector` extension is enabled, which `init_db()` runs automatically via `CREATE EXTENSION IF NOT EXISTS vector`).
3. Configure Vercel environment variables:
   - `DATABASE_URL` (or `POSTGRES_URL` from Neon)
   - `LLM_PROVIDER=gemini`
   - `GEMINI_API_KEY` (and optional `GROQ_API_KEY`, `OPENAI_API_KEY`)
   - `SYNC_SECRET` / `CRON_SECRET` (random secret string, e.g. `openssl rand -hex 24`)
   - `RESEND_API_KEY`, `EMAIL_FROM`, `EMAIL_TO`, `PUBLIC_APP_URL` (for `/api/cron/email`)

### 2. GitHub Actions Daily Sync & Email (`0 13 * * *` UTC)

[`.github/workflows/sync.yml`](.github/workflows/sync.yml) runs `python -m app.jobs.sync --send-email` directly against Postgres every day at `13:00 UTC` (plus manual `workflow_dispatch`). Add the following GitHub Actions repository secrets:

- `DATABASE_URL` — Neon PostgreSQL connection string
- `LLM_PROVIDER` — e.g. `gemini`
- `GEMINI_API_KEY`, `GROQ_API_KEY`, `OPENAI_API_KEY`
- `RESEND_API_KEY` — API key from [Resend](https://resend.com)
- `EMAIL_FROM` — Verified sender address (e.g. `YouTubeAI <brief@yourdomain.com>`)
- `EMAIL_TO` — Comma-separated recipient emails
- `PUBLIC_APP_URL` — Your deployed app URL (e.g. `https://your-project.vercel.app`)

`vercel.json` also keeps a daily backup cron on `/api/cron/sync` at `0 13 * * *` UTC (protected by `CRON_SECRET` / `SYNC_SECRET`).

---

## Running Tests

Ensure `pgvector/pgvector:pg16` is running locally (`docker compose up -d db`), then run:

```bash
.venv/bin/pytest -v
```
