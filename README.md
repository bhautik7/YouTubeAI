# YouTubeAI

[![CI](https://github.com/bhautik7/YouTubeAI/actions/workflows/ci.yml/badge.svg)](https://github.com/bhautik7/YouTubeAI/actions/workflows/ci.yml)

YouTubeAI collects AI news for developers in one ranked feed. It removes duplicates, writes a daily brief, and answers questions with links to its sources.

## Features

- **One feed, many sources:** 10 YouTube channels and 10 article sources, plus Claude Code and OpenAI/Anthropic SDK releases, Hacker News and GitHub Trending. Add more on the Sources page.
- **Ranking:** scores each item by age, source, engagement and how many sources cover the story.
- **Duplicate removal:** groups similar stories with embeddings.
- **Daily brief:** a balanced summary by topic, on the web or by email.
- **Ask the feed:** answers from feed items, with checked citations.
- **RSS output:** the top 50 items at `/feed.xml`.

## How it works

```mermaid
flowchart LR
    sources[YouTube, blogs, GitHub, Hacker News] --> sync[Sync job]
    sync --> ai[Summaries and embeddings]
    ai --> db[(PostgreSQL + pgvector)]
    db --> rank[Rank and remove duplicates]
    rank --> brief[Daily brief]
    rank --> web[Web feed and RSS]
    brief --> web
    brief --> email[Email]
    db --> ask[Ask the feed]
    ask --> web
```

The sync job runs each hour on a normal server. In production, GitHub Actions runs it every 6 hours (01:00, 07:00, 13:00, 19:00 UTC) and sends the email at 13:00.

## Tech stack

| Part | Tools |
| --- | --- |
| Backend | Python 3.12, FastAPI, SQLAlchemy |
| Database | PostgreSQL 16, pgvector, full-text search |
| AI | Gemini, OpenAI or Groq; Gemini embeddings |
| Frontend | Jinja2 templates, JavaScript |
| Delivery | Docker, Vercel, Neon, GitHub Actions, Resend |

## Getting started

You need Docker and Python 3.11 or later.

```bash
git clone https://github.com/bhautik7/YouTubeAI.git
cd YouTubeAI
docker compose up -d db          # PostgreSQL on port 5433

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env             # add GEMINI_API_KEY for the AI features
uvicorn app.main:app --reload    # http://localhost:8000
```

To load the feed immediately, run the sync job:

```bash
python -m app.jobs.sync
```

To run the app and database together in Docker, use `docker compose up --build`.

## Configuration

[`.env.example`](.env.example) lists all settings. These are the main ones:

| Variable | Purpose |
| --- | --- |
| `DATABASE_URL` | PostgreSQL connection. Required. |
| `LLM_PROVIDER` | `gemini`, `openai`, `groq` or `none` |
| `GEMINI_API_KEY` | Summaries, embeddings and Ask the feed |
| `SYNC_SECRET`, `CRON_SECRET` | Protect the scheduled sync endpoints |
| `RESEND_API_KEY`, `EMAIL_FROM`, `EMAIL_TO` | Daily brief by email |

## Main endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/` | Web feed |
| `GET` | `/api/feed/ranked` | Ranked items |
| `GET` | `/api/brief` | Stored daily brief |
| `POST` | `/api/ask` | Answer a question from the feed |
| `GET` | `/feed.xml` | RSS feed |

The full list is at `http://localhost:8000/docs`.

## Design decisions

- **One database.** PostgreSQL stores items, vectors, the search index and rate limits, so there is no separate vector store.
- **Hybrid search.** Ask the feed combines vector and full-text results with Reciprocal Rank Fusion.
- **Work at sync time.** Ranking and the daily brief are stored, so opening the brief makes no LLM call.

## Tests

```bash
docker compose up -d db
pytest
```

Tests use a separate `youtubeai_test` database and make no network calls. CI runs the same suite.

## Deployment

1. Import the repository into Vercel and connect a Neon PostgreSQL database.
2. Set the variables from the configuration table in Vercel. The database URL must be available to production builds.
3. Add the same variables as GitHub Actions secrets for the [daily sync](.github/workflows/sync.yml).

Each production build updates the database first (`python -m app.jobs.migrate`). If that fails, the build fails and the previous version stays live. Preview builds skip it. Only add columns this way: the old version keeps running during the build, so remove or rename a column in a later release.
