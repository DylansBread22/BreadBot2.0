# Kalshi ETH Web Migration — V1 foundation

This is the first standalone web migration foundation based on the supplied **V9.4** ZIP. It removes Streamlit from the runtime. The existing V9.4 Python engine and its supporting prediction modules are carried into `backend/core/`; the web service calls those modules instead of reimplementing the indicator/proxy logic.

## What is included
- Responsive premium-dark Next.js dashboard with a primary UP/DOWN/WAIT panel, ETH price, target, support/resistance, Kalshi YES/NO prices, timeframe summary, diagnostics and paper-trade ticket.
- FastAPI backend with a separate background market/model worker. The frontend reads snapshots without triggering model fitting or full-page reruns.
- Multi-account registration/login. User paper-trade rows are scoped by authenticated user ID; market data is a shared read-only snapshot.
- PostgreSQL in Docker Compose (SQLite fallback for local API development).
- Paper-trade recording only. No live Kalshi order placement or account trading credentials are included.

## Run locally with Docker
1. Install Docker Desktop (or Docker Engine + Compose).
2. Copy `.env.example` to `.env` and replace `APP_SECRET` and `POSTGRES_PASSWORD` with strong random values.
3. Run `docker compose up --build` from this folder.
4. Open `http://localhost:3000`, create an account, and wait for the first market snapshot.
5. API health check: `http://localhost:8000/health`.

For production, use HTTPS behind a managed reverse proxy, set `CORS_ORIGINS` and `NEXT_PUBLIC_API_URL` to the public HTTPS origins, keep secrets out of source control, enable database backups, and use managed Postgres. Do not expose Postgres publicly.

## Important migration notes
- This V1 retains the original model/probability modules, but the new API adapter is an initial parity layer, not a claim that every Streamlit-only display calculation has already been ported. Compare the web snapshot against V9.4 side-by-side and paper trade before relying on it.
- The background worker currently refreshes the complete snapshot on a configurable cadence. Binance/Kalshi API limits and cloud CPU/network limits still apply; this removes Streamlit rerun throttling, not upstream provider limits.
- The included browser candlestick view is a lightweight first-pass visual. The source chart indicators are retained in the API payload; full multi-pane chart parity (including MACD panel and all chart annotations) is a follow-up hardening item.
- The `/ws` endpoint is included; the current UI polls the snapshot endpoint every 2.5 seconds for robust first-run simplicity. WebSocket subscription can replace polling in the next iteration.
- Authentication uses a signed bearer token and PBKDF2 password hashing. For a public production launch, add email verification, password reset, login throttling, secure refresh/session rotation, audit logging, and a managed secrets service before inviting users.

## Tests
From `backend/` run `python -m pytest -q`. The smoke tests verify API health, password hashing, token signing and account scoping primitives. Live market connectivity requires outbound access to Binance and Kalshi.

## Preserved source
The V9.4 modules are in `backend/core/`. Their source is copied from the supplied V9.4 ZIP; `app.py` (Streamlit UI) is intentionally not used by the web runtime.
