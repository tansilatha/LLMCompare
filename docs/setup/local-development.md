# Local development setup

These commands are for Windows PowerShell and the repository's existing backend and frontend layout. Run setup from the repository root unless a step says otherwise. If the clone is not your current directory, first use `Set-Location 'C:\path\to\your\clone'`.

## Prerequisites

- Python 3.10 or later (the backend dependency metadata requires Python 3.10+).
- Node.js `^20.19.0` or `>=22.12.0` and npm, as required by the Vite version in the frontend lockfile.
- Git and Windows PowerShell.
- A provider account/key for any real model generation or judge calls. These are not required to install or open the UI.

## First-time backend setup

From the repository root:

```powershell
Set-Location .\backend
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Open `backend\.env` and configure only the provider credentials needed for the evaluation judge. The example file lists:

| Variable | Purpose |
| --- | --- |
| `APP_NAME`, `APP_VERSION`, `DEBUG` | Application metadata and debug setting |
| `DATABASE_URL` | SQLAlchemy database URL; defaults to `sqlite:///./evalsuite.db` |
| `LLM_REQUEST_TIMEOUT_SECONDS` | Timeout for LiteLLM requests |
| `LLM_MIN_REQUEST_INTERVAL_SECONDS` | Optional per-endpoint/provider request interval |
| `LLM_RATE_LIMIT_MAX_RETRIES` | Optional retry count for HTTP 429 responses |
| `LLM_RATE_LIMIT_BASE_DELAY_SECONDS`, `LLM_RATE_LIMIT_MAX_DELAY_SECONDS` | Optional bounded retry backoff settings |
| `MODEL_CREDENTIAL_ENCRYPTION_KEY` | Fernet key used to encrypt model-registry API keys |
| `EVALUATION_JUDGE_MODEL` | LiteLLM model identifier used by DeepEval |
| `OPENAI_API_BASE`, `OPENAI_API_KEY`, `OPENROUTER_API_KEY` | Example LiteLLM/provider environment configuration |

The throttle settings have backend defaults when omitted. `OPENAI_API_KEY` and `OPENROUTER_API_KEY` are examples, not mandatory names for every provider. LiteLLM also supports provider-specific environment credentials. Never put real values in `.env.example`, frontend variables, source files, or screenshots.

Generate a Fernet key locally from the backend directory:

```powershell
.\.venv\Scripts\python.exe -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
```

Set the generated value as `MODEL_CREDENTIAL_ENCRYPTION_KEY` in the ignored `backend\.env`. Keep it stable and backed up securely: changing or losing it prevents decryption of previously saved model keys. A per-model key entered in the Model Registry is encrypted by the backend and takes precedence for that model. The judge uses separate environment credentials and does not reuse a model-registry key.

No separate database migration command is required for local development. On startup, `app.main` calls `initialize_database()`, which creates missing tables and applies the code's additive column updates. The default SQLite file is created relative to the backend working directory and is ignored by Git.

## First-time frontend setup

In a second PowerShell terminal, from the repository root:

```powershell
Set-Location .\frontend
npm ci
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

The frontend example sets `VITE_API_BASE_URL=/api`. This is also the client default. Vite proxies `/api/*` to `http://127.0.0.1:8000` and removes the `/api` prefix before forwarding the request.

## Normal startup

Start the backend from a PowerShell terminal:

```powershell
Set-Location .\backend
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

Start the frontend from another terminal:

```powershell
Set-Location .\frontend
npm run dev
```

Open the Vite URL printed in the terminal (normally `http://localhost:5173`). The backend defaults to `http://127.0.0.1:8000`.

| Service | URL |
| --- | --- |
| Frontend | `http://localhost:5173` |
| Backend root | `http://127.0.0.1:8000/` |
| Health | `http://127.0.0.1:8000/health` |
| Swagger UI | `http://127.0.0.1:8000/docs` |
| ReDoc | `http://127.0.0.1:8000/redoc` |

For a separately hosted frontend, set `VITE_API_BASE_URL` to the backend URL and configure the deployment's cross-origin policy. The local Vite proxy is for development.

## Optional validation commands

Run backend unit and integration tests from `backend`:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Run the frontend typecheck and production build from `frontend`:

```powershell
npm run build
```

These commands do not start an evaluation. Model connection tests, model runs, and judge evaluations make real provider requests and can incur usage charges; use them only when intentionally testing live credentials.
