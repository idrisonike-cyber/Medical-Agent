# Deploy the demo (always-on public URL)

This deploys the whole app — the FastAPI backend **and** the built React UI — as one
Docker web service, so you get a permanent `https://<name>.onrender.com` URL that works
even when your PC is off. Everything runs in **mock mode**: no external providers, no
secrets, only the fixed mock patients (`patient-001..003`).

Files that make this work:
- **[Dockerfile](Dockerfile)** — stage 1 builds the frontend (`npm ci && npm run build`),
  stage 2 runs `uvicorn`, which serves `webui/dist` at `/` and the API under `/api`.
- **[render.yaml](render.yaml)** — Render Blueprint (free web service, Docker runtime,
  health check at `/api/health`).
- **[.dockerignore](.dockerignore)** — keeps the build context lean.

---

## Step 0 — push the repo to GitHub (one-time)

Render deploys from a Git repo, so it needs to be on GitHub first.

> ✅ Already done for this repo — it's live at
> **https://github.com/idrisonike-cyber/Medical-Agent**. Future changes are just:
> `git add -A; git commit -m "..."; git push`.

```powershell
# (reference) how this repo was first pushed:
git init
git add -A
git commit -m "Add web UI + Docker/Render deploy"
git branch -M main
git remote add origin https://github.com/idrisonike-cyber/Medical-Agent.git
git push -u origin main
```

## Step 1 — deploy (click-through)

Click the button (or paste the URL in a browser). Render reads `render.yaml` and
provisions the service automatically.

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/idrisonike-cyber/Medical-Agent)

Direct link: <https://render.com/deploy?repo=https://github.com/idrisonike-cyber/Medical-Agent>

> First deploy runs the full Docker build (~3–5 min). When it finishes, Render shows your
> URL: `https://medical-agent-xxxx.onrender.com` (name may get a random suffix).

**Manual alternative (no button):** Render dashboard → **New** → **Blueprint** →
connect your GitHub repo → Render detects `render.yaml` → **Apply**.

## Step 2 — share the URL

Send the `…onrender.com` link to anyone. It works 24/7 from any device, no install.

---

## Free-tier notes

- **Cold start:** the free service **sleeps after ~15 min idle** and takes ~30–60s to
  wake on the next request. Fine for a casual demo; tell friends "give it a minute if
  it's slow to load."
- **Ephemeral disk:** the SQLite review queue + checkpoint reset on each restart/redeploy.
  That's expected — it's a stateless demo. (For durable state, add a Render Disk or point
  `memory.*_backend` at a managed Postgres in `config.yaml`.)
- **No auth:** anyone with the link can use it. Safe here — mock data only, **no real PHI**.
  Don't put real patient data behind a public URL.
- Keep the **"decision support, not a medical device"** framing (the UI banner already says so).

## Test the image locally first (optional)

```powershell
docker build -t mia-demo .
docker run --rm -p 8000:8000 mia-demo
# open http://localhost:8000
```

## Other hosts

The same Dockerfile works on **Railway**, **Fly.io**, **Google Cloud Run**, or any
container host — point them at it and expose `$PORT`. Only Render uses `render.yaml`.
