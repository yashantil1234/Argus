# ARGUS

ARGUS is an evidence-first autonomous research pipeline with a local web
workspace. The dashboard runs the existing planner, source retrieval,
parallel extraction, evidence merger, verifier, and writer; it does not create
sample findings when a provider fails.

## Local development on Windows PowerShell

Use two PowerShell terminals from this repository's root.

**Terminal 1 — API**

```powershell
.\venv\Scripts\Activate.ps1
pip install -r .\argus\requirements.txt
Copy-Item .\argus\.env.example .\argus\.env
# Edit .\argus\.env and set a real supported provider key, or configure Ollama.
Set-Location .\argus
python main.py
```

The API starts on `http://127.0.0.1:8000`. The dashboard uses the configured
provider and model from the backend only; it never receives API keys.

**Terminal 2 — dashboard**

```powershell
Set-Location .\frontend
npm install
Copy-Item .env.example .env
npm run dev
```

Open the local URL printed by Vite (normally `http://localhost:5173`). Enter a
research question, optionally attach a PDF, text, Markdown, or HTML file, and
select **Start research**. Uploaded files are limited to 10 MB and are removed
once the in-memory job ends.

## API and limitations

- `POST /api/research` starts JSON-only research; `POST /api/research/upload`
  accepts supported documents; `GET /api/research/{id}` polls real stage events
  and returns a completed result.
- Jobs live only in process memory. Restarting the API clears history and does
  not interrupt work safely across processes.
- Cancellation is cooperative: it stops the pipeline between stages, not in the
  middle of an active model request.
- If Vite cannot reach the API, confirm both processes are running and that
  `ARGUS_CORS_ORIGINS` includes the Vite origin. If research fails, review the
  terminal's provider configuration rather than expecting a generated report.
