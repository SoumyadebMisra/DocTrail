# 11 Deploy React and FastAPI

The repository-root `Dockerfile` is the build entry point. The production container builds React once and serves the compiled assets and API from the same FastAPI process. Browser requests use the app's own origin. The image caches MiniLM during the build so searches can embed documents without contacting Hugging Face at runtime.

## Render staging

The [Render Blueprint](../render.yaml) builds the container from `workspace-deployment`, uses `/api/health` for health checks, and reads Render's public URL as the allowed origin. It uses Render Free for staging, with 512 MB RAM and 0.1 CPU. The deployment check runs the production image with those limits and measures the first query and a warm follow-up. [Render compute plans](https://render.com/docs/compute-plans)

Render Free sleeps after 15 minutes without traffic, and waking it can take about a minute. A restart clears temporary projects, guest chats and indexes. Saved versions remain in Supabase, and their indexes rebuild on demand. [Render Free limits](https://render.com/docs/free)

Keep `HF_HUB_OFFLINE=1` in the deployed image. The Dockerfile uses `ASK_DOCS_EMBEDDING_BACKEND=onnx-int8` and bundles the publishers' 8-bit weights for the build architecture. Remove a Render dashboard override of `ASK_DOCS_EMBEDDING_BACKEND` if it forces the earlier `onnx` backend. That backend loads a different model file. The deployment also stores its derived Chroma cache on temporary disk, keeps up to four indexes in use, and writes embeddings in batches. A restart rebuilds indexes from saved snapshots as needed. Local development still defaults to Sentence Transformers on PyTorch. [MiniLM ONNX exports](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/main/onnx)

If a query returns `502` around an instance restart, compare the timestamp with Render's Events, memory graph, and health check logs. The older PyTorch image peaked at 483 MiB in the 512 MiB CI smoke test for a two-file project. Check for an out-of-memory event or exit code 137 before treating memory as the confirmed restart cause. Missing LangSmith agent settings skip trace export and do not block query execution. [Render troubleshooting](https://render.com/docs/troubleshooting-deploys)

See the [memory and retrieval evaluation](19-memory-and-retrieval.md) for the 512 MiB reproduction and before-and-after results. Large snapshots can still take longer to index on Render Free. The CI smoke test checks the guest query flow and stresses repeated indexing with the service's memory and CPU limits.

1. Create a Blueprint in Render using this repository and the `workspace-deployment` branch. Keep its generated `WORKSPACE_OIDC_SECRET` and enter the Auth0 and Supabase values in Render's environment settings.
2. Register the exact Render HTTPS URL plus `/auth/callback` in Auth0. For a custom domain set `WORKSPACE_ORIGIN` to its HTTPS origin. Add the new callback before retiring an old one.
3. Use a separate Supabase project for staging. Apply migrations 001 through 003 and copy disposable project rows and ZIPs with the same owner keys, object paths and revisions. Apply 004 and enable `WORKSPACE_VERSION_NOTES=true` if testing saved notes. Apply 005 before deploying saved chat history and 006 before deploying chat deletion. Configure cleanup for the staging project.
4. Run the guest smoke test against the rendered HTTPS URL. Sign in with the staging owner and try a second account. Compare two copied snapshots, open a citation, save an edit, and query both the old and new versions.
5. Switch the public link only after staging passes. Use the production Supabase configuration for the production service. Keep the previous service available during cutover so you can restore the old link if needed.

```sh
python3 scripts/smoke_workspace.py https://YOUR-SERVICE.onrender.com
```

The smoke test creates a temporary guest project, retrieves its policy using MiniLM and Chroma, checks the evidence, and signs out. It leaves saved projects alone.

## Run the image locally or on another Docker host

```sh
docker build -t doctrail .
docker run --rm --env PORT=8000 --env WORKSPACE_ORIGIN=http://localhost:8000 \
  --publish 8000:8000 doctrail
```

Pass server secrets at runtime using the host's environment or an ignored environment file. The container starts one API worker, even if the host sets a higher concurrency default. Browser sessions, guest uploads, conversation state and Chroma indexes live in that process. Restarts clear them and leave saved ZIPs and metadata in Supabase. Keep staging in passage-search mode unless you have configured a model account and want to verify generation.

## Enable LangSmith timing on Render

Register `doctrail` once in the AWS LangSmith workspace using **Connect an existing agent**, then configure the environment and a trace-writing key in Render. The same settings work in local `.env` when starting FastAPI with `--env-file .env`. The app sends stage names, timings and exception types. Query text, project IDs, uploaded contents, chat history, model prompts and answers stay out of the traces. [Register an external agent](https://docs.langchain.com/langsmith/create-an-agent)

```dotenv
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=<trace-writing-key>
LANGSMITH_ENDPOINT=https://aws.api.smith.langchain.com
LANGSMITH_AGENT_ID=doctrail
LANGSMITH_AGENT_ENVIRONMENT=local
```

Use `staging` for a separate staging deployment. Set `LANGSMITH_WORKSPACE_ID` to the workspace UUID when the key can address multiple workspaces. A deployment that still uses `LANGSMITH_PROJECT` can keep project-based routing by leaving the agent ID unset. [LangSmith setup](https://docs.langchain.com/langsmith/trace-without-env-vars)

Set both agent variables together and remove `LANGSMITH_PROJECT` when switching to agent addressing. DocTrail skips telemetry if one of the agent variables is missing. If LangSmith still returns `403` after you deploy these settings, check that the trace-writing key and workspace UUID belong to the AWS workspace that owns the agent. [LangSmith agent routing](https://docs.langchain.com/langsmith/log-traces-to-agent)

Ask a document question after a restart and repeat it after the index is ready. Open the `workspace.query` trace under the agent and environment you configured. Compare `load_snapshots` and `build_snapshot_index` against `hybrid_search`, `calculate_sqlite` and `generate_answer`. A query executed after version confirmation appears under `workspace.confirm_query`. A deployment in search-only mode has no provider call to time.

To test export independently of Gemini and Supabase, put a fresh LangSmith key in the local, gitignored `.env` and run the probe below. It uses the same exporter as the API, sends a synthetic root and child span, and reads them back by trace ID. The key needs permission to write and read traces in the agent's workspace. The command prints the trace ID when readback succeeds. Open **doctrail → Tracing → Local** in the AWS LangSmith UI.

```sh
.venv/bin/python -m scripts.smoke_langsmith --env-file .env
```

A successful guest query verifies DocTrail's request path. A successful probe confirms delivery to LangSmith. If the hosted service is still missing traces, check the Render logs for a new LangSmith warning immediately after a guest query and compare the service's destination and key scope with the probe's settings.
