# Deploying the website

The site is two Cloud Run services in the project `chart-check-jp`, region
`europe-west1`:

| Service | What it runs | Image |
|---|---|---|
| `chart-check` | the website (nginx, `frontend/`), <https://chart-check-427936234454.europe-west1.run.app> | `…/chart-check/frontend:<commit>` |
| `chart-check-backend` | the model API (FastAPI, `Dockerfile`) | `…/chart-check/backend:<commit>` |

The website was first served as `chart-check-frontend`; that service still runs
the last version deployed to it on 2026-12-09 but is no longer updated.

Images are in Artifact Registry, `europe-west1-docker.pkg.dev/chart-check-jp/chart-check`,
tagged with the short commit they were built from.

## Deploy

From a clean checkout of the commit to deploy (normally `master`):

```bash
gcloud auth login                              # an account with deploy rights
gcloud auth configure-docker europe-west1-docker.pkg.dev
DRY_RUN=1 scripts/deploy.sh                    # see what will run
scripts/deploy.sh                              # build, push, deploy, check
```

The script:

- refuses to run if a tracked file has uncommitted changes, or if an
  untracked file sits in what the images are built from (`src/`,
  `frontend/`, `Dockerfile`, `.dockerignore`, `pyproject.toml`, `uv.lock`,
  `README.md`); ignored files and untracked files elsewhere are fine;
- builds both images from the commit itself (`git archive … | docker build -`),
  so a file that is not in the commit can never enter an image tagged with it;
- deploys the backend first, points the frontend at it (`CHART_API_URL`,
  `CHART_MODELS_URL`, `CHART_CHECK_URL`) and finally
  prints the live `/health` and the models the site offers.

It runs with the Bash 3.2 that macOS ships; `tests/test_deploy_script.py`
checks it with stubbed `docker` and `gcloud`. Settings not passed by the
script (memory, CPU, other variables) keep the values the services already
have: the backend needs 2 CPU and 8 GiB.

To go back, deploy an earlier image: `gcloud run services update-traffic`
or `gcloud run deploy <service> --image …:<earlier commit>`.

## Where the configuration lives

- **Models offered**: `DEFAULT_SUPPORTED_MODELS` in
  `src/chart_check/api/model_store.py`. The Cloud Run variable
  `SUPPORTED_MODELS`, when set, replaces that list: either keep the two the
  same, or run `SUPPORTED_MODELS=a,b scripts/deploy.sh`.
- **Model files**: the private bucket `gs://chart-check-jp-models/` (project
  `chart-check-jp`, same folders as the archive `gs://charts_models/`, which is
  unreadable since 2026-12-09 because its project has no billing). A model is named
  after its folder there (e.g. `cnn_from_scratch_real_only/…keras`).
  Uploading a file changes nothing on the site until its name is offered.
- **Default model, chart detector, bucket**: `ENV` in the `Dockerfile`
  (`DEFAULT_MODEL`, `CHART_DETECTOR`, `MODELS_BUCKET`).
- **Names visitors see**: `MODEL_NAMES` in `frontend/public/js/config.js`.
- **Instances always on**: one per service (`--min-instances` in
  `scripts/deploy.sh`), so a visitor never waits for a new instance to start.
  When an instance starts, the chart detector and all three models load and
  predict once on a blank image (the first prediction is the slowest),
  before the first request. It is billed even when nobody visits:
  `MIN_INSTANCES=0 scripts/deploy.sh` (or `gcloud run services update
  <service> --min-instances 0`) turns it off.

## Adding a model

1. Export it to one `.keras` or `.pt` file the API loads (see
   `docs/siglip_deployment.md`, `docs/cnn_deployment.md`).
2. Try it locally: put it in `models/local/<name>/` and run
   `docker compose up --build`; it appears in the menu as `<name>`.
3. Upload it to `gs://chart-check-jp-models/<family>/<name>/`, add `<name>` to
   `DEFAULT_SUPPORTED_MODELS` and to `MODEL_NAMES`, merge, deploy.
4. Check `/api/models` on the site and analyze a chart with it.
