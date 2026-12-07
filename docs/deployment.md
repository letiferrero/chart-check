# Deploying the website

The site is two Cloud Run services in the project `chart-check-jp`, region
`europe-west1`:

| Service | What it runs | Image |
|---|---|---|
| `chart-check-frontend` | the website (nginx, `frontend/`) | `…/chart-check/frontend:<commit>` |
| `chart-check-backend` | the model API (FastAPI, `Dockerfile`) | `…/chart-check/backend:<commit>` |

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

The script refuses a working tree with uncommitted changes, deploys the
backend first, points the frontend at it (`CHART_API_URL`,
`CHART_MODELS_URL`, `CHART_CHECK_URL`) and finally prints the live
`/health` and the models the site offers.

To go back, deploy an earlier image: `gcloud run services update-traffic`
or `gcloud run deploy <service> --image …:<earlier commit>`.

## Where the configuration lives

- **Models offered**: `DEFAULT_SUPPORTED_MODELS` in
  `src/chart_check/api/model_store.py`. The Cloud Run variable
  `SUPPORTED_MODELS`, when set, replaces that list: either keep the two the
  same, or run `SUPPORTED_MODELS=a,b scripts/deploy.sh`.
- **Model files**: the public bucket `gs://charts_models/`. A model is named
  after its folder there (e.g. `cnn_from_scratch_real_only/…keras`).
  Uploading a file changes nothing on the site until its name is offered.
- **Default model, chart detector, bucket**: `ENV` in the `Dockerfile`
  (`DEFAULT_MODEL`, `CHART_DETECTOR`, `MODELS_BUCKET`).
- **Names visitors see**: `MODEL_NAMES` in `frontend/public/js/config.js`.

## Adding a model

1. Export it to one `.keras` or `.pt` file the API loads (see
   `docs/siglip_deployment.md`, `docs/cnn_deployment.md`).
2. Try it locally: put it in `models/local/<name>/` and run
   `docker compose up --build`; it appears in the menu as `<name>`.
3. Upload it to `gs://charts_models/<name>/`, add `<name>` to
   `DEFAULT_SUPPORTED_MODELS` and to `MODEL_NAMES`, merge, deploy.
4. Check `/api/models` on the site and analyze a chart with it.
