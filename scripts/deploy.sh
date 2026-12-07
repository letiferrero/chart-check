#!/usr/bin/env bash
# Builds the website and the model API from the current commit, pushes both
# images and deploys them to Cloud Run. See docs/deployment.md.
#
#   scripts/deploy.sh             # build, push, deploy, then check the live site
#   DRY_RUN=1 scripts/deploy.sh   # only print the commands
#
# Needs docker, gcloud (logged in, with push rights on the registry) and a
# clean working tree: the images are tagged with the commit they come from.
set -euo pipefail

PROJECT=${PROJECT:-chart-check-jp}
REGION=${REGION:-europe-west1}
REGISTRY=${REGISTRY:-$REGION-docker.pkg.dev/$PROJECT/chart-check}
BACKEND=${BACKEND:-chart-check-backend}
FRONTEND=${FRONTEND:-chart-check-frontend}

cd "$(git rev-parse --show-toplevel)"

if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
  echo "The working tree has uncommitted changes: commit them first," >&2
  echo "so the images match the commit they are tagged with." >&2
  exit 1
fi
TAG=$(git rev-parse --short HEAD)

run() {
  echo "+ $*"
  if [[ -z "${DRY_RUN:-}" ]]; then "$@"; fi
}

run docker build -t "$REGISTRY/backend:$TAG" .
run docker build -t "$REGISTRY/frontend:$TAG" frontend
run docker push "$REGISTRY/backend:$TAG"
run docker push "$REGISTRY/frontend:$TAG"

# The models offered come from DEFAULT_SUPPORTED_MODELS in model_store.py,
# unless SUPPORTED_MODELS is set when running this script.
backend_env=()
if [[ -n "${SUPPORTED_MODELS:-}" ]]; then
  backend_env=(--update-env-vars "^@^SUPPORTED_MODELS=$SUPPORTED_MODELS")
fi
run gcloud run deploy "$BACKEND" --project "$PROJECT" --region "$REGION" \
  --image "$REGISTRY/backend:$TAG" "${backend_env[@]}" --quiet

API=$(gcloud run services describe "$BACKEND" --project "$PROJECT" --region "$REGION" \
  --format='value(status.url)')
run gcloud run deploy "$FRONTEND" --project "$PROJECT" --region "$REGION" \
  --image "$REGISTRY/frontend:$TAG" \
  --update-env-vars "CHART_API_URL=$API/predict,CHART_MODELS_URL=$API/models,CHART_CHECK_URL=$API/check-chart" \
  --quiet

if [[ -z "${DRY_RUN:-}" ]]; then
  SITE=$(gcloud run services describe "$FRONTEND" --project "$PROJECT" --region "$REGION" \
    --format='value(status.url)')
  echo "Deployed $TAG."
  echo "API health: $(curl -fsS "$API/health")"
  echo "Models on the site: $(curl -fsS "$SITE/api/models")"
  echo "Site: $SITE"
fi
