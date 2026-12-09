#!/usr/bin/env bash
# Builds the website and the model API from the current commit, pushes both
# images and deploys them to Cloud Run. See docs/deployment.md.
#
#   scripts/deploy.sh             # build, push, deploy, then check the live site
#   DRY_RUN=1 scripts/deploy.sh   # only print the commands
#
# Needs docker, gcloud (logged in, with push rights on the registry) and a
# clean working tree: the images are tagged with the commit they come from.
# Works with the Bash 3.2 that macOS ships.
set -euo pipefail

PROJECT=${PROJECT:-chart-check-jp}
REGION=${REGION:-europe-west1}
REGISTRY=${REGISTRY:-$REGION-docker.pkg.dev/$PROJECT/chart-check}
BACKEND=${BACKEND:-chart-check-backend}
FRONTEND=${FRONTEND:-chart-check-frontend}

cd "$(git rev-parse --show-toplevel)"

# The images are built from the commit itself (build, below), so nothing
# outside it can enter them. These checks only make sure that what you have
# on disk is what gets deployed: no uncommitted change anywhere, and no
# untracked file in what the two images are built from. Ignored files
# (datasets, .env, models/) and other untracked files elsewhere are fine.
BUILD_INPUTS=(Dockerfile .dockerignore pyproject.toml uv.lock README.md src frontend)
changed=$(git status --porcelain --untracked-files=no)
untracked=$(git ls-files --others --exclude-standard -- "${BUILD_INPUTS[@]}")
if [[ -n "$changed" || -n "$untracked" ]]; then
  echo "Not deploying: commit these first, so the images match the commit they are tagged with." >&2
  if [[ -n "$changed" ]]; then echo "$changed" >&2; fi
  if [[ -n "$untracked" ]]; then echo "$untracked" | sed 's/^/?? /' >&2; fi
  exit 1
fi
TAG=$(git rev-parse --short HEAD)
COMMIT=$(git rev-parse HEAD)

run() {
  echo "+ $*"
  if [[ -z "${DRY_RUN:-}" ]]; then "$@"; fi
}

# build <image> <folder>: the folder as it is in the commit, sent to docker
# as a tar archive, so no file outside the commit can enter the image.
build() {
  local tree=$COMMIT
  if [[ "$2" != "." ]]; then tree="$COMMIT:$2"; fi
  echo "+ git archive --format=tar $tree | docker build -t $1 -"
  if [[ -z "${DRY_RUN:-}" ]]; then
    git archive --format=tar "$tree" | docker build -t "$1" -
  fi
}

build "$REGISTRY/backend:$TAG" .
build "$REGISTRY/frontend:$TAG" frontend
run docker push "$REGISTRY/backend:$TAG"
run docker push "$REGISTRY/frontend:$TAG"

# The models offered come from DEFAULT_SUPPORTED_MODELS in model_store.py,
# unless SUPPORTED_MODELS is set when running this script. The argument list
# is never empty, so set -u accepts it on every Bash version.
# One instance of each service always stays on (MIN_INSTANCES, 0 to turn it
# off): without it, the first visitor after a quiet spell waits for a new
# instance to start and load the models. An idle instance is billed too.
MIN_INSTANCES=${MIN_INSTANCES:-1}
backend_deploy=(run deploy "$BACKEND" --project "$PROJECT" --region "$REGION"
  --image "$REGISTRY/backend:$TAG" --min-instances "$MIN_INSTANCES" --quiet)
if [[ -n "${SUPPORTED_MODELS:-}" ]]; then
  backend_deploy+=(--update-env-vars "^@^SUPPORTED_MODELS=$SUPPORTED_MODELS")
fi
run gcloud "${backend_deploy[@]}"

API=$(gcloud run services describe "$BACKEND" --project "$PROJECT" --region "$REGION" \
  --format='value(status.url)')
run gcloud run deploy "$FRONTEND" --project "$PROJECT" --region "$REGION" \
  --image "$REGISTRY/frontend:$TAG" --min-instances "$MIN_INSTANCES" \
  --update-env-vars "CHART_API_URL=$API/predict,CHART_MODELS_URL=$API/models,CHART_CHECK_URL=$API/check-chart,CHART_MEDIA_URL=$API/media" \
  --quiet

if [[ -z "${DRY_RUN:-}" ]]; then
  SITE=$(gcloud run services describe "$FRONTEND" --project "$PROJECT" --region "$REGION" \
    --format='value(status.url)')
  echo "Deployed $TAG."
  echo "API health: $(curl -fsS "$API/health")"
  echo "Models on the site: $(curl -fsS "$SITE/api/models")"
  echo "Site: $SITE"
fi
