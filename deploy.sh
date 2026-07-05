#!/usr/bin/env bash
# -----------------------------------------------------------------------
# deploy.sh — Build and deploy the Harry Agent Lambda via AWS SAM.
#
# Usage:
#   ./deploy.sh                  # guided first-time deploy
#   ./deploy.sh --no-confirm     # skip confirmation prompts
#
# Prerequisites:
#   - AWS SAM CLI (https://docs.aws.amazon.com/serverless-application-model/latest/developerguide/install-sam-cli.html)
#   - Python 3.11+
#   - Valid AWS credentials configured
# -----------------------------------------------------------------------

set -euo pipefail

STACK_NAME="${STACK_NAME:-horcrux-hunt-harry-agent}"
REGION="${AWS_REGION:-us-east-1}"
S3_BUCKET="${SAM_S3_BUCKET:-}"  # leave empty for SAM managed bucket
EXTRA_ARGS="${*}"

echo "==> Building SAM application..."
sam build --template-file template.yaml --use-container 2>/dev/null \
  || sam build --template-file template.yaml

echo ""
echo "==> Deploying stack '${STACK_NAME}' to region '${REGION}'..."

DEPLOY_CMD="sam deploy \
  --stack-name ${STACK_NAME} \
  --region ${REGION} \
  --capabilities CAPABILITY_IAM \
  --resolve-s3"

if [ -n "${S3_BUCKET}" ]; then
  DEPLOY_CMD="${DEPLOY_CMD} --s3-bucket ${S3_BUCKET}"
fi

# First deploy: use --guided for interactive setup.
# Subsequent deploys: use saved samconfig.toml.
if [ ! -f samconfig.toml ]; then
  DEPLOY_CMD="${DEPLOY_CMD} --guided"
else
  DEPLOY_CMD="${DEPLOY_CMD} --no-fail-on-empty-changeset"
fi

# Pass through any extra flags (e.g. --no-confirm-changeset).
if [ -n "${EXTRA_ARGS}" ]; then
  DEPLOY_CMD="${DEPLOY_CMD} ${EXTRA_ARGS}"
fi

eval "${DEPLOY_CMD}"

echo ""
echo "==> Deployment complete."
echo "    Stack:  ${STACK_NAME}"
echo "    Region: ${REGION}"
echo ""
echo "Outputs:"
aws cloudformation describe-stacks \
  --stack-name "${STACK_NAME}" \
  --region "${REGION}" \
  --query "Stacks[0].Outputs" \
  --output table 2>/dev/null || true
