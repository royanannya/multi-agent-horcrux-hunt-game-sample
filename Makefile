.PHONY: build deploy test clean local-invoke

# -----------------------------------------------------------------------
# Horcrux Hunt — Build & Deploy targets
# -----------------------------------------------------------------------

STACK_NAME   ?= horcrux-hunt-harry-agent
AWS_REGION   ?= us-east-1

## Build the SAM application
build:
	sam build --template-file template.yaml

## Deploy to AWS (first run is guided, subsequent runs use samconfig.toml)
deploy: build
	./deploy.sh

## Run unit tests
test:
	python -m pytest tests/ -v

## Invoke the Harry Agent Lambda locally via SAM
local-invoke:
	sam local invoke HarryAgentFunction \
		--template-file template.yaml \
		--event events/sample_event.json \
		--region $(AWS_REGION)

## Remove build artifacts
clean:
	rm -rf .aws-sam/
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
