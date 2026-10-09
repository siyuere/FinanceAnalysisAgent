# Local Kubernetes (k3d) workflow.
#
#   make cluster      create the k3d cluster (Traefik ingress on localhost:$(PORT))
#   make deploy       build + import images, create secrets, apply manifests, wait
#   make ingest       run the ingest CronJob now (tickers: SCHEDULED_TICKERS in k8s/base)
#   make logs         follow API logs
#   make destroy      delete the cluster and everything in it
#
# Needs: docker, k3d, kubectl; a .env with GCP_PROJECT_ID; and Google Application
# Default Credentials at $(ADC) (`gcloud auth application-default login`).

CLUSTER   ?= filing-agent
NAMESPACE ?= filing-agent
PORT      ?= 8081
ADC       ?= $(HOME)/.config/gcloud/application_default_credentials.json
GCP_PROJECT_ID ?= $(shell sed -n 's/^GCP_PROJECT_ID=//p' .env 2>/dev/null)

KUBECTL = kubectl --context k3d-$(CLUSTER) -n $(NAMESPACE)

.PHONY: cluster images secrets deploy ingest logs status destroy

cluster:
	k3d cluster create $(CLUSTER) -p "$(PORT):80@loadbalancer" --wait

# Images are tagged by content (their image ID), not a fixed tag: `k3d image
# import` won't replace an image whose tag the node already has, so reusing a
# tag like :local silently keeps running the old build. A new tag per build
# also makes the Deployments roll out on their own. The tags are pinned in a
# generated, gitignored overlay (k8s/.build) layered on k8s/overlays/dev.
images:
	docker build -t filing-agent-api:build .
	docker build -t filing-agent-frontend:build frontend
	@API_TAG=$$(docker image inspect -f '{{.Id}}' filing-agent-api:build | cut -c8-19); \
	FE_TAG=$$(docker image inspect -f '{{.Id}}' filing-agent-frontend:build | cut -c8-19); \
	docker tag filing-agent-api:build filing-agent-api:$$API_TAG; \
	docker tag filing-agent-frontend:build filing-agent-frontend:$$FE_TAG; \
	k3d image import filing-agent-api:$$API_TAG filing-agent-frontend:$$FE_TAG -c $(CLUSTER); \
	mkdir -p k8s/.build; \
	printf '%s\n' \
		'apiVersion: kustomize.config.k8s.io/v1beta1' \
		'kind: Kustomization' \
		'resources: [../overlays/dev]' \
		'images:' \
		"  - {name: filing-agent-api, newTag: \"$$API_TAG\"}" \
		"  - {name: filing-agent-frontend, newTag: \"$$FE_TAG\"}" \
		> k8s/.build/kustomization.yaml; \
	echo "Images: filing-agent-api:$$API_TAG filing-agent-frontend:$$FE_TAG"

# Secrets are created from local files, never committed. The Postgres password
# is generated once and reused, because the StatefulSet's volume keeps the
# password it was initialised with.
secrets:
	@test -n "$(GCP_PROJECT_ID)" || (echo "GCP_PROJECT_ID not set (.env or make arg)"; exit 1)
	@test -f "$(ADC)" || (echo "No ADC file at $(ADC); run: gcloud auth application-default login"; exit 1)
	@kubectl --context k3d-$(CLUSTER) create namespace $(NAMESPACE) --dry-run=client -o yaml \
		| kubectl --context k3d-$(CLUSTER) apply -f - >/dev/null
	@PASSWORD=$$($(KUBECTL) get secret filing-agent-secrets -o jsonpath='{.data.POSTGRES_PASSWORD}' 2>/dev/null | base64 -d); \
	PASSWORD=$${PASSWORD:-$$(openssl rand -hex 16)}; \
	$(KUBECTL) create secret generic filing-agent-secrets \
		--from-literal=POSTGRES_PASSWORD=$$PASSWORD \
		--from-literal=DATABASE_URL=postgresql+asyncpg://filing_agent:$$PASSWORD@postgres:5432/filings \
		--from-literal=GCP_PROJECT_ID=$(GCP_PROJECT_ID) \
		--from-file=adc.json=$(ADC) \
		--dry-run=client -o yaml | $(KUBECTL) apply -f -

deploy: images secrets
	# Jobs are immutable; delete the last run so the new image's Job can start.
	$(KUBECTL) delete job db-init --ignore-not-found
	kubectl --context k3d-$(CLUSTER) apply -k k8s/.build
	$(KUBECTL) rollout status statefulset/postgres --timeout=180s
	$(KUBECTL) wait --for=condition=complete job/db-init --timeout=300s
	$(KUBECTL) rollout status deployment/api --timeout=300s
	$(KUBECTL) rollout status deployment/frontend --timeout=120s
	@echo "Ready: http://localhost:$(PORT)"

# Its own Job, not `exec` into an API pod: ingestion needs more memory than an
# API pod's limit leaves, and it would get that serving pod OOM-killed.
ingest:
	@JOB=ingest-$$(date +%s); \
	$(KUBECTL) create job $$JOB --from=cronjob/ingest && \
	$(KUBECTL) wait --for=condition=ready pod -l job-name=$$JOB --timeout=120s && \
	$(KUBECTL) logs -f job/$$JOB; \
	$(KUBECTL) wait --for=condition=complete job/$$JOB --timeout=60s

logs:
	$(KUBECTL) logs -l app.kubernetes.io/name=api -f --prefix --max-log-requests 10

status:
	$(KUBECTL) get pods,svc,ingress,pvc,hpa

destroy:
	k3d cluster delete $(CLUSTER)
