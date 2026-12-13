---
trigger: glob
description: "GKE, Cloud SQL PG17 PSC + Auth Proxy IAM, Memorystore TLS :6378, Workload Identity GCS, and smoke-vs-prod Terraform teardown rules."
globs: "**/deploy/**, **/*.tf, **/src/context_scout/storage/**"
---
# GKE, Cloud SQL PG17, & Terraform Deployment Rules

1. **Cloud SQL PSC & Auth Proxy v2:** Provision an explicit regional PSC
   `google_compute_forwarding_rule` (`load_balancing_scheme = ""`) + private Cloud DNS
   zones for the instance `dns_name` (`sql.goog` / `sql-psc.goog`). Run the Auth Proxy
   sidecar with `--auto-iam-authn --psc --http-address=0.0.0.0` (so K8s probes reach it)
   and separate `dbAppUrlKey` (`scout-api`) from `workerDbAppUrlKey` (`scout-worker`).
2. **Memorystore Redis TLS & `NetworkPolicy`:** When `TRANSIT_ENCRYPTION_MODE` is
   `SERVER_AUTHENTICATION`, connect on TLS port `:6378` using the instance private CA
   (`SCOUT_REDIS_CA_CERT_PATH` / `SSL_CERT_FILE`) and allow egress ports `6378`, `5432`,
   `3307`, and `443` in `NetworkPolicy`.
3. **In-Cluster DNS & Keyless GCS Workload Identity:** Nginx `webui` upstreams MUST use
   `.svc.cluster.local` FQDNs. `GCSObjectStore` MUST only send `x-goog-user-project` when
   `requester_pays=True` (omitting it on same-project Workload Identity buckets).
4. **Smoke vs Prod Teardown Hygiene:** Keep `environment == "prod"` defaults strict
   (regional HA, CMEK, locked WORM, `deletion_protection = true`). In non-`prod` overlays,
   disable destroy-blockers, delete PVCs and Artifact Registry images before
   `terraform destroy`, and never commit `.tfstate`, `.tfvars`, or real GCP project IDs.
