# Ephemeral GKE + Cloud SQL PG17 Live Deployment Qualification & Teardown Report

**Date (UTC):** `2026-12-12` (`2026-12-12T17:17:21Z` teardown complete)  
**Target Project:** `<REDACTED_PERSONAL_GCP_PROJECT>` (personal GCP project, `europe-west3` / `europe-west3-a`)  
**Cluster / Mode:** `cs-smoke-01` (`environment = "dev"`, `enable_cmek = false`, `enable_l4_pool = false`, `1 × e2-standard-8` zonal GKE node)  
**Corpus Disclosure:** `seed-demo` (`--quick --skip-migrations`) uses **synthetic demo data (deployment & RLS qualification only; excluded from retrieval/synthesis benchmark scores)**.

---

## 1. Executive Summary

Enterprise Context Scout `v1.1.1` was provisioned end-to-end onto a real private-node **Google Kubernetes Engine (GKE)** cluster in `europe-west3-a` backed by **Cloud SQL PostgreSQL 17 (`ENTERPRISE`, ZONAL `db-custom-2-8192`)** over **Private Service Connect (PSC)** with **IAM database authentication (`--auto-iam-authn --psc`)**, **Memorystore for Redis (`BASIC 1 GiB`, TLS `:6378` + `AUTH`)**, **Cloud Storage (`gs://`)**, and **keyless GKE Workload Identity (`0` user-managed service account keys)**, then cleanly torn down to **`0` active billable orphans (`€0.00/day` ongoing)**.

| Qualification Area | Measured Result | Evidence Summary |
|---|---|---|
| **Cloud SQL PG17 `FORCE RLS` & IAM Auth** | **`23 / 23` public tables `FORCE RLS`**, Alembic `0030_m8_leakproof_arrayoverlap` | `scout_app_user` (`rolsuper=false`, `rolbypassrls=false`, `rolinherit=false`); `scout_api` & `scout_worker` IAM DB roles (`rolsuper=false`, `rolbypassrls=false`, members of `cloudsqliamserviceaccount` & `scout_app_user`) |
| **Keyless GKE Workload Identity** | **`0` user-managed SA keys** across all 4 SAs | `gcloud iam service-accounts keys list --managed-by=user` returned `[]` for `scout-api`, `scout-worker`, `scout-vllm`, `scout-gke-node-sa`; in-pod GCS roundtrip `wi-gcs-ok` |
| **Memorystore Redis TLS (`:6378`)** | **`PONG` over TLS** | Verified inside pod using private CA mount `/etc/scout-redis-ca/ca.pem` (`SCOUT_REDIS_CA_CERT_PATH`) + `AUTH` |
| **API, Web UI & Stateless HTTP MCP** | **`webui /healthz 200`**, `/api/v1/health/{live,ready}` **`status="ok"`**, **`17` MCP tools** | `14` code MCP tools (`code_trigram_hit=true`, `mr42_overlay_hit=true`), `3` docs MCP tools (`docs_hybrid_rrf_hit=true`), `database_connected=true`, `adapter_integrity_ok=true` |
| **SSE Grounding, RBAC & `$0` Abstention** | **Stages `1..4` -> `context_pack_ready`**, **`0` cross-role slices**, **`paid_tokens_spent=0`** | Cross-role PM RBAC query yielded `0` restricted code slices; out-of-corpus query returned `error` / `insufficient_context` with `paid_tokens_spent=0` |
| **Session Spend & Teardown** | **`~€1.57–€1.82` total** -> **`€0.00/day` ongoing** | `133.4 min` (`2.22 hr`) live cluster window (`145.6 min` wall clock incl. partial rollback), `43` resources destroyed, `0` orphans across `gcloud` & Cloud Asset Inventory |

---

## 2. Live Infrastructure & Security Verification

### 2.1 Cloud SQL PostgreSQL 17 (`--auto-iam-authn --psc`)
- **Database Engine & Schema:** Cloud SQL PostgreSQL 17 (`ENTERPRISE`, `ZONAL`, `db-custom-2-8192`) reached Alembic head `0030_m8_leakproof_arrayoverlap` via PSC (`sql-psc.goog.` / `sql.goog.` private DNS + `google_compute_forwarding_rule`).
- **Kernel RLS & Least Privilege (`pg_class` / `pg_roles`):**
  - `23 / 23` public tables enforce `ENABLE` and `FORCE ROW LEVEL SECURITY`.
  - `scout_app_user`: `rolsuper=false`, `rolbypassrls=false`, `rolcreatedb=false`, `rolcreaterole=false`, `rolinherit=false`.
  - `scout_api_iam_role` & `scout_worker_iam_role`: `rolsuper=false`, `rolbypassrls=false`, `rolcreatedb=false`, `rolcreaterole=false`, `rolinherit=true`, member of `["cloudsqliamserviceaccount", "scout_app_user"]`.

### 2.2 Keyless Workload Identity, Memorystore TLS & GCS
- **Zero Static Credentials (`user_managed_sa_keys`):** `0` user-managed keys across `scout-api`, `scout-worker`, `scout-vllm`, and `scout-gke-node-sa`.
- **Memorystore Redis TLS (`:6378`):** `redis_tls_ping = "PONG"` verified from inside the cluster pod via `SCOUT_REDIS_CA_CERT_PATH=/etc/scout-redis-ca/ca.pem`.
- **GCS Object Store (`gs://`):** In-pod Workload Identity roundtrip returned `wi-gcs-ok` after scoping `x-goog-user-project` strictly to `requester_pays=True`.
- **Vertex AI Endpoint Check:** Keyless Workload Identity calls reached `europe-west3`, `europe-west4`, and `europe-west1` Vertex AI publisher endpoints (returning HTTP `404` publisher model not found for the requested publisher ID on the personal sandbox project; authentication/IAM transport succeeded without static keys, while live Vertex generative inference was not exercised on GCP).

### 2.3 API, MCP & SSE Qualification (Synthetic `seed-demo` Data)
- **Health Endpoints (`2026-12-12T16:37:35Z`):**
  - Web UI `/healthz`: HTTP `200`.
  - API `/api/v1/health/live`: `{"status": "alive", "version": "1.1.1"}`.
  - API `/api/v1/health/ready`: `{"status": "ok", "version": "1.1.1", "storage_backend": "postgres", "database_connected": true, "adapter_integrity_ok": true}`.
- **Stateless HTTP MCP (`2026-07-28`):**
  - `14` code tools (`search_code_trigram`, `lookup_ast_symbol`, `expand_ast_1hop_closure`, `slice_file_lines`, `search_github_issues`, `assemble_verified_context_pack`, `list_repo_branches_and_mrs`, `inspect_mr_overlay_diff`, `slice_branch_or_mr_file`, `search_ast_symbols`, `get_symbol_definition`, `get_symbol_callers`, `grep_repo`, `list_github_issues`) with `code_trigram_hit=true` and `mr42_overlay_hit=true`.
  - `3` docs tools (`search_hybrid_rrf`, `verify_citation_quote`, `get_document_section`) with `docs_hybrid_rrf_hit=true`.
- **SSE Stream & RBAC Isolation:**
  - Grounded query emitted stages `[1, 2, 3, 4]` -> `context_pack_ready` (`grounded_code_slices=1`).
  - Cross-role `PRODUCT_MANAGER` RBAC query emitted `context_pack_ready` with `cross_role_rbac_pm_code_slices=0`.
  - Out-of-corpus query failed closed (`out_of_corpus_event="error"`, `category="insufficient_context"`, `paid_tokens_spent=0`).

---

## 3. Cost Ledger & Ordered Teardown Proof (`0` Orphans, `€0.00/day`)

### 3.1 Session Spend (`COST_LEDGER.jsonl`)
- **Estimated Hourly Smoke Rate (inferred from Phase-0 `europe-west3` EUR rates):** `€0.605/hr` (`gke_control_plane_zonal=€0.00`, `e2-standard-8 + disk=€0.32`, `Cloud SQL PG17 ZONAL=€0.16`, `Memorystore BASIC 1 GiB=€0.055`, `Cloud NAT + PSC=€0.07`).
- **Initial Partial-Apply Rollback (`14:51:47Z` -> `15:03:55Z`):** `30` partial resources destroyed (`~€0.02` est.), `0` SQL/Redis/GKE orphans, fixed 4 Terraform provider issues before retry.
- **Retry Apply -> Browser Demo -> Destroy (`15:03:55Z` -> `17:17:21Z`):** `133.4 min` (`2.22 hr`) live cluster window (`145.6 min` total wall clock).
- **Estimated Total Session Spend:** **`~€1.57–€1.82`** (strictly under `€4.50` hard abort cap; `€36.43` credit balance).
- **Post-Teardown Run Rate:** **`€0.00/day`**.

### 3.2 Ordered Teardown & Zero-Orphan Verification
1. Stopped `kubectl port-forward` processes (`127.0.0.1:8088` & `127.0.0.1:8089`).
2. `helm uninstall context-scout -n context-scout --wait` -> `release "context-scout" uninstalled`.
3. `kubectl delete pvc --all -n context-scout --wait=true` & `kubectl delete namespace context-scout --wait=true` -> deleted `zoekt-data-context-scout-zoekt-0` and namespace.
4. `terraform destroy -auto-approve` -> `Destroy complete! Resources: 43 destroyed.`, empty Terraform state.
5. **Post-Destroy `gcloud` & Cloud Asset Inventory:**
   - `gcloud container clusters list`, `compute instances list`, `compute disks list`, `compute addresses list`, `compute forwarding-rules list`, `compute routers list`, `sql instances list`, `redis instances list --region=europe-west3`, `storage buckets list`, `artifacts repositories list --location=europe-west3` -> **`[]` (`0` items)** across all 10 checks.
   - `gcloud asset search-all-resources` -> **`0` active billable resources** (`2` eventual-consistency `NodePool` search-index entries for deleted `cs-smoke-01`; `container clusters list` confirmed `[]`).
