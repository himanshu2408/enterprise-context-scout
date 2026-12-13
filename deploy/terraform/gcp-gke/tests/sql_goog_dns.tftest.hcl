mock_provider "google" {}
mock_provider "google-beta" {}

override_resource {
  target = google_service_account.scout_api
  values = {
    name  = "projects/test-project/serviceAccounts/scout-api@test-project.iam.gserviceaccount.com"
    email = "scout-api@test-project.iam.gserviceaccount.com"
  }
}

override_resource {
  target = google_service_account.scout_worker
  values = {
    name  = "projects/test-project/serviceAccounts/scout-worker@test-project.iam.gserviceaccount.com"
    email = "scout-worker@test-project.iam.gserviceaccount.com"
  }
}

override_resource {
  target = google_service_account.scout_vllm
  values = {
    name  = "projects/test-project/serviceAccounts/scout-vllm@test-project.iam.gserviceaccount.com"
    email = "scout-vllm@test-project.iam.gserviceaccount.com"
  }
}

override_resource {
  target = google_service_account.scout_node
  values = {
    name  = "projects/test-project/serviceAccounts/scout-gke-node-sa@test-project.iam.gserviceaccount.com"
    email = "scout-gke-node-sa@test-project.iam.gserviceaccount.com"
  }
}

override_resource {
  target = google_sql_database_instance.postgres17
  values = {
    dns_name                    = "abc123.europe-west3.sql.goog."
    psc_service_attachment_link = "projects/test-project/regions/europe-west3/serviceAttachments/sql-psc"
    connection_name             = "test-project:europe-west3:cs-smoke-01-pg17"
  }
}

override_resource {
  target = google_compute_address.sql_psc_ip
  values = {
    address = "10.20.0.15"
    id      = "projects/test-project/regions/europe-west3/addresses/cs-smoke-01-sql-psc-ip"
  }
}

override_resource {
  target = google_redis_instance.cache
  values = {
    host        = "10.20.1.10"
    port        = 6378
    auth_string = "mock-redis-auth"
    server_ca_certs = [
      {
        cert = "-----BEGIN CERTIFICATE-----\nMOCK\n-----END CERTIFICATE-----"
      }
    ]
  }
}

run "dev_smoke_sql_goog_dns" {
  command = apply

  variables {
    project_id   = "test-smoke-project"
    region       = "europe-west3"
    cluster_name = "cs-smoke-01"
    environment  = "dev"
  }

  assert {
    condition     = google_dns_managed_zone.sql_psc.dns_name == "sql.goog." && google_dns_record_set.sql_psc_a.name == "abc123.europe-west3.sql.goog." && tolist(google_dns_record_set.sql_psc_a.rrdatas)[0] == "10.20.0.15"
    error_message = "Expected live Cloud SQL sql.goog. DNS zone and record set alongside sql-psc.goog."
  }
}
