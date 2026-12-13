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
    dns_name                    = "abc123.europe-west3.sql-psc.goog."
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

run "dev_smoke_mode" {
  command = apply

  variables {
    project_id   = "test-smoke-project"
    region       = "europe-west3"
    cluster_name = "cs-smoke-01"
    environment  = "dev"
  }

  assert {
    condition     = length(google_kms_key_ring.scout_ring) == 0
    error_message = "Expected 0 KMS key rings in dev smoke mode."
  }

  assert {
    condition     = length(google_kms_crypto_key.cmek) == 0
    error_message = "Expected 0 KMS crypto keys in dev smoke mode."
  }

  assert {
    condition     = length(google_kms_crypto_key_iam_member.gke_cmek) == 0 && length(google_kms_crypto_key_iam_member.sql_cmek) == 0 && length(google_kms_crypto_key_iam_member.redis_cmek) == 0 && length(google_kms_crypto_key_iam_member.gcs_cmek) == 0 && length(google_kms_crypto_key_iam_member.ar_cmek) == 0
    error_message = "Expected 0 KMS IAM bindings in dev smoke mode."
  }

  assert {
    condition     = output.cmek_key_id == null
    error_message = "Expected cmek_key_id output to be null when CMEK is disabled."
  }

  assert {
    condition     = length(google_container_node_pool.gpu_l4_pool) == 0
    error_message = "Expected 0 L4 GPU node pools in dev smoke mode."
  }

  assert {
    condition     = length(google_compute_security_policy.edge_armor) == 0 && length(google_compute_health_check.api_health) == 0 && length(google_compute_network_endpoint_group.api_neg) == 0 && length(google_compute_backend_service.api_backend) == 0 && length(google_compute_url_map.api_url_map) == 0 && length(google_iap_web_backend_service_iam_binding.iap_access) == 0
    error_message = "Expected 0 edge LB / Cloud Armor / IAP resources in dev smoke mode."
  }

  assert {
    condition     = google_container_cluster.primary.location == "europe-west3-a"
    error_message = "Expected zonal GKE location europe-west3-a in dev smoke mode."
  }

  assert {
    condition     = google_container_cluster.primary.deletion_protection == false
    error_message = "Expected GKE deletion_protection = false in dev smoke mode."
  }

  assert {
    condition     = google_container_cluster.primary.private_cluster_config[0].enable_private_endpoint == false && google_container_cluster.primary.private_cluster_config[0].enable_private_nodes == true
    error_message = "Expected public control plane endpoint with private nodes in dev smoke mode."
  }

  assert {
    condition     = google_container_node_pool.cpu_pool.location == "europe-west3-a" && google_container_node_pool.cpu_pool.node_config[0].machine_type == "e2-standard-8"
    error_message = "Expected zonal e2-standard-8 CPU node pool in dev smoke mode."
  }

  assert {
    condition     = google_sql_database_instance.postgres17.deletion_protection == false && google_sql_database_instance.postgres17.settings[0].availability_type == "ZONAL" && google_sql_database_instance.postgres17.settings[0].tier == "db-custom-2-8192" && google_sql_database_instance.postgres17.settings[0].backup_configuration[0].enabled == false && google_sql_database_instance.postgres17.settings[0].backup_configuration[0].point_in_time_recovery_enabled == false
    error_message = "Expected ZONAL db-custom-2-8192 Cloud SQL without PITR or deletion_protection in dev smoke mode."
  }

  assert {
    condition     = google_redis_instance.cache.tier == "BASIC" && google_redis_instance.cache.memory_size_gb == 1 && google_redis_instance.cache.transit_encryption_mode == "SERVER_AUTHENTICATION" && google_redis_instance.cache.auth_enabled == true
    error_message = "Expected BASIC 1 GiB Redis with TLS + AUTH in dev smoke mode."
  }

  assert {
    condition     = google_storage_bucket.artifacts.force_destroy == true && google_storage_bucket.artifacts.retention_policy[0].retention_period == 60 && google_storage_bucket.artifacts.retention_policy[0].is_locked == false
    error_message = "Expected force_destroy = true and 60s unlocked retention on GCS in dev smoke mode."
  }

  assert {
    condition     = length(google_compute_router.smoke_nat_router) == 1 && length(google_compute_router_nat.smoke_nat) == 1
    error_message = "Expected Cloud Router + Cloud NAT in dev smoke mode."
  }

  assert {
    condition     = google_compute_forwarding_rule.sql_psc_ep.allow_psc_global_access == true && google_compute_forwarding_rule.sql_psc_ep.load_balancing_scheme == "" && google_dns_managed_zone.sql_psc.dns_name == "sql-psc.goog." && google_dns_record_set.sql_psc_a.name == "abc123.europe-west3.sql-psc.goog." && tolist(google_dns_record_set.sql_psc_a.rrdatas)[0] == "10.20.0.15"
    error_message = "Expected Cloud SQL PSC forwarding rule and sql-psc.goog private DNS record in dev smoke mode."
  }

  assert {
    condition     = output.redis_port == 6378 && output.redis_auth_string == "mock-redis-auth" && output.redis_server_ca_pem != null
    error_message = "Expected Redis port, auth_string, and server_ca_pem outputs."
  }

  assert {
    condition     = google_compute_global_address.psc_endpoint_ip.purpose == "PRIVATE_SERVICE_CONNECT" && google_compute_global_address.psc_endpoint_ip.address_type == "INTERNAL" && google_compute_global_address.psc_endpoint_ip.address == "10.255.0.1" && google_compute_global_forwarding_rule.psc_google_apis.target == "all-apis" && google_compute_global_forwarding_rule.psc_google_apis.load_balancing_scheme == ""
    error_message = "Expected global PRIVATE_SERVICE_CONNECT address and global all-apis PSC forwarding rule."
  }

  assert {
    condition     = google_sql_database_instance.postgres17.settings[0].edition == "ENTERPRISE" && tolist(google_container_cluster.primary.monitoring_config[0].enable_components) == tolist(["SYSTEM_COMPONENTS"])
    error_message = "Expected Cloud SQL ENTERPRISE edition and GKE SYSTEM_COMPONENTS monitoring."
  }
}

run "prod_defaults_preserved" {
  command = plan

  variables {
    project_id   = "test-prod-project"
    region       = "europe-west3"
    cluster_name = "context-scout-gke"
    environment  = "prod"
  }

  assert {
    condition     = length(google_kms_key_ring.scout_ring) == 1 && length(google_kms_crypto_key.cmek) == 1
    error_message = "Expected KMS key ring and CMEK key in prod mode."
  }

  assert {
    condition     = google_container_cluster.primary.location == "europe-west3" && google_container_cluster.primary.deletion_protection == true && google_container_cluster.primary.private_cluster_config[0].enable_private_endpoint == true
    error_message = "Expected regional GKE with deletion_protection and private endpoint in prod mode."
  }

  assert {
    condition     = length(google_container_node_pool.gpu_l4_pool) == 1
    error_message = "Expected L4 GPU node pool enabled by default in prod mode."
  }

  assert {
    condition     = google_sql_database_instance.postgres17.deletion_protection == true && google_sql_database_instance.postgres17.settings[0].availability_type == "REGIONAL" && google_sql_database_instance.postgres17.settings[0].tier == "db-custom-4-16384" && google_sql_database_instance.postgres17.settings[0].backup_configuration[0].enabled == true && google_sql_database_instance.postgres17.settings[0].backup_configuration[0].point_in_time_recovery_enabled == true
    error_message = "Expected REGIONAL db-custom-4-16384 Cloud SQL with PITR and deletion_protection in prod mode."
  }

  assert {
    condition     = google_redis_instance.cache.tier == "STANDARD_HA" && google_redis_instance.cache.memory_size_gb == 5
    error_message = "Expected STANDARD_HA 5 GiB Redis in prod mode."
  }

  assert {
    condition     = google_storage_bucket.artifacts.force_destroy == false && google_storage_bucket.artifacts.retention_policy[0].retention_period == 31536000
    error_message = "Expected force_destroy = false and 31536000s retention on GCS in prod mode."
  }

  assert {
    condition     = length(google_compute_security_policy.edge_armor) == 1 && length(google_compute_backend_service.api_backend) == 1 && length(google_compute_router_nat.smoke_nat) == 0
    error_message = "Expected Cloud Armor/IAP backend and 0 smoke NAT in prod mode."
  }
}
