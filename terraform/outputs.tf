output "registry_url" {
  description = "Docker registry prefix, e.g. <registry_url>/filing-agent-api:<tag>."
  value       = module.registry.url
}

output "api_service_account" {
  description = "Service account the API runs as."
  value       = google_service_account.api.email
}

output "ci_service_account" {
  description = "Service account GitHub Actions impersonates (set as repo variable GCP_CI_SERVICE_ACCOUNT)."
  value       = google_service_account.ci.email
}

output "workload_identity_provider" {
  description = "Full provider name for google-github-actions/auth (repo variable GCP_WORKLOAD_IDENTITY_PROVIDER)."
  value       = google_iam_workload_identity_pool_provider.github.name
}

output "eval_runs_bucket" {
  description = "Bucket for eval run artifacts."
  value       = google_storage_bucket.eval_runs.name
}
