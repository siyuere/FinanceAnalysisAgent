# Cloud footprint for the Filing Analysis Agent: an image registry, identities
# for the running app and for CI, a secret slot, and a bucket for eval runs.
# No cluster — the application runs on a local k3d cluster (see k8s/).

locals {
  services = [
    "artifactregistry.googleapis.com",
    "iam.googleapis.com",
    "iamcredentials.googleapis.com",
    "secretmanager.googleapis.com",
    "sts.googleapis.com",
  ]
}

resource "google_project_service" "enabled" {
  for_each           = toset(local.services)
  service            = each.value
  disable_on_destroy = false
}

module "registry" {
  source = "./modules/artifact-registry"

  repository_id = "filing-agent"
  location      = var.region
  keep_versions = var.keep_image_versions
  writers       = ["serviceAccount:${google_service_account.ci.email}"]
  readers       = ["serviceAccount:${google_service_account.api.email}"]

  depends_on = [google_project_service.enabled]
}

# --- Identities -------------------------------------------------------------

# What the API runs as: calls Gemini on Vertex AI and reads its secret.
resource "google_service_account" "api" {
  account_id   = "filing-agent-api"
  display_name = "Filing Agent API runtime"
}

resource "google_project_iam_member" "api_vertex" {
  project = var.project_id
  role    = "roles/aiplatform.user"
  member  = "serviceAccount:${google_service_account.api.email}"
}

# What GitHub Actions impersonates to push images. No JSON key exists for it:
# CI authenticates through workload identity federation below.
resource "google_service_account" "ci" {
  account_id   = "filing-agent-ci"
  display_name = "Filing Agent CI (GitHub Actions)"
}

resource "google_iam_workload_identity_pool" "github" {
  workload_identity_pool_id = "github"
  display_name              = "GitHub Actions"

  depends_on = [google_project_service.enabled]
}

resource "google_iam_workload_identity_pool_provider" "github" {
  workload_identity_pool_id          = google_iam_workload_identity_pool.github.workload_identity_pool_id
  workload_identity_pool_provider_id = "github-oidc"
  display_name                       = "GitHub OIDC"

  attribute_mapping = {
    "google.subject"       = "assertion.sub"
    "attribute.repository" = "assertion.repository"
    "attribute.ref"        = "assertion.ref"
  }
  # Only tokens minted for this repository are accepted at all.
  attribute_condition = "assertion.repository == \"${var.github_repository}\""

  oidc {
    issuer_uri = "https://token.actions.githubusercontent.com"
  }
}

resource "google_service_account_iam_member" "ci_wif" {
  service_account_id = google_service_account.ci.name
  role               = "roles/iam.workloadIdentityUser"
  member             = "principalSet://iam.googleapis.com/${google_iam_workload_identity_pool.github.name}/attribute.repository/${var.github_repository}"
}

# Read-only access so pull requests can run `terraform plan`: viewer for
# resources, securityReviewer for the IAM policies, objectViewer for state
# (CI plans with -lock=false, so it never writes the lock object).
resource "google_project_iam_member" "ci_plan" {
  for_each = toset(["roles/viewer", "roles/iam.securityReviewer"])
  project  = var.project_id
  role     = each.value
  member   = "serviceAccount:${google_service_account.ci.email}"
}

resource "google_storage_bucket_iam_member" "ci_reads_state" {
  bucket = var.state_bucket
  role   = "roles/storage.objectViewer"
  member = "serviceAccount:${google_service_account.ci.email}"
}

# --- Secret -----------------------------------------------------------------

# The slot only; the value is added out of band
# (`gcloud secrets versions add filing-agent-database-url --data-file=-`) so it
# never appears in Terraform state or in Git.
resource "google_secret_manager_secret" "database_url" {
  secret_id = "filing-agent-database-url"
  replication {
    auto {}
  }

  depends_on = [google_project_service.enabled]
}

resource "google_secret_manager_secret_iam_member" "api_reads_database_url" {
  secret_id = google_secret_manager_secret.database_url.id
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${google_service_account.api.email}"
}

# --- Eval run artifacts -----------------------------------------------------

resource "google_storage_bucket" "eval_runs" {
  name                        = "${var.project_id}-filing-agent-eval-runs"
  location                    = var.region
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"
  force_destroy               = true # it holds reproducible artifacts only

  versioning {
    enabled = true
  }
}

resource "google_storage_bucket_iam_member" "api_writes_eval_runs" {
  bucket = google_storage_bucket.eval_runs.name
  role   = "roles/storage.objectAdmin"
  member = "serviceAccount:${google_service_account.api.email}"
}
