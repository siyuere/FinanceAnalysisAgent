output "url" {
  description = "Docker registry prefix for this repository."
  value       = "${google_artifact_registry_repository.this.location}-docker.pkg.dev/${google_artifact_registry_repository.this.project}/${google_artifact_registry_repository.this.repository_id}"
}

output "id" {
  description = "Repository resource id."
  value       = google_artifact_registry_repository.this.id
}
