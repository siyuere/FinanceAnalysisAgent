variable "project_id" {
  description = "GCP project to provision into."
  type        = string
}

variable "region" {
  description = "Region for the registry and bucket."
  type        = string
  default     = "europe-west2"
}

variable "github_repository" {
  description = "GitHub repository (owner/name) allowed to push images via workload identity federation."
  type        = string
  default     = "siyuere/FinanceAnalysisAgent"
}

variable "keep_image_versions" {
  description = "How many recent images the registry keeps; older ones are cleaned up."
  type        = number
  default     = 10
}

variable "state_bucket" {
  description = "GCS bucket holding this configuration's state; CI gets read access so it can run `terraform plan`."
  type        = string
}
