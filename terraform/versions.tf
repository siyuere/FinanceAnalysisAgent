terraform {
  required_version = ">= 1.6"

  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 6.0"
    }
  }

  # Remote state in GCS, which locks natively (no separate lock table). The
  # bucket is created once, outside this configuration, and passed at init:
  #   terraform init -backend-config="bucket=<your-state-bucket>"
  backend "gcs" {
    prefix = "filing-agent"
  }
}

provider "google" {
  project = var.project_id
  region  = var.region
}
