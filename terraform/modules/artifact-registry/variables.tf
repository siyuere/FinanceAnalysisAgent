variable "repository_id" {
  description = "Repository name."
  type        = string
}

variable "location" {
  description = "Region for the repository."
  type        = string
}

variable "description" {
  description = "Repository description."
  type        = string
  default     = "Container images"
}

variable "keep_versions" {
  description = "Number of most recent versions the cleanup policy always keeps."
  type        = number
  default     = 10
}

variable "writers" {
  description = "IAM members granted push access (e.g. serviceAccount:ci@...)."
  type        = list(string)
  default     = []
}

variable "readers" {
  description = "IAM members granted pull access."
  type        = list(string)
  default     = []
}
