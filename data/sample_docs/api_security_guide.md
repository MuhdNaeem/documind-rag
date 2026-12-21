# API Security Guide

## Authentication and Secrets
All non-public endpoints require signed bearer tokens with a maximum expiration of 60 minutes. API keys and database credentials must be injected through environment variables or a managed secret store and never committed to source control.

## Rate Limiting and Input Validation
Apply per-client rate limits of 120 requests per minute on authenticated routes and 20 requests per minute on anonymous login endpoints. Validate every request body using strict schema models with explicit length and range constraints.

## Logging Hygiene
Structured JSON logs must redact Authorization headers, passwords, session cookies, and personally identifiable information before leaving the application container.
