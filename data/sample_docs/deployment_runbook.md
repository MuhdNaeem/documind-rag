# Production Deployment Runbook

## Pre-Deployment Checklist
All pull requests must pass automated linting, unit tests, and container image scanning before merging to `main`. Database migrations must be backward compatible so the previous application version can continue serving traffic during rollout.

## Canary Rollout
Deploy new releases to 10 percent of production traffic for 15 minutes while monitoring HTTP 5xx error rates, p95 latency, and memory usage. Promote to 100 percent only when error rates stay below 0.5 percent.

## Rollback Procedure
If a deployment fails health checks or triggers an alert threshold, immediately revert the service to the previous immutable image tag using the CI/CD rollback action. Do not run destructive schema rollbacks during an active outage; apply a forward-fix migration after traffic stabilizes.
