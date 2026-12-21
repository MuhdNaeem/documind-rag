# Incident Response SLA

## Severity Levels
SEV-1 indicates a full production outage or critical data exposure. SEV-2 indicates degraded core functionality affecting a subset of customers with no workaround. SEV-3 covers minor defects with low customer impact.

## Communication Cadence
For a SEV-1 incident, the on-call engineer must acknowledge the page within 5 minutes and publish an initial status page update within 15 minutes. Subsequent stakeholder updates occur every 30 minutes until resolved.

## Postmortem Requirements
Every SEV-1 and SEV-2 incident requires a blameless postmortem published within 48 hours of resolution, listing root cause, detection timeline, and tracked preventive action items.
