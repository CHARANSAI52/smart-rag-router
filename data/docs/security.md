# Nimbus Storage Security

## Encryption

All objects are encrypted at rest with AES-256 by default. Customers on the Business and Enterprise plans can bring their own keys (BYOK) through the Nimbus Key Vault. Data in transit is protected with TLS 1.2 or higher; TLS 1.0 and 1.1 are rejected.

## Access control

Access is managed with API keys and bucket policies. API keys can be scoped to read-only, write-only, or full access, and can be restricted to specific buckets and IP ranges. Keys should be rotated at least every 90 days; the console shows a warning for keys older than that.

Multi-factor authentication is required for all console logins on the Business and Enterprise plans and optional on Starter.

## Compliance

Nimbus is SOC 2 Type II certified and ISO 27001 certified. The EU region is GDPR compliant and data stored there never leaves the EU. HIPAA support is available only on the Enterprise plan with a signed Business Associate Agreement.

## Object lock

Object lock (WORM) prevents objects from being deleted or overwritten for a retention period between 1 day and 10 years. Once enabled on a bucket, object lock cannot be turned off.
