# Nimbus Storage API

## Basics

The REST API base URL is https://api.nimbus.example/v2. Every request must include an `Authorization: Bearer <api-key>` header. The API is S3-compatible, so most S3 SDKs work by changing the endpoint URL.

## Rate limits

Starter accounts are limited to 100 requests per second. Business accounts are limited to 1,000 requests per second. Enterprise limits are negotiated. When the limit is exceeded the API returns HTTP 429 with a `Retry-After` header; clients should back off exponentially.

## Uploads

Single PUT uploads support objects up to 5 GB. Larger objects up to 5 TB must use multipart upload, with parts between 5 MB and 5 GB and at most 10,000 parts. Multipart uploads that are not completed are automatically aborted after 7 days.

## Versioning

Bucket versioning keeps every version of an object. Deleting a versioned object adds a delete marker instead of removing data. Each stored version is billed as separate storage.

## Webhooks

Buckets can send webhook events for object created, object deleted, and lifecycle transition. Webhooks are retried up to 5 times over 24 hours if the receiving endpoint does not return a 2xx status.
