# Architecture decision records

One short file per decision for the 0.5 document service. Status is `proposed` until the
owner of the project accepts it; a changed decision gets a new record that supersedes the old.

| # | Decision | Status |
|---|---|---|
| [0001](0001-upload-formats.md) | Upload formats: HTML and plain text | proposed |
| [0002](0002-shared-and-private-documents.md) | Shared public filings and private uploads | proposed |
| [0003](0003-authentication.md) | Email and password login with a short-lived JWT | proposed |
| [0004](0004-object-storage-and-queue.md) | S3-compatible storage, SQS-style queue, separate worker | proposed |
| [0005](0005-idempotent-upload.md) | Idempotent upload by content hash | proposed |
| [0006](0006-sync-sqlalchemy.md) | Synchronous SQLAlchemy and routes | proposed |
| [0007](0007-web-page.md) | One static web page, no markdown, strict CSP | proposed |
