# 0003. Email and password login with a short-lived JWT

Status: proposed (2026-12-31)

## Context
Documents are private, so the service needs to know who is asking. Authentication is not what
this project is about; isolation between users is. It should be minimal, standard and testable.

## Decision
`POST /auth/register` and `POST /auth/login` take an email and a password. Passwords are hashed
with argon2 and only the hash is stored. Login returns a signed JWT (HS256, 60 minutes, claims
`sub` = user id, `iat`, `exp`) and requests send `Authorization: Bearer <token>`. The signing
secret comes from the environment as a `SecretStr`, at least 32 random bytes, and the service
refuses to start without it. A `current_user` dependency verifies signature and expiry and loads
the user. Wrong password and unknown email return the same 401 message. Login attempts are
rate-limited per address. Passwords and tokens are never logged.

## Consequences
- Known limits, accepted: no refresh tokens (users log in again after 60 minutes), no revocation
  before expiry (a stolen token works until then), no roles, no password reset, no email
  verification, no multi-factor.
- HS256 means one shared secret signs and verifies; fine for one service, and changing to
  asymmetric keys would be needed if another service verified tokens (relevant in 0.8.x).
- The web page keeps the token in `localStorage` (see 0007).

## Alternatives
- Random API key per user, hash stored: simpler, no expiry, no passwords. It was the first
  choice; JWT was chosen to practise the standard flow.
- Sessions with cookies: better against script theft (HttpOnly) but needs CSRF protection.
- An identity provider (Cognito, Auth0): right for production, out of scope here.
