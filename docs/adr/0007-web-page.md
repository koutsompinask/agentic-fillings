# 0007. One static web page, no markdown, strict CSP

Status: proposed (2026-12-31)

## Context
A reader needs a way to use the service without curl. Model output is untrusted text (threat
model, entry point 5): rendered as HTML or markdown, an image link can carry data out of the
page in its URL, and injected markup can run script.

## Decision
One static `index.html` with vanilla JS, served by FastAPI. No framework, build step or CDN. It
has a login form, an upload form with a status list that polls, and a question box showing the
answer and its cited passages. All model, document and filename text is inserted with
`textContent`, never `innerHTML`, and never rendered as markdown. The server sets
`Content-Security-Policy: default-src 'none'; script-src 'self'; style-src 'self'; connect-src
'self'; img-src 'self'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'`, plus
`X-Content-Type-Options: nosniff`. Script and style live in separate files so no inline
exceptions are needed. JSON responses are plain text fields.

## Consequences
- The JWT sits in `localStorage` so the page survives a reload. A script-injection bug would let
  an attacker read it for up to 60 minutes; the CSP and `textContent` are the defence, an
  HttpOnly cookie would be stronger but needs CSRF protection (see 0003).
- Answers show as plain text with line breaks; no formatting. That is a deliberate loss.
- Tests check the CSP header, that responses contain no HTML, and that a hostile answer
  string appears as text in the page's script path (a unit test on the rendering function).

## Alternatives
- A React or Vue app: more capability, a build chain, and more attack surface for no learning
  benefit here.
- Server-rendered templates: the same escaping rules, plus a template engine.
- Render markdown with a sanitizer: possible, but a sanitizer is a dependency to trust and keep
  patched; revisit only with a measured need.
