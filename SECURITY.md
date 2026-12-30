# Security Policy

## Supported Versions

The project is pre-1.x and maintained on a single line. Security fixes land on the latest `main`; older commits and forks are not patched.

| Version | Supported |
|---|---|
| Latest `main` (v1.0.x) | :white_check_mark: |
| Older commits / forks | :x: |

## Reporting a Vulnerability

Please **do not open a public issue** for a security problem.

Use GitHub's private vulnerability reporting for this repository:
**[Report a vulnerability privately](https://github.com/PranjalSingh25/Solar-Power-Forecasting-Prediction/security/advisories/new)**

Include:

- a description of the issue and the affected file/endpoint;
- steps to reproduce (a minimal request or payload is ideal);
- the potential impact and any suggested fix.

You can expect an initial acknowledgement within a few days. This is a volunteer project, so fixes are best-effort; valid reports will be credited in the release notes unless you prefer otherwise.

## Scope

**In scope**

- Input validation bypasses in `POST /api/v1/roi-report` (or its legacy alias `/roi-report`) that produce server errors, resource exhaustion or unintended state changes.
- Injection flaws in the dashboard or API (XSS, HTML/script injection, path traversal in city/profile names).
- Server-side request forgery, unsafe deserialisation, or dependency vulnerabilities with a realistic exploit path.
- Leakage of stack traces, local paths or configuration through HTTP responses; log injection through unvalidated fields.

**Out of scope**

- Accuracy of tariffs, subsidies, weather-derived yield or financial projections. These are estimates and are documented as such; report data errors as normal (non-security) issues.
- Denial of service by overwhelming a locally run server, or issues that require the attacker to already control the host/network.
- The default lack of authentication/TLS: this app is designed for local/private use (see below), not as a public multi-tenant service.
- Vulnerabilities in third-party packages without a practical exploit path in this codebase (report them upstream, or open an issue if a version bump is needed).

## Deployment Hardening Notes

- `python app.py` binds to `127.0.0.1:5001` with Flask's development server; keep it local, or place it behind an authenticated reverse proxy with TLS and rate limiting if you expose it to a network.
- Do not run with Flask debug mode enabled in shared or untrusted environments.
- The app keeps no database and stores no user accounts. Request payloads may be written to `logs/api.log` on server errors; rotate or remove `logs/` as appropriate for your environment.
- The only outbound network call in the project is `stage1_fetch_weather.py` to the NASA POWER API (`https://power.larc.nasa.gov`). The API and dashboard make no outbound requests.
- Keep dependencies current using the pinned ranges in `requirements.txt`; CI (`.github/workflows/test.yml`) runs the test suite on Python 3.11 for every push and pull request.
- Never commit `.env` files, credentials or `logs/`; generated data under `data/raw/` and `data/processed/` is ignored by default.

## Security Design Summary

- All ROI inputs are validated server-side with allow-listed fields, strict JSON number checks (booleans rejected), finite-number checks and explicit bounds; failures return `422` with field-level messages.
- Unexpected exceptions return a generic `500` payload; tracebacks are logged server-side only.
- City selection is matched against configured site keys; there is no filesystem path built from raw user input for profiles.
- The dashboard is rendered from a fixed template with no external scripts, and API responses are serialised with Flask's `jsonify`.
- Numeric code avoids overflow: IRR uses bounded bisection and returns `null` when no sign change exists.
