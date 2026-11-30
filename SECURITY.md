# Security policy

## Supported versions

Security fixes go to the latest release on `main`.

## Reporting a vulnerability

Please report vulnerabilities privately through GitHub's
[private vulnerability reporting](https://github.com/abdullahkhan-data/llm-capacity-planner/security/advisories/new)
rather than in a public issue. Include steps to reproduce and the affected version. Expect an
acknowledgement within 7 days.

## Security-relevant design

- **No network access by default.** The planner reads bundled data and local files. The only
  outbound call is the opt-in `hf:org/name` model reference, which fetches a public `config.json`
  from `huggingface.co` over HTTPS with a timeout and a validated repo id. The HTTP API never
  fetches anything: it accepts bundled model ids or an inline config.
- **The calculator runs entirely in the browser.** A pasted `config.json` is parsed locally and
  never uploaded.
- **Generated manifests** default to non-root containers, no privilege escalation, all
  capabilities dropped, `RuntimeDefault` seccomp, Secret references (never inline tokens) and
  disabled vLLM usage telemetry. Review them, and pin the serving image by digest, before applying
  them to a cluster.
- **Supply chain.** Dependencies are locked in `uv.lock` and audited in CI with `pip-audit`.
  Dependabot updates Python packages, Actions and the Docker base image. Ruff's `S`
  (bandit-equivalent) rules run on every commit, and the pre-commit config includes gitleaks.
- The container image runs as an unprivileged user (UID 10001).
