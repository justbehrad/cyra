# Changelog

## 0.1.0 - 2026-07-23

- Initial universal provider interface.
- Intelligent routing, fallback, memory, semantic caching, guardrails, cost
  controls, telemetry, structured output, workflows, CLI, and playground.
- Mock providers, golden datasets, benchmark runner, and plugin discovery.
- Expanded offline unit and mock-transport coverage to 90%+ branch coverage,
  enforced in local test configuration and the Python 3.10–3.13 CI matrix.
- Added credential-free PyPI Trusted Publishing through a tag-triggered,
  isolated GitHub Actions release workflow.
- Published distribution name is `cyra-ai`; the Python import remains `cyra`
  because the existing PyPI project named `cyra` belongs to another package.
- Fixed workflow condition validation so unsupported comparison operators are
  rejected when a workflow is built instead of only when it executes.
