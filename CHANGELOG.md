# Changelog

## 0.1.0 (unreleased)

- Six default read-only `FunctionTool`s via `DiffbotTools(...).tools()`: `diffbot_web_search`, `diffbot_extract`,
  `diffbot_search_organizations`, `diffbot_search_people`, `diffbot_search_news`, `diffbot_ask`.
- Opt-in raw DQL tool `diffbot_dql` via `tools(include_dql=True)`.
- Auth: explicit `api_token=`, then an optional `.env` file (`env_file_path`), then `DIFFBOT_API_TOKEN`, resolved with
  Agent Framework's `load_settings`. No credential-file fallback.
- The Diffbot API token is redacted (`token=***`) from `httpx` request log lines.
- Structured searches build escaped DQL; errors map to token-free `ToolExecutionException`s.
- News search covers Diffbot's full article archive when `since` or `until` is more than 150 days old, and reports
  query rewrites as `note`.
- Every tool keeps its output within `max_content_chars`; the standalone factories enforce the same limits as
  `DiffbotTools`.
- Missing result lists and empty answers are errors, not empty results. Past jobs are reported as `pastEmployments`.
- Default timeout of 60 seconds with one retry.
- `diffbot_extract` rejects malformed, credentialed and non-public URLs.
