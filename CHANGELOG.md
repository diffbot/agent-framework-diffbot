# Changelog

## 0.1.0 (unreleased)

- Six default read-only `FunctionTool`s via `DiffbotTools(...).tools()`: `diffbot_web_search`, `diffbot_extract`,
  `diffbot_search_organizations`, `diffbot_search_people`, `diffbot_search_news`, `diffbot_ask`.
- Opt-in raw DQL tool `diffbot_dql` via `tools(include_dql=True)`.
- Auth: explicit `api_token=`, then an optional `.env` file (`env_file_path`), then `DIFFBOT_API_TOKEN`, resolved with
  Agent Framework's `load_settings`. No credential-file fallback.
- The Diffbot API token is redacted (`token=***`) from `httpx` request log lines.
- Structured searches build escaped DQL; errors map to token-free `ToolExecutionException`s.
