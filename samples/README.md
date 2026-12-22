# Samples

```bash
pip install agent-framework-diffbot agent-framework-openai
export DIFFBOT_API_TOKEN=...   # https://app.diffbot.com
export OPENAI_API_KEY=...

python research_agent.py "What has Diffbot announced lately?"
python company_lookup.py "Find private software companies in Germany with 50-500 employees"
```

- `research_agent.py`: an agent with all six default tools.
- `company_lookup.py`: an agent restricted to organization, person and news search.

Any function-calling Agent Framework chat client works; the OpenAI client is just an example.
