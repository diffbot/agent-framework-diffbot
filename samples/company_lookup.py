"""Company lookup agent using only the Knowledge Graph search tools.

Install:  pip install agent-framework-diffbot agent-framework-openai
Env vars: DIFFBOT_API_TOKEN, OPENAI_API_KEY
Run:      python samples/company_lookup.py "Find private software companies in Germany with 50-500 employees"
"""

import asyncio
import sys

from agent_framework import Agent
from agent_framework.openai import OpenAIChatClient

from agent_framework_diffbot import DiffbotTools

KG_TOOLS = {"diffbot_search_organizations", "diffbot_search_people", "diffbot_search_news"}


async def main(question: str) -> None:
    async with DiffbotTools(max_results=5) as diffbot:
        agent = Agent(
            client=OpenAIChatClient(model="gpt-4.1"),
            instructions="Answer company questions using only the Diffbot Knowledge Graph tools.",
            tools=[t for t in diffbot.tools() if t.name in KG_TOOLS],
        )
        print(await agent.run(question))


if __name__ == "__main__":
    asyncio.run(main(" ".join(sys.argv[1:]) or "Tell me about Diffbot: size, leadership, and recent news."))
