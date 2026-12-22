"""Research agent using all default Diffbot tools.

Install:  pip install agent-framework-diffbot agent-framework-openai
Env vars: DIFFBOT_API_TOKEN, OPENAI_API_KEY
Run:      python samples/research_agent.py "What has Diffbot announced lately?"
"""

import asyncio
import sys

from agent_framework import Agent
from agent_framework.openai import OpenAIChatClient

from agent_framework_diffbot import DiffbotTools


async def main(question: str) -> None:
    async with DiffbotTools() as diffbot:
        agent = Agent(
            client=OpenAIChatClient(model="gpt-4.1"),
            instructions=(
                "You are a research assistant. Use the Diffbot tools to search the web, read pages, "
                "and look up companies, people and news. Cite the URLs you used."
            ),
            tools=diffbot.tools(),
        )
        print(await agent.run(question))


if __name__ == "__main__":
    asyncio.run(main(" ".join(sys.argv[1:]) or "Who is the CEO of Diffbot, and what has the company announced lately?"))
