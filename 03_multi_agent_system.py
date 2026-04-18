"""
Script 3: Multi-Agent System with Tool Use
===========================================
Demonstrates: agentic design, tool calling, multi-step reasoning, and orchestration.

A research assistant composed of specialized agents that coordinate through
a shared message bus. Each agent has its own system prompt and toolset:

    - ResearcherAgent: searches and collects evidence
    - AnalystAgent:    computes, compares, and extracts structure
    - WriterAgent:     synthesizes a final, well-cited answer

The Orchestrator routes work and aggregates results.

Dependencies:
    pip install anthropic
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Callable

from anthropic import Anthropic


# ------------------------------- Tools ------------------------------------- #

def web_search(query: str) -> str:
    """Stub: replace with a real search API (Brave, Tavily, SerpAPI, ...)."""
    fake_db = {
        "python creator": "Python was created by Guido van Rossum in 1991.",
        "gdp france 2023": "France GDP in 2023 was approximately $3.03 trillion USD.",
        "gdp germany 2023": "Germany GDP in 2023 was approximately $4.46 trillion USD.",
    }
    for key, value in fake_db.items():
        if all(word in query.lower() for word in key.split()):
            return value
    return f"No results for: {query}"


def calculator(expression: str) -> str:
    """Evaluate a math expression safely."""
    try:
        # In production use a sandboxed evaluator (asteval, numexpr)
        return str(eval(expression, {"__builtins__": {}}, {}))
    except Exception as e:
        return f"Error: {e}"


TOOL_SCHEMAS = [
    {
        "name": "web_search",
        "description": "Search the web for factual information.",
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    },
    {
        "name": "calculator",
        "description": "Evaluate a mathematical expression.",
        "input_schema": {
            "type": "object",
            "properties": {"expression": {"type": "string"}},
            "required": ["expression"],
        },
    },
]

TOOL_REGISTRY: dict[str, Callable[..., str]] = {
    "web_search": web_search,
    "calculator": calculator,
}


# ------------------------------- Agents ------------------------------------ #

@dataclass
class Agent:
    name: str
    system_prompt: str
    tools: list[dict] = field(default_factory=list)
    model: str = "claude-opus-4-7"
    max_iterations: int = 5

    def __post_init__(self) -> None:
        self.client = Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

    def run(self, task: str) -> str:
        """Run an agentic loop until the model stops requesting tools."""
        messages: list[dict[str, Any]] = [{"role": "user", "content": task}]

        for _ in range(self.max_iterations):
            response = self.client.messages.create(
                model=self.model,
                max_tokens=1024,
                system=self.system_prompt,
                tools=self.tools,
                messages=messages,
            )

            if response.stop_reason == "end_turn":
                return "".join(b.text for b in response.content if b.type == "text")

            # Handle tool calls
            messages.append({"role": "assistant", "content": response.content})
            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    result = TOOL_REGISTRY[block.name](**block.input)
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result,
                    })
            messages.append({"role": "user", "content": tool_results})

        return "[max iterations reached]"


class Orchestrator:
    """Routes a user task through researcher → analyst → writer."""

    def __init__(self) -> None:
        self.researcher = Agent(
            name="Researcher",
            system_prompt="You gather facts. Use web_search aggressively. Return raw findings.",
            tools=TOOL_SCHEMAS,
        )
        self.analyst = Agent(
            name="Analyst",
            system_prompt="You compute and compare. Use calculator for arithmetic.",
            tools=TOOL_SCHEMAS,
        )
        self.writer = Agent(
            name="Writer",
            system_prompt="You synthesize findings into a clear, structured answer.",
        )

    def solve(self, user_question: str) -> str:
        print("→ Researcher gathering evidence...")
        findings = self.researcher.run(f"Research this question: {user_question}")

        print("→ Analyst processing...")
        analysis = self.analyst.run(
            f"Question: {user_question}\n\nEvidence:\n{findings}\n\n"
            "Extract numbers and compute any comparisons needed."
        )

        print("→ Writer composing final answer...")
        return self.writer.run(
            f"Question: {user_question}\n\nEvidence:\n{findings}\n\nAnalysis:\n{analysis}\n\n"
            "Write the final answer."
        )


if __name__ == "__main__":
    orch = Orchestrator()
    answer = orch.solve("How much larger is Germany's GDP than France's in 2023?")
    print("\n=== FINAL ANSWER ===\n" + answer)
