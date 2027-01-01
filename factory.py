"""Run one synthetic issue through planning, patch preparation, and review."""

import argparse
import asyncio
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TypedDict

from guidance import retrieve

ISSUE = "Reject nonpositive orders and test the boundary."


class Run(TypedDict, total=False):
    issue: str
    guidelines: list[str]
    plan: list[str]
    patch: str
    acceptance_cases: list[tuple[int, bool]]
    checks: dict[str, bool]
    status: str


async def retrieve_via_mcp(query: str, use_qdrant: bool) -> list[str]:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    args = [str(Path(__file__).with_name("repository_mcp.py"))]
    if use_qdrant:
        args.append("--qdrant")
    server = StdioServerParameters(command=sys.executable, args=args)
    async with stdio_client(server) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            response = await session.call_tool("search_guidelines", {"query": query})
            if response.isError or response.structuredContent is None:
                raise RuntimeError("The repository MCP tool failed to search guidelines.")
            return response.structuredContent["guidelines"]


def prepare_patch(_: Run) -> dict:
    return {"patch": "- return quantity >= 0\n+ return quantity > 0"}


def prepare_acceptance_cases(_: Run) -> dict:
    # Fixture cases represent the issue author's negative, zero, and positive examples.
    return {"acceptance_cases": [(-1, False), (0, False), (1, True)]}


def check_candidate(state: Run) -> dict:
    cases = state["acceptance_cases"]
    base_passes = all((quantity >= 0) == expected for quantity, expected in cases)
    candidate_passes = all((quantity > 0) == expected for quantity, expected in cases)
    return {"checks": {"base_passes": base_passes, "candidate_passes": candidate_passes}}


def review(state: Run) -> dict:
    checks = state["checks"]
    ready = not checks["base_passes"] and checks["candidate_passes"]
    return {"status": "ready_for_review" if ready else "needs_work"}


def run(plain: bool = False, *, use_qdrant: bool = False, via_mcp: bool = False) -> Run:
    def plan(state: Run) -> dict:
        issue = state["issue"]
        if via_mcp:
            guidelines = asyncio.run(retrieve_via_mcp(issue, use_qdrant))
        else:
            guidelines = retrieve(issue, use_qdrant=use_qdrant)
        return {
            "guidelines": guidelines,
            "plan": [
                "Reject zero and negative quantities.",
                "Cover negative, zero, and positive quantities.",
            ],
        }

    state: Run = {"issue": ISSUE}
    if plain:
        state.update(plan(state))
        with ThreadPoolExecutor(max_workers=2) as executor:
            patch = executor.submit(prepare_patch, state)
            cases = executor.submit(prepare_acceptance_cases, state)
            patch_result, cases_result = patch.result(), cases.result()
        state.update(patch_result)
        state.update(cases_result)
        state.update(check_candidate(state))
        state.update(review(state))
        return state

    from langgraph.graph import END, START, StateGraph

    builder = StateGraph(Run)
    for stage in (plan, prepare_patch, prepare_acceptance_cases, check_candidate, review):
        builder.add_node(stage.__name__, stage)
    builder.add_edge(START, "plan")
    builder.add_edge("plan", "prepare_patch")
    builder.add_edge("plan", "prepare_acceptance_cases")
    builder.add_edge(["prepare_patch", "prepare_acceptance_cases"], "check_candidate")
    builder.add_edge("check_candidate", "review")
    builder.add_edge("review", END)
    return builder.compile().invoke(state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--plain", action="store_true", help="Run the fixture without LangGraph.")
    parser.add_argument("--qdrant", action="store_true", help="Use Qdrant hybrid retrieval.")
    parser.add_argument("--mcp", action="store_true", help="Fetch guidance from the local MCP server.")
    args = parser.parse_args()
    print(json.dumps(run(args.plain, use_qdrant=args.qdrant, via_mcp=args.mcp), indent=2))
