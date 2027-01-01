"""Expose fixture repository guidance as a read-only MCP tool over stdio."""

import argparse
from typing import TypedDict

from mcp.server.fastmcp import FastMCP

from guidance import retrieve


class SearchResult(TypedDict):
    guidelines: list[str]


def serve(use_qdrant: bool = False) -> None:
    server = FastMCP("fixture-repository")

    @server.tool()
    def search_guidelines(query: str) -> SearchResult:
        """Find relevant project guideline filenames for a fixture issue."""
        return {"guidelines": retrieve(query, use_qdrant=use_qdrant)}

    server.run(transport="stdio")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--qdrant", action="store_true", help="Use Qdrant hybrid retrieval.")
    serve(parser.parse_args().qdrant)
