"""Try the running MCP server over Streamable HTTP: list the tools, search the documents, run one SQL query and one
forbidden one. save_report is not called: it writes a file, and only a human-approved report may be saved (the tests
and the MCP Inspector cover it).

Start the server first:  uv run python -m src.mcp_server.server
Then:                    uv run python -m src.mcp_server.check [--url http://127.0.0.1:8001/mcp]
"""
import argparse
import asyncio

from fastmcp import Client

from src.core.config import settings

QUESTION = "How can indirect prompt injection be mitigated?"
RISKS_SQL = "SELECT id, name FROM owasp_llm_risks ORDER BY id"


async def check(url: str) -> dict:
    async with Client(url, timeout=120) as client:  # seconds per request: a cold search on a slow CPU takes a while
        tools = await client.list_tools()
        passages = await client.call_tool("search_documents", {"query": QUESTION})
        risks = await client.call_tool("query_sql", {"sql": RISKS_SQL})
        refused = await client.call_tool("query_sql", {"sql": "DELETE FROM incidents"}, raise_on_error=False)
    return {"tools": tools, "passages": passages.structured_content["result"], "risks": risks.structured_content,
            "refused": refused}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default=f"http://{settings.mcp_host}:{settings.mcp_port}/mcp")
    got = asyncio.run(check(parser.parse_args().url))
    print("Tools:")
    for tool in got["tools"]:
        print(f"  {tool.name:<17} read-only={tool.annotations.readOnlyHint}")
    print(f"\nsearch_documents({QUESTION!r}):")
    for p in got["passages"]:
        print(f"  {p['score']:.3f}  {p['title']}, p. {p['page_start']}-{p['page_end']}  {p['section']}")
    print(f"\nquery_sql({RISKS_SQL!r}): {got['risks']['row_count']} rows")
    for row in got["risks"]["rows"]:
        print("  ", *row)
    print(f"\nquery_sql('DELETE FROM incidents'): isError={got['refused'].is_error}, "
          f"{got['refused'].content[0].text!r}")


if __name__ == "__main__":
    main()
