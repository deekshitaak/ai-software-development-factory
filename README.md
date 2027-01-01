# AI Software Development Factory

A small Python prototype that runs a sample issue through planning, patch preparation, acceptance checks, and review. The issue asks the order service to reject zero and negative quantities. Patch preparation and acceptance-case preparation run in parallel. The same cases detect a failure in the base rule and pass against the candidate rule.

```sh
python factory.py --plain
```

Install the dependencies for the LangGraph workflow and optional integrations.

```sh
python -m pip install -r requirements.txt
python factory.py
python factory.py --mcp --qdrant
python -m pytest
```

`--mcp` launches a local stdio server and routes the guideline lookup through its read-only `search_guidelines` tool. `--qdrant` indexes the version-controlled Markdown documents in an in-memory Qdrant collection and combines sparse term search with dense character-trigram search. The default search uses keyword overlap.

```sh
docker build -t factory-demo .
docker run --rm factory-demo
```

The plan, patch, and acceptance cases are deterministic fixtures. The Docker image runs the full demonstration in one container. The prototype has no live LLM, GitHub PR automation, separate per-commit containers, or measured benchmark results.
