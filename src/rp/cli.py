import argparse
import json
import runpy
import subprocess
import sys
from pathlib import Path

from dotenv import load_dotenv

from rp.config import ROOT, Settings
from rp.index import Index, load_embeddings

EVALS = ROOT / "evals"


def main(argv: list[str] | None = None) -> int:
    # Export .env so LangSmith tracing and Chainlit see the same settings as Settings().
    load_dotenv(ROOT / ".env", override=False)
    parser = argparse.ArgumentParser(prog="rp", description="arxiv RAG research assistant")
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="ingest arxiv ids, arxiv URLs or local PDFs")
    ingest.add_argument("refs", nargs="+")
    ingest.add_argument("--id", dest="arxiv_id", help="arxiv id for a single local PDF")

    seed = sub.add_parser("seed", help="copy the 9 seed papers into tests/fixtures/corpus and "
                                       "ingest them")
    seed.add_argument("--from", dest="source", type=Path, default=None)
    seed.add_argument("--no-ingest", action="store_true")

    db = sub.add_parser("db", help="database tasks").add_subparsers(dest="db_cmd", required=True)
    db.add_parser("init", help="create Chainlit and LangGraph checkpoint tables")

    evals = sub.add_parser("evals", help="eval set tasks").add_subparsers(
        dest="evals_cmd", required=True)
    evals.add_parser("draft", help="Claude drafts cases into evals/drafts.jsonl")
    evals.add_parser("approve", help="copy approved drafts into evals/golden.jsonl")
    evals.add_parser("push", help="upload golden.jsonl as LangSmith dataset rp-golden")
    evals.add_parser("baseline", help="promote the latest eval results to evals/baseline.json")

    sub.add_parser("chat", help="start the Chainlit chat UI")

    args = parser.parse_args(argv)
    settings = Settings()

    match args.command:
        case "ingest":
            if args.arxiv_id and len(args.refs) != 1:
                parser.error("--id applies to exactly one input")
            return _ingest(settings, args.refs, args.arxiv_id)
        case "seed":
            return _seed(settings, args.source, ingest=not args.no_ingest)
        case "db":
            return _db_init(settings)
        case "evals":
            return _evals(settings, args.evals_cmd)
        case "chat":
            return _chat(settings)
    return 2


def _ingest(settings: Settings, refs: list[str], arxiv_id: str | None = None) -> int:
    from rp.ingest.pipeline import ingest_all

    index = Index(settings.data_dir, load_embeddings(settings.embedding_model))
    return ingest_all(refs, index, settings.data_dir / "papers", explicit_id=arxiv_id,
                      chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap)


def _seed(settings: Settings, source: Path | None, ingest: bool) -> int:
    from rp.ingest.fetch import download_pdf
    from rp.seed import CORPUS_DIR, DEFAULT_SOURCE, collect_seed_corpus

    paths = collect_seed_corpus(
        source or DEFAULT_SOURCE, CORPUS_DIR,
        download=lambda arxiv_id, dest: download_pdf(f"https://arxiv.org/pdf/{arxiv_id}", dest),
    )
    print(f"seed corpus: {len(paths)} PDFs in {CORPUS_DIR}")
    return _ingest(settings, [str(p) for p in paths]) if ingest else 0


def _db_init(settings: Settings) -> int:
    import psycopg
    from langgraph.checkpoint.postgres import PostgresSaver

    with psycopg.connect(settings.database_url, autocommit=True) as conn:
        conn.execute((ROOT / "migrations" / "chainlit.sql").read_text())  # type: ignore[arg-type]
    with PostgresSaver.from_conn_string(settings.database_url) as saver:
        saver.setup()
    print("database ready: chainlit tables + langgraph checkpoints")
    return 0


def _evals(settings: Settings, cmd: str) -> int:
    from rp.evalset import approve_drafts, load_cases

    if cmd == "draft":
        runpy.run_path(str(EVALS / "synthesize.py"), run_name="__main__")
    elif cmd == "approve":
        n = approve_drafts(EVALS / "drafts.jsonl", EVALS / "golden.jsonl")
        print(f"approved {n} cases into {EVALS / 'golden.jsonl'}")
    elif cmd == "push":
        if settings.langsmith_api_key is None:
            print("LANGSMITH_API_KEY is not set")
            return 1
        from langsmith import Client

        client = Client(api_key=settings.langsmith_api_key.get_secret_value())
        name = "rp-golden"
        if client.has_dataset(dataset_name=name):
            old = [e.id for e in client.list_examples(dataset_name=name)]
            if old:
                client.delete_examples(old)
        else:
            client.create_dataset(name, description="arxiv-research golden eval set")
        cases = load_cases(EVALS / "golden.jsonl")
        client.create_examples(dataset_name=name, examples=[
            {"inputs": {"turns": c.turns},
             "outputs": {"answer": c.reference_answer,
                         "expected": [e.model_dump() for e in c.expected]},
             "metadata": {"id": c.id, "type": c.type, "notes": c.notes}}
            for c in cases
        ])
        print(f"pushed {len(cases)} examples to LangSmith dataset {name}")
    elif cmd == "baseline":
        sys.path.insert(0, str(ROOT))
        from evals.gate import BASELINE, RESULTS_DIR, latest_results

        results = latest_results(RESULTS_DIR)
        if results is None:
            print(f"no results in {RESULTS_DIR}")
            return 1
        BASELINE.write_text(json.dumps({"source": results.get("timestamp"),
                                        "metrics": results["metrics"]}, indent=2) + "\n")
        print(f"baseline <- {results.get('timestamp')}: {results['metrics']}")
    return 0


def _chat(settings: Settings) -> int:
    missing = [name for name, value in [
        ("CHAINLIT_AUTH_SECRET", settings.chainlit_auth_secret),
        ("APP_USERNAME", settings.app_username),
        ("APP_PASSWORD", settings.app_password),
    ] if not value]
    if missing:
        print(f"set {', '.join(missing)} in .env (see .env.example)")
        return 1
    app = Path(__file__).parent / "ui" / "app.py"
    # Chainlit reads .env and .chainlit/config.toml from its working directory.
    return subprocess.call([sys.executable, "-m", "chainlit", "run", str(app)], cwd=ROOT)


if __name__ == "__main__":
    sys.exit(main())
