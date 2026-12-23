import argparse
import json
import logging
import sys
import re
from pathlib import Path

import yaml

from hcal_kb.arcadedb import ArcadeDB
from hcal_kb.config import load_settings, load_sources
from hcal_kb.crawler import (
    CrawlManifest,
    CrawlSettings,
    Source,
    crawl_source,
)
from hcal_kb.extract import get_client
from hcal_kb.pipeline import process_documents
from hcal_kb.prepare import prepare_documents
from hcal_kb.retrieval import search_chunks
from hcal_kb.qa import answer_question


def print_answer(result):
    print(result["question"])
    print()
    print(result["answer"])

    sources = result.get("sources", [])
    if not sources:
        print("\nNo supporting documents were found.")
        return

    sources = result.get("sources", [])
    if not sources:
        print("\nNo supporting documents were found.")
        return

    # Group chunks by document URL.
    grouped = {}

    for source in sources:
        url = source.get("document_url")
        title = source.get("document_title") or "Untitled document"

        key = url or title

        if key not in grouped:
            grouped[key] = {
                "title": title,
                "url": url,
                "source_ids": [],
            }

        grouped[key]["source_ids"].append(
            source.get("source_id", "?")
        )

    print("\nEvidence")
    print("--------")

    for document in grouped.values():
        ids = ", ".join(
            f"[{source_id}]"
            for source_id in document["source_ids"]
        )

        print(f"\n{document['title']} {ids}")

        if document["url"]:
            print(f"  {document['url']}")



def enrich_relationships(database, relationships):
    """Add readable source and target entity details to relationships."""
    for relationship in relationships:
        for direction, rid_field in (
            ("source", "@out"),
            ("target", "@in"),
        ):
            rid = relationship.get(rid_field)

            # Only accept valid ArcadeDB record IDs.
            if not isinstance(rid, str) or not re.fullmatch(
                r"#\d+:\d+", rid
            ):
                continue

            entities = database.query(
                f"SELECT name, entity_type FROM {rid}"
            )

            if not entities:
                continue

            entity = entities[0]
            relationship[f"{direction}_name"] = entity.get("name")
            relationship[f"{direction}_type"] = entity.get(
                "entity_type"
            )

    return relationships


def main():
    parser = argparse.ArgumentParser(description="HCAL Ops KB POC")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("config-check")
    subparsers.add_parser("test-llm")
    subparsers.add_parser("test-embeddings")
    subparsers.add_parser("db-init")
    subparsers.add_parser("prepare")

    crawl_parser = subparsers.add_parser("crawl", help="Crawl the configured web sources")
    crawl_parser.add_argument("--config", default="config/sources.yaml")

    process_parser = subparsers.add_parser("process", help="Extract the entities and relationships using the configured LLM, and store them in the database")
    process_parser.add_argument("--no-llm", action="store_true")

    inspect_parser = subparsers.add_parser("inspect")
    inspect_parser.add_argument("--type", default="Document")
    inspect_parser.add_argument("--limit", type=int, default=20)

    search_parser = subparsers.add_parser("search", help="Search the knowledge",)
    search_parser.add_argument("query")
    search_parser.add_argument("--limit", type=int, default=5)

    ask_parser = subparsers.add_parser("ask", help="Answer a question using retrieved documentation from the knowledge base",)
    ask_parser.add_argument("question")
    ask_parser.add_argument("--limit", type=int, default=5)
    ask_parser.add_argument(
        "--json",
        action="store_true",
        help="Output the raw JSON response",
    )

    args = parser.parse_args()
    settings = load_settings()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    if args.command == "config-check":
        print(json.dumps({
            "arcadedb_url": settings.arcadedb_url,
            "database": settings.arcadedb_database,
            "litellm_configured": bool(
                settings.litellm_base_url and settings.litellm_api_key
            ),
            "sso_cookie_file_configured": bool(settings.sso_cookie_file),
            "embedding_dimensions": settings.embedding_dimensions,
            "data_dir": str(settings.data_dir),
        }, indent=2))
    elif args.command == "test-llm":
        client = get_client(settings)
        result = client.chat.completions.create(
            model=settings.chat_model,
            messages=[{"role": "user", "content": "Reply with exactly: OK"}],
            temperature=0,
        )
        print(result.choices[0].message.content)
    elif args.command == "test-embeddings":
        client = get_client(settings)
        result = client.embeddings.create(
            model=settings.embedding_model,
            input=["passage: HCAL detector operations test"],
        )
        vector = result.data[0].embedding
        print(f"Embedding dimensions: {len(vector)}")
        if len(vector) != settings.embedding_dimensions:
            raise SystemExit("Configured embedding dimensions do not match")
    elif args.command == "db-init":
        ArcadeDB(settings).init_schema(settings.embedding_dimensions)
        print("ArcadeDB schema initialized")
    elif args.command == "crawl":
        db = ArcadeDB(settings)
        manifest = CrawlManifest(db)
        manifest.initialize()
        
        crawl_settings = CrawlSettings(
            cookie_file=Path(settings.sso_cookie_file),
            data_dir=Path(settings.data_dir),
            delay=settings.crawl_delay_seconds,
            timeout=settings.crawl_timeout_seconds,
            max_pages=settings.max_pages,
        )
        
        config = yaml.safe_load(
            Path(args.config).read_text()
        )
        
        for item in config["sources"]:
            source = Source(
                name=item["name"],
                enabled=item.get("enabled", False),
                start_url=item["start_url"],
                allowed_hosts=tuple(item["allowed_hosts"]),
                allowed_paths=tuple(item["allowed_paths"]),
                auth_hosts=tuple(item.get("auth_hosts", [])),
            )
        
            count = crawl_source(
                source,
                crawl_settings,
                manifest,
            )
        
            print(f"{source.name}: {count} documents stored")
    elif args.command == "prepare":
        database = ArcadeDB(settings)
        count = prepare_documents(settings, database)
        print(f"Documents prepared: {count}")
    elif args.command == "process":
        # no-llm option means skipping entity and relationship extraction via LLM
        # text embeddings are still generated
        count = process_documents(settings, not args.no_llm)
        print(f"Documents processed: {count}")
    elif args.command == "inspect":
        database = ArcadeDB(settings)
        rows = database.inspect(args.type, args.limit)
        if args.type.upper() == "RELATED_TO":
            rows = enrich_relationships(database, rows)
        print(json.dumps(rows, indent=2, ensure_ascii=False, default=str))
    elif args.command == "search":
        results = search_chunks(
            settings,
            args.query,
            limit=args.limit,
        )
        print(json.dumps({
            "query": args.query,
            "count": len(results),
            "results": results,
        }, indent=2, ensure_ascii=False, default=str))
    elif args.command == "ask":
        result = answer_question(
            settings,
            args.question,
            limit=args.limit,
        )
        if args.json:
            print(json.dumps(
                result,
                indent=2,
                ensure_ascii=False,
                default=str,
            ))
        else:
            print_answer(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
