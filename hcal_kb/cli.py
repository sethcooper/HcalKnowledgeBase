import argparse
import json
import logging
import sys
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


def main():
    parser = argparse.ArgumentParser(description="HCAL Ops KB POC")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("config-check")
    subparsers.add_parser("test-llm")
    subparsers.add_parser("test-embeddings")
    subparsers.add_parser("db-init")
    subparsers.add_parser("prepare")

    crawl_parser = subparsers.add_parser("crawl")
    crawl_parser.add_argument("--config", default="config/sources.yaml")

    process_parser = subparsers.add_parser("process")
    process_parser.add_argument("--no-llm", action="store_true")

    inspect_parser = subparsers.add_parser("inspect")
    inspect_parser.add_argument("--type", default="Document")
    inspect_parser.add_argument("--limit", type=int, default=20)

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
        rows = ArcadeDB(settings).inspect(args.type, args.limit)
        print(json.dumps(rows, indent=2, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
