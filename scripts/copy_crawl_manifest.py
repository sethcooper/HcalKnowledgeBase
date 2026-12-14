import argparse
from dataclasses import replace

from hcal_kb.config import load_settings
from hcal_kb.arcadedb import ArcadeDB
from hcal_kb.crawler import CrawlManifest, sql_literal


def main():
    parser = argparse.ArgumentParser(
        description="Copy successful crawl records between ArcadeDB databases"
    )
    parser.add_argument("--source", required=True)
    parser.add_argument("--target", required=True)
    args = parser.parse_args()

    if args.source == args.target:
        raise SystemExit("Source and target databases must be different")

    settings = load_settings()

    # Create independent settings objects.
    source_settings = replace(
        settings, arcadedb_database=args.source
    )
    target_settings = replace(
        settings, arcadedb_database=args.target
    )

    source_db = ArcadeDB(source_settings)
    target_db = ArcadeDB(target_settings)

    print(f"Reading from: {source_db.database}")
    print(f"Writing to:   {target_db.database}")

    # Initialize the manifest in the target database.
    CrawlManifest(target_db).initialize()

    # Read successful records from the source database.
    records = source_db.query(
        "SELECT url, raw_path FROM CrawlManifest "
        "WHERE status = 'success'"
    )

    print(f"Successful manifest records found: {len(records)}")

    if not records:
        raise SystemExit(
            "No successful records found in source. "
            "Check the source database name before proceeding."
        )

    copied = 0

    for record in records:
        url = record.get("url")
        raw_path = record.get("raw_path", "")

        if not url:
            continue

        target_db.command(
            "UPDATE CrawlManifest CONTENT {"
            f"'url': {sql_literal(url)}, "
            f"'raw_path': {sql_literal(raw_path)}, "
            "'status': 'success', "
            "'error': ''"
            "} UPSERT WHERE url = "
            f"{sql_literal(url)}"
        )

        copied += 1

    target_records = target_db.query(
        "SELECT url FROM CrawlManifest WHERE status = 'success'"
    )

    print(f"Manifest records copied: {copied}")
    print(f"Successful records in target database: {len(target_records)}")


if __name__ == "__main__":
    main()
