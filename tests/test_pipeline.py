from types import SimpleNamespace

from hcal_kb import pipeline


def test_process_documents_skips_documents_not_in_manifest(
    monkeypatch, tmp_path
):
    class FakeDatabase:
        def __init__(self, settings):
            pass

        def init_schema(self, dimensions):
            pass

    monkeypatch.setattr(pipeline, "ArcadeDB", FakeDatabase)
    monkeypatch.setattr(pipeline, "get_client", lambda settings: object())
    monkeypatch.setattr(
        pipeline,
        "successful_crawl_records",
        lambda database: [{"url": "https://twiki.cern.ch/good"}],
    )
    monkeypatch.setattr(
        pipeline,
        "load_documents",
        lambda directory: iter([
            {
                "url": "https://twiki.cern.ch/stale",
                "title": "Stale",
                "content_hash": "old",
                "text": "Must not be processed",
            }
        ]),
    )

    settings = SimpleNamespace(
        data_dir=tmp_path,
        embedding_dimensions=1024,
        chunk_size_chars=1000,
        chunk_overlap_chars=100,
    )

    assert pipeline.process_documents(settings, use_llm=False) == 0
