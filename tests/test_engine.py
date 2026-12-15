"""Unit tests for OrbitalMemoryStore: surprisal gating, persistence, retirements, multi-hop, morphology, abstention."""
from __future__ import annotations

from pathlib import Path

from orbital_memory.engine import (
    OrbitalConfig,
    OrbitalMemoryStore,
    light_stem,
)


def test_surprisal_gating_dedup_and_sqlite_hydration(tmp_path: Path) -> None:
    db = tmp_path / "sess.sqlite"
    cfg = OrbitalConfig()
    store = OrbitalMemoryStore(cfg, db)

    # Repeated generic boilerplate should be deduplicated cleanly after first scan
    boilerplate = "\n".join(
        f"Item {i}: We should make sure the team is ready and can work well together every day."
        for i in range(40)
    )
    needle = "Deployment service ledger-worker listens on gRPC port 9473 in eu-west-2."
    doc = boilerplate + "\n" + needle + "\n" + boilerplate

    written = store.ingest_text(doc, turn_idx=0, role="user", turn_key="doc:0")
    assert written >= 1
    assert written < 10  # boilerplate rejected/deduped, rare needle stored

    # Idempotent turn_key skips re-ingestion
    assert store.ingest_text(doc, turn_idx=0, role="user", turn_key="doc:0") == 0

    recalled = store.select("What gRPC port does ledger-worker listen on?")
    assert any("9473" in r.text for r in recalled)

    # Cold restart hydration from SQLite WAL file preserves records & postings
    store.close()
    reloaded = OrbitalMemoryStore(cfg, db)
    try:
        recalled2 = reloaded.select("ledger-worker gRPC port")
        assert any("9473" in r.text for r in recalled2)
        assert reloaded.storage_stats()["records"] == written
    finally:
        reloaded.close()


def test_variable_config_and_prose_retirements(tmp_path: Path) -> None:
    store = OrbitalMemoryStore(OrbitalConfig(), tmp_path / "retire.sqlite")
    try:
        # 1. Variable reassignment
        store.ingest_text("MAX_RETRIES = 3", turn_idx=0, role="user")
        store.ingest_text("MAX_RETRIES = 7", turn_idx=1, role="user")

        # 2. Structured config key override
        store.ingest_text("deadlock_timeout_s: 14", turn_idx=2, role="user")
        store.ingest_text("deadlock_timeout_s: 45", turn_idx=3, role="user")

        # 3. Natural-language state change with explicit update cue
        store.ingest_text("Northwind Electric quoted $1,890 for the panel upgrade.", turn_idx=4, role="user")
        store.ingest_text("Updated final invoice from Northwind Electric came in at $1,425.", turn_idx=5, role="user")

        # Variable query should retrieve updated value & mark predecessor superseded
        v_recs = store.select("What is MAX_RETRIES?")
        assert any("MAX_RETRIES = 7" in r.text for r in v_recs)
        old_var = [r for r in v_recs if "MAX_RETRIES = 3" in r.text]
        if old_var:
            assert old_var[0].retired_by is not None

        # Config override check
        c_recs = store.select("What is the current deadlock_timeout_s?")
        assert any("45" in r.text for r in c_recs)
        block = store.format_recall_block(c_recs, mode="multiturn")
        assert "45" in block

        # Prose update check + history check
        p_recs = store.select("What was the Northwind Electric panel upgrade amount?")
        assert any("1,425" in r.text for r in p_recs)

        h_recs = store.select("What was the original initial Northwind Electric quote?")
        texts = "\n".join(r.text for r in h_recs)
        assert "1,890" in texts
        assert "1,425" in texts
        h_block = store.format_recall_block(h_recs, mode="multiturn")
        assert "SUPERSEDED" in h_block
        assert "UPDATED" in h_block
    finally:
        store.close()


def test_additive_multivalue_facts_not_falsely_retired(tmp_path: Path) -> None:
    """Additive facts sharing an entity must NOT retire each other (no hardcoded special cases)."""
    store = OrbitalMemoryStore(OrbitalConfig(), tmp_path / "additive.sqlite")
    try:
        store.ingest_text("One of the verification codes for beacon-7 is 30646.", turn_idx=0)
        store.ingest_text("Another verification code for beacon-7 is 88597.", turn_idx=1)
        store.ingest_text("An additional verification code for beacon-7 is 77564.", turn_idx=2)

        recs = store.select("List all verification codes for beacon-7")
        joined = "\n".join(r.text for r in recs)
        assert "30646" in joined
        assert "88597" in joined
        assert "77564" in joined
        assert all(r.retired_by is None for r in recs)
    finally:
        store.close()


def test_multihop_variable_and_entity_chains(tmp_path: Path) -> None:
    store = OrbitalMemoryStore(OrbitalConfig(), tmp_path / "multihop.sqlite")
    try:
        store.ingest_text("VAR_ALPHA = 51920", turn_idx=0)
        store.ingest_text("VAR_BRAVO = VAR_ALPHA", turn_idx=1)
        store.ingest_text("VAR_CHARLIE = VAR_BRAVO", turn_idx=2)
        store.ingest_text("VAR_DELTA = VAR_CHARLIE", turn_idx=3)

        recs = store.select("Find all variables connected to 51920")
        joined = "\n".join(r.text for r in recs)
        for sym in ("VAR_ALPHA", "VAR_BRAVO", "VAR_CHARLIE", "VAR_DELTA"):
            assert sym in joined

        # 2-hop entity chain
        store.ingest_text("Elena Rostova leads Project Kestrel.", turn_idx=4)
        store.ingest_text("Project Kestrel operates its calibration lab in Tampere.", turn_idx=5)
        qa_recs = store.select("Which city hosts the calibration lab for Elena Rostova's project?")
        qa_joined = "\n".join(r.text for r in qa_recs)
        assert "Project Kestrel" in qa_joined
        assert "Tampere" in qa_joined
    finally:
        store.close()


def test_morphological_stem_resilience_and_abstention(tmp_path: Path) -> None:
    assert light_stem("configured") == light_stem("configuration")
    assert light_stem("retries") == light_stem("retried")

    store = OrbitalMemoryStore(OrbitalConfig(), tmp_path / "morph.sqlite")
    try:
        store.ingest_text(
            "The scheduler configuration enables exponential backoff after 5 consecutive retries.",
            turn_idx=0,
        )
        # Query uses morphological variants ("configured", "retrying") rather than exact surface forms
        recs = store.select("How is the scheduler configured when retrying failures?")
        assert len(recs) == 1
        assert "exponential backoff" in recs[0].text

        # Completely unrelated query must abstain cleanly (empty list, not random filler)
        unrelated = store.select("What is the orbital inclination of Jupiter's moon Europa?")
        assert unrelated == []
    finally:
        store.close()


def test_word_frequency_summary(tmp_path: Path) -> None:
    store = OrbitalMemoryStore(OrbitalConfig(), tmp_path / "freq.sqlite")
    try:
        text = " ".join(["saffron"] * 12 + ["cobalt"] * 8 + ["marble"] * 5 + ["granite"] * 2)
        store.ingest_text(text, turn_idx=0, update_word_freq=True)
        store.refresh_frequency_summary(turn_idx=0)
        recs = store.select("What are the top 3 most frequent words?")
        assert len(recs) == 1
        assert recs[0].is_summary is True
        assert "saffron (12)" in recs[0].text
        assert "cobalt (8)" in recs[0].text
    finally:
        store.close()
