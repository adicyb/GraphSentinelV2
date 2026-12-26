"""Phase 6.2.13 — Chronological Binary Auth Stream Cache Differential & Safety Tests."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from graphsentinel.graph.negative_sampler import CorruptionMode, NegativeSamplingStrategy
from graphsentinel.graph.sampler import HeteroNeighborSampler
from graphsentinel.graph.schema import ALL_RELATIONS, NODE_HOST, NODE_USER
from graphsentinel.graph.temporal_tracker import TemporalGraphTracker
from graphsentinel.models.gnn_base import TripartiteEventScoringHead
from graphsentinel.models.graphsage import HeteroGraphSAGE
from graphsentinel.schema.enums import SplitPartition
from graphsentinel.schema.events import AuthEvent
from graphsentinel.training.pipeline import PipelineConfig, TemporalTrainingDataPipeline
from graphsentinel.training.stream import ChronologicalEventIterator
from graphsentinel.training.stream_cache import (
    CACHE_SCHEMA_VERSION,
    LOGON_SHARD_DTYPE,
    PARTITION_WINDOWS,
    BinaryEventBatchIterator,
    build_d4_event_shards,
)
from graphsentinel.training.validator import ValidationEvaluator
from graphsentinel.utils.chronological import (
    TEST_END_TIME,
    TEST_START_TIME,
    TRAIN_END_TIME,
    TRAIN_START_TIME,
    VAL_END_TIME,
    VAL_START_TIME,
)


def _canonical_hash(records: list[tuple[int, AuthEvent]]) -> str:
    h = hashlib.sha256()
    for ln, ev in records:
        h.update(
            f"{ln}|{ev.time}|{ev.src_user}|{ev.src_computer}|{ev.dst_computer}\n".encode("utf-8")
        )
    return h.hexdigest()


def _write_mixed_lanl_gz(path: Path) -> list[str]:
    """Create synthetic auth.txt.gz covering boundaries, duplicates, and malformed lines."""
    lines = [
        # Malformed lines before & within train
        "",
        "bad,line,only,four,fields",
        "0,U0@D,,H0,H1,Kerberos,Network,LogOn,Success",
        "-5,U0@D,U0@D,H0,H1,Kerberos,Network,LogOn,Success",
        # Valid t=0 LogOn + duplicates + chunk-spanning same-timestamp events + non-LogOn
        f"{TRAIN_START_TIME},U0@D,U0@D,H0,H1,Kerberos,Network,LogOn,Success",
        f"{TRAIN_START_TIME},U0@D,U0@D,H0,H1,Kerberos,Network,LogOn,Success",  # exact duplicate
        f"{TRAIN_START_TIME},U1@D,U1@D,H0,H2,Kerberos,Network,LogOff,Success",  # non-LogOn filtered
        f"{TRAIN_START_TIME},U2@D,U2@D,H2,H1,NTLM,Network,LogOn,Fail",
        f"{TRAIN_START_TIME},U3@D,U3@D,H1,H3,Kerberos,Network,LogOn,Success",
        # Many same-timestamp events spanning chunk_rows=4 boundary
        f"{TRAIN_START_TIME + 10},U0@D,U0@D,H0,H1,Kerberos,Network,LogOn,Success",
        f"{TRAIN_START_TIME + 10},U1@D,U1@D,H1,H2,Kerberos,Network,LogOn,Success",
        f"{TRAIN_START_TIME + 10},U2@D,U2@D,H2,H3,Kerberos,Network,LogOn,Success",
        f"{TRAIN_START_TIME + 10},U3@D,U3@D,H3,H0,Kerberos,Network,LogOn,Success",
        f"{TRAIN_START_TIME + 10},U4@D,U4@D,H0,H4,Kerberos,Network,LogOn,Success",
        # Boundary record at TRAIN_END_TIME - 1
        f"{TRAIN_END_TIME - 1},U4@D,U4@D,H4,H1,Kerberos,Network,LogOn,Success",
        # Validation boundary record + cold-start VAL-only entities
        f"{VAL_START_TIME},VAL_ONLY_U@D,VAL_ONLY_U@D,VAL_H0,H1,Kerberos,Network,LogOn,Success",
        f"{VAL_START_TIME + 5},U0@D,U0@D,H1,VAL_H1,Kerberos,Interactive,TGS,Success",
        f"{VAL_START_TIME + 5},VAL_U2@D,VAL_U2@D,VAL_H1,VAL_H2,Kerberos,Network,LogOn,Success",
        f"{VAL_END_TIME - 1},VAL_U3@D,VAL_U3@D,VAL_H0,VAL_H2,Kerberos,Network,LogOn,Success",
        # Test boundary record + cold-start TEST-only entities
        f"{TEST_START_TIME},TEST_ONLY_U@D,TEST_ONLY_U@D,TEST_H0,H1,Kerberos,Network,LogOn,Success",
        f"{TEST_END_TIME - 1},TEST_U2@D,TEST_U2@D,TEST_H1,VAL_H0,Kerberos,Network,LogOn,Success",
        # Out-of-D4 upper bound record (must be excluded cleanly)
        f"{TEST_END_TIME},POST_D4_U@D,POST_D4_U@D,POST_H0,POST_H1,Kerberos,Network,LogOn,Success",
    ]
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for line in lines:
            f.write(line + "\n")
    return lines


def test_binary_cache_differential_parity_slices_and_vocab_isolation(tmp_path: Path) -> None:
    """Verify exact decoded parity, partition boundaries, slices, chunk carry, and vocab fence."""
    assert LOGON_SHARD_DTYPE.itemsize == 24
    auth_gz = tmp_path / "auth.txt.gz"
    _write_mixed_lanl_gz(auth_gz)

    cache_dir = tmp_path / "cache"
    summary = build_d4_event_shards(auth_gz, cache_dir, chunk_rows=4, verify_source=True)
    assert summary.build_elapsed_sec >= 0.0
    assert summary.split_counts == {"train": 10, "validation": 3, "test": 2}

    manifest = json.loads((cache_dir / "vocab_manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == CACHE_SCHEMA_VERSION
    assert manifest["endianness"] == "little"
    assert manifest["dtype_bytes"] == 24
    assert "POST_D4_U@D" not in manifest["users"]
    assert "POST_H0" not in manifest["hosts"]

    for split_name, (min_t, max_t) in PARTITION_WINDOWS.items():
        raw_records = list(
            ChronologicalEventIterator(
                auth_gz, min_time=min_t, max_time=max_t, enforce_chronological=True
            )
        )
        bin_it = BinaryEventBatchIterator(
            cache_dir, split=split_name, chunk_rows=4, verify_checksum=True
        )
        assert bin_it.count_eligible_events() == len(raw_records)

        # Repeated iteration yields identical canonical SHA-256 and exact fields
        bin_records_1 = list(bin_it)
        bin_records_2 = list(bin_it)
        assert _canonical_hash(bin_records_1) == _canonical_hash(raw_records)
        assert _canonical_hash(bin_records_2) == _canonical_hash(raw_records)

        # Exact timestamp batch parity across chunk_rows=4 boundary
        raw_batches = list(
            ChronologicalEventIterator(
                auth_gz, min_time=min_t, max_time=max_t, enforce_chronological=True
            ).iter_timestamp_batches(max_batch_size=2)
        )
        bin_batches = list(bin_it.iter_timestamp_batches(max_batch_size=2))
        assert len(bin_batches) == len(raw_batches)
        for (rt, rl, rlast), (bt, bl, blast) in zip(raw_batches, bin_batches, strict=True):
            assert bt == rt
            assert blast == rlast
            assert _canonical_hash(bl) == _canonical_hash(rl)

    # Vocabulary isolation per split
    tr_it = BinaryEventBatchIterator(cache_dir, split="train", chunk_rows=4)
    val_it = BinaryEventBatchIterator(cache_dir, split="validation", chunk_rows=4)
    te_it = BinaryEventBatchIterator(cache_dir, split="test", chunk_rows=4)
    assert "VAL_ONLY_U@D" not in tr_it.users
    assert "VAL_H0" not in tr_it.hosts
    assert "TEST_ONLY_U@D" not in tr_it.users
    assert "TEST_ONLY_U@D" not in val_it.users
    assert "TEST_H0" not in val_it.hosts
    assert "TEST_ONLY_U@D" in te_it.users

    # Empty slice, single-record slice, time-bounded seek, and random bounded sub-slice
    empty_ts = BinaryEventBatchIterator(cache_dir, split="train", min_time=500, max_time=500)
    assert empty_ts.count_eligible_events() == 0
    assert list(empty_ts) == []
    assert list(empty_ts.iter_vectorized_timestamp_slices()) == []

    empty_row = BinaryEventBatchIterator(cache_dir, split="train", start_row=3, end_row=3)
    assert empty_row.count_eligible_events() == 0
    assert list(empty_row) == []

    single_it = BinaryEventBatchIterator(cache_dir, split="train", start_row=4, end_row=5)
    raw_train = list(
        ChronologicalEventIterator(auth_gz, min_time=TRAIN_START_TIME, max_time=TRAIN_END_TIME)
    )
    assert list(single_it)[0][0] == raw_train[4][0]
    assert list(single_it)[0][1].src_user == raw_train[4][1].src_user

    win_it = BinaryEventBatchIterator(
        cache_dir, split="train", min_time=TRAIN_START_TIME + 10, max_time=TRAIN_END_TIME
    )
    raw_win = list(
        ChronologicalEventIterator(auth_gz, min_time=TRAIN_START_TIME + 10, max_time=TRAIN_END_TIME)
    )
    assert _canonical_hash(list(win_it)) == _canonical_hash(raw_win)


def test_atomic_rebuild_recovery_corruption_rejection_and_overflow(tmp_path: Path) -> None:
    """Failed rebuild preserves existing valid cache; corrupted manifests/shards are rejected."""
    auth_gz = tmp_path / "auth.txt.gz"
    _write_mixed_lanl_gz(auth_gz)
    cache_dir = tmp_path / "cache"

    orig_summary = build_d4_event_shards(auth_gz, cache_dir, chunk_rows=4, verify_source=True)
    orig_manifest_text = (cache_dir / "vocab_manifest.json").read_text(encoding="utf-8")

    # Inject validation failure during rebuild: pre-existing live cache MUST survive untouched
    with (
        patch(
            "graphsentinel.training.stream_cache._validate_staged_shard",
            side_effect=RuntimeError("simulated validation failure"),
        ),
        pytest.raises(RuntimeError, match="simulated validation failure"),
    ):
        build_d4_event_shards(auth_gz, cache_dir, chunk_rows=4, verify_source=True)

    assert (cache_dir / "vocab_manifest.json").read_text(encoding="utf-8") == orig_manifest_text
    assert (
        BinaryEventBatchIterator(cache_dir, split="train", verify_checksum=True).num_events
        == (orig_summary.split_counts["train"])
    )
    # Zero leftover staging directories or backup files
    leftover = [p.name for p in cache_dir.iterdir() if ".staging_" in p.name or ".bak." in p.name]
    assert leftover == []

    # Manifest / checksum tamper rejections on separate copy
    bad_dir = tmp_path / "bad_cache"
    build_d4_event_shards(auth_gz, bad_dir, chunk_rows=4, verify_source=True)
    manifest_p = bad_dir / "vocab_manifest.json"
    base_manifest = json.loads(manifest_p.read_text(encoding="utf-8"))

    # 1. Wrong schema_version
    m1 = json.loads(json.dumps(base_manifest))
    m1["schema_version"] = "9.9"
    manifest_p.write_text(json.dumps(m1), encoding="utf-8")
    with pytest.raises(ValueError, match="schema_version"):
        BinaryEventBatchIterator(bad_dir, split="train")

    # 2. Wrong dtype_bytes
    m2 = json.loads(json.dumps(base_manifest))
    m2["dtype_bytes"] = 16
    manifest_p.write_text(json.dumps(m2), encoding="utf-8")
    with pytest.raises(ValueError, match="dtype_bytes"):
        BinaryEventBatchIterator(bad_dir, split="train")

    # 3. Missing sha256 when verify_checksum=True
    m3 = json.loads(json.dumps(base_manifest))
    m3["splits"]["train"]["sha256"] = ""
    manifest_p.write_text(json.dumps(m3), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        BinaryEventBatchIterator(bad_dir, split="train", verify_checksum=True)

    # 4. Corrupt binary payload -> checksum mismatch
    manifest_p.write_text(json.dumps(base_manifest), encoding="utf-8")
    shard_p = bad_dir / "train_logon_d4.bin"
    raw_bytes = bytearray(shard_p.read_bytes())
    raw_bytes[0] ^= 0x01
    shard_p.write_bytes(bytes(raw_bytes))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        BinaryEventBatchIterator(bad_dir, split="train", verify_checksum=True)

    # 5. Truncated binary file -> immediate size mismatch rejection
    shard_p.write_bytes(bytes(raw_bytes[:-1]))
    with pytest.raises(ValueError, match="size mismatch"):
        BinaryEventBatchIterator(bad_dir, split="train", verify_checksum=False)

    # 6. Uint32 overflow check (timestamp >= 2^32 rejected without truncation)
    from graphsentinel.training.stream_cache import _flush_chunk_to_file

    with pytest.raises(ValueError, match="Timestamp overflow"):
        _flush_chunk_to_file(None, [1 << 33], [1], [0], [0], [1])


def test_pipeline_and_validator_zero_authevent_exact_parity(tmp_path: Path) -> None:
    """Pipeline and ValidationEvaluator match raw gz bit-for-bit without per-record AuthEvent."""
    auth_gz = tmp_path / "auth.txt.gz"
    _write_mixed_lanl_gz(auth_gz)
    cache_dir = tmp_path / "cache"
    build_d4_event_shards(auth_gz, cache_dir, chunk_rows=4, verify_source=True)

    # 1. Pipeline raw vs binary shard exact parity
    cfg = PipelineConfig(
        batch_size=3,
        fanout=[15, 10],
        num_negatives=1,
        negative_strategy=NegativeSamplingStrategy.UNIFORM,
        corruption_mode=CorruptionMode.DST_HOST,
        seed=42,
        min_time=TRAIN_START_TIME,
        max_time=TRAIN_END_TIME,
        device="cpu",
        compact_tracker=True,
    )
    pipe_raw = TemporalTrainingDataPipeline(cfg)
    batches_raw = list(pipe_raw.stream_batches(auth_gz))

    pipe_bin = TemporalTrainingDataPipeline(cfg)
    bin_train = BinaryEventBatchIterator(
        cache_dir, split="train", chunk_rows=4, verify_checksum=True
    )
    # Fail immediately if AuthEvent dataclass is constructed on vectorized binary stream path
    with patch.object(
        AuthEvent, "__init__", side_effect=AssertionError("AuthEvent should not be allocated")
    ):
        batches_bin = list(pipe_bin.stream_batches(bin_train))

    assert len(batches_bin) == len(batches_raw) > 0
    for br, bb in zip(batches_raw, batches_bin, strict=True):
        assert torch.equal(br.pos_global_triples, bb.pos_global_triples)
        assert torch.equal(br.neg_global_triples, bb.neg_global_triples)
        assert torch.equal(br.pos_triples, bb.pos_triples)
        assert torch.equal(br.neg_triples, bb.neg_triples)
        for ntype in (NODE_USER, NODE_HOST):
            assert torch.equal(
                br.subgraph.subgraph_data[ntype].node_id,
                bb.subgraph.subgraph_data[ntype].node_id,
            )
            assert torch.equal(br.subgraph.seed_node_dict[ntype], bb.subgraph.seed_node_dict[ntype])
        for rel in ALL_RELATIONS:
            assert torch.equal(
                br.subgraph.subgraph_data[rel].edge_index,
                bb.subgraph.subgraph_data[rel].edge_index,
            )
            assert torch.allclose(
                br.subgraph.subgraph_data[rel].edge_attr,
                bb.subgraph.subgraph_data[rel].edge_attr,
                atol=1e-7,
            )

    # 2. ValidationEvaluator raw vs binary shard exact parity (cold-start + zero AuthEvent)
    torch.manual_seed(7)
    model = HeteroGraphSAGE(hidden_dim=16, num_layers=2, dropout=0.0)
    head = TripartiteEventScoringHead(hidden_dim=16, dropout=0.0)
    gt_keys = {(VAL_START_TIME, "VAL_ONLY_U@D", "VAL_H0", "H1")}

    tr_raw = TemporalGraphTracker.from_state_dict(pipe_raw.tracker.to_state_dict())
    res_raw = ValidationEvaluator().evaluate_partition_streaming(
        epoch=1,
        split=SplitPartition.VAL,
        model=model,
        scoring_head=head,
        event_source=auth_gz,
        tracker=tr_raw,
        sampler=HeteroNeighborSampler(fanout=[15, 10], seed=42),
        ground_truth_keys=gt_keys,
        batch_size=2,
        authoritative_partition_positives=1,
        device="cpu",
    )

    tr_bin = TemporalGraphTracker.from_state_dict(pipe_bin.tracker.to_state_dict())
    bin_val = BinaryEventBatchIterator(
        cache_dir, split="validation", chunk_rows=4, verify_checksum=True
    )
    with patch.object(
        AuthEvent, "__init__", side_effect=AssertionError("AuthEvent should not be allocated")
    ):
        res_bin = ValidationEvaluator().evaluate_partition_streaming(
            epoch=1,
            split=SplitPartition.VAL,
            model=model,
            scoring_head=head,
            event_source=bin_val,
            tracker=tr_bin,
            sampler=HeteroNeighborSampler(fanout=[15, 10], seed=42),
            ground_truth_keys=gt_keys,
            batch_size=2,
            authoritative_partition_positives=1,
            device="cpu",
        )

    assert res_bin.total_val_events == res_raw.total_val_events == 3
    assert res_bin.val_loss == pytest.approx(res_raw.val_loss, abs=1e-7)
    assert res_bin.recall_at_50 == res_raw.recall_at_50 == pytest.approx(1.0)
    assert tr_bin.edge_history.get_csr_stats() == tr_raw.edge_history.get_csr_stats()
