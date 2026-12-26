"""Tests for memory-bounded training, memmap fitting, and batched baseline inference."""

from __future__ import annotations

import gzip
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from graphsentinel.features.behavioral import NUMERIC_FEATURE_NAMES
from graphsentinel.models.isolation_forest import IsolationForestBaseline
from graphsentinel.models.one_class_svm import OneClassSVMBaseline
from graphsentinel.schema.enums import SplitPartition
from scripts.evaluate import run_evaluation_pipeline
from scripts.train_baselines import run_training_pipeline


def _create_synthetic_lanl(tmp_path: Path, n_train: int = 80) -> tuple[Path, Path]:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    auth_path = data_dir / "auth.txt.gz"
    redteam_path = data_dir / "redteam.txt.gz"

    lines: list[str] = []
    # Train [0, 691200)
    for i in range(n_train):
        t = 100 + i * 5000
        orient = "LogOff" if i % 9 == 0 else "LogOn"
        res = "Fail" if i % 6 == 0 else "Success"
        lines.append(
            f"{t},U{i % 6}@DOM1,U{i % 6}@DOM1,C{i % 4},D{i % 5},Kerberos,Network,{orient},{res}"
        )

    # Validation [691200, 1036800) - Day 8 and Day 9
    lines.extend([
        "691500,U0@DOM1,U0@DOM1,C0,D0,Kerberos,Network,LogOn,Success",
        "692000,U_RED1@DOM1,U_RED1@DOM1,C_ATK,C_VIC1,NTLM,Network,LogOn,Success",
        "693000,U1@DOM1,U1@DOM1,C1,D9,Kerberos,Network,LogOn,Success",
        "780000,U2@DOM1,U2@DOM1,C2,D2,Kerberos,Network,LogOn,Success",
    ])

    # Test [1036800, 1296000) - Day 12 and Day 13
    lines.extend([
        "1037500,U0@DOM1,U0@DOM1,C0,D0,Kerberos,Network,LogOn,Success",
        "1040000,U_RED2@DOM1,U_RED2@DOM1,C_ATK,C_VIC2,NTLM,Network,LogOn,Success",
        "1130000,U3@DOM1,U3@DOM1,C3,D10,Kerberos,Network,LogOn,Success",
    ])

    with gzip.open(auth_path, "wt", encoding="utf-8") as f:
        for line in lines:
            f.write(line + "\n")

    red_lines = [
        "692000,U_RED1@DOM1,C_ATK,C_VIC1",
        "1040000,U_RED2@DOM1,C_ATK,C_VIC2",
    ]
    with gzip.open(redteam_path, "wt", encoding="utf-8") as f:
        for line in red_lines:
            f.write(line + "\n")

    return auth_path, redteam_path


class TestBatchedInference:
    """Verify batched predict_scores matches single-row and unbatched inference exactly."""

    @pytest.mark.parametrize("batch_size", [1, 7, 25, 100, 500])
    def test_isolation_forest_and_ocsvm_batch_equivalence(self, batch_size: int) -> None:
        rng = np.random.default_rng(42)
        n_feats = len(NUMERIC_FEATURE_NAMES)
        X_train = rng.normal(size=(120, n_feats)).astype(np.float32)
        X_eval = rng.normal(loc=1.5, size=(53, n_feats)).astype(np.float32)  # prime row count

        if_model = IsolationForestBaseline(n_estimators=25, random_state=42, n_jobs=1).fit(X_train)
        oc_model = OneClassSVMBaseline(max_train_samples=60, random_state=42).fit(X_train)

        if_full = if_model.predict_scores(X_eval)
        if_batched = if_model.predict_scores(X_eval, batch_size=batch_size)
        if_single = np.array(
            [float(if_model.predict_scores(X_eval[i : i + 1])[0]) for i in range(len(X_eval))],
            dtype=np.float32,
        )
        assert np.array_equal(if_full, if_batched)
        assert np.allclose(if_batched, if_single, atol=1e-6)

        oc_full = oc_model.predict_scores(X_eval)
        oc_batched = oc_model.predict_scores(X_eval, batch_size=batch_size)
        oc_single = np.array(
            [float(oc_model.predict_scores(X_eval[i : i + 1])[0]) for i in range(len(X_eval))],
            dtype=np.float32,
        )
        assert np.array_equal(oc_full, oc_batched)
        assert np.allclose(oc_batched, oc_single, atol=1e-6)

    def test_empty_and_invalid_batch_sizes_and_nonfinite_rejection(self) -> None:
        rng = np.random.default_rng(42)
        n_feats = len(NUMERIC_FEATURE_NAMES)
        X_train = rng.normal(size=(40, n_feats)).astype(np.float32)

        if_model = IsolationForestBaseline(n_estimators=10, random_state=42, n_jobs=1).fit(X_train)
        oc_model = OneClassSVMBaseline(max_train_samples=30, random_state=42).fit(X_train)

        empty = np.empty((0, n_feats), dtype=np.float32)
        assert if_model.predict_scores(empty, batch_size=10).shape == (0,)
        assert oc_model.predict_scores(empty, batch_size=10).shape == (0,)

        with pytest.raises(ValueError, match="batch_size must be positive"):
            if_model.predict_scores(X_train, batch_size=0)
        with pytest.raises(ValueError, match="batch_size must be positive"):
            oc_model.predict_scores(X_train, batch_size=-5)

        # Reject non-finite model scores
        with patch.object(
            if_model.model,
            "score_samples",
            return_value=np.array([np.nan] * len(X_train)),
        ):
            with pytest.raises(ValueError, match="Non-finite"):
                if_model.predict_scores(X_train, batch_size=16)

        with patch.object(
            oc_model.model,
            "decision_function",
            return_value=np.array([np.inf] * len(X_train)),
        ):
            with pytest.raises(ValueError, match="Non-finite"):
                oc_model.predict_scores(X_train, batch_size=16)


class TestMemmapAndIndependentExecution:
    """Verify disk-backed memmap training and independent per-model/per-partition evaluation."""

    def test_memmap_training_matches_in_memory_models(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(123)
        n_rows = 250
        n_feats = len(NUMERIC_FEATURE_NAMES)
        X_in_mem = rng.normal(size=(n_rows, n_feats)).astype(np.float32)

        memmap_path = tmp_path / "features.f32"
        X_in_mem.tofile(memmap_path)
        X_mmap = np.memmap(memmap_path, dtype=np.float32, mode="r", shape=(n_rows, n_feats))

        if_mem = IsolationForestBaseline(n_estimators=50, random_state=42, n_jobs=1).fit(X_in_mem)
        if_mmap = IsolationForestBaseline(n_estimators=50, random_state=42, n_jobs=1).fit(X_mmap)
        assert np.array_equal(
            if_mem.predict_scores(X_in_mem, batch_size=32),
            if_mmap.predict_scores(X_in_mem, batch_size=32),
        )

        oc_mem = OneClassSVMBaseline(max_train_samples=50, random_state=42).fit(X_in_mem)
        oc_mmap = OneClassSVMBaseline(max_train_samples=50, random_state=42).fit(X_mmap)
        assert np.array_equal(
            oc_mem.predict_scores(X_in_mem, batch_size=32),
            oc_mmap.predict_scores(X_in_mem, batch_size=32),
        )

    def test_independent_model_and_partition_execution_matches_combined(
        self, tmp_path: Path
    ) -> None:
        auth_path, redteam_path = _create_synthetic_lanl(tmp_path)

        # 1. Combined baseline run (reference)
        comb_models = tmp_path / "comb_models"
        comb_eval = tmp_path / "comb_eval"
        comb_train_rep = run_training_pipeline(
            auth_path=auth_path,
            output_dir=comb_models,
            batch_size=13,
            random_state=42,
            model="all",
        )
        assert comb_train_rep["feature_dtype"] == "float32"
        assert comb_train_rep["features_sha256"] is not None
        assert "software_versions" in comb_train_rep

        comb_eval_rep = run_evaluation_pipeline(
            auth_path=auth_path,
            redteam_path=redteam_path,
            models_dir=comb_models,
            output_dir=comb_eval,
            batch_size=2,
            authoritative_partition_positives={SplitPartition.VAL: 1, SplitPartition.TEST: 1},
            model="all",
            partition="both",
        )

        # 2. Independent per-model training and per-partition evaluation using cached state
        ind_models = tmp_path / "ind_models"
        ind_eval = tmp_path / "ind_eval"
        for m_key in ("isolation_forest", "one_class_svm", "first_seen_edge"):
            rep = run_training_pipeline(
                auth_path=auth_path,
                output_dir=ind_models,
                batch_size=13,
                random_state=42,
                model=m_key,
            )
            assert (ind_models / f"{m_key}.pkl").exists()
            assert (ind_models / f"train_{m_key}_report.json").exists()
            assert rep["output_sha256"]

        model_key_to_name = {
            "first_seen_edge": "FirstSeenEdge",
            "isolation_forest": "IsolationForest",
            "one_class_svm": "OneClassSVM",
        }
        for m_key, m_name in model_key_to_name.items():
            val_rep = run_evaluation_pipeline(
                auth_path=auth_path,
                redteam_path=redteam_path,
                models_dir=ind_models,
                output_dir=ind_eval,
                batch_size=2,
                authoritative_partition_positives={SplitPartition.VAL: 1, SplitPartition.TEST: 1},
                model=m_key,
                partition="validation",
            )
            test_rep = run_evaluation_pipeline(
                auth_path=auth_path,
                redteam_path=redteam_path,
                models_dir=ind_models,
                output_dir=ind_eval,
                batch_size=2,
                authoritative_partition_positives={SplitPartition.VAL: 1, SplitPartition.TEST: 1},
                model=m_key,
                partition="test",
            )

            assert (ind_eval / f"eval_{m_key}_validation.json").exists()
            assert (ind_eval / f"eval_{m_key}_test.json").exists()
            assert (
                val_rep["partitions"]["validation"][m_name]
                == comb_eval_rep["partitions"]["validation"][m_name]
            )
            assert (
                val_rep["daily_breakdowns"]["validation"][m_name]
                == comb_eval_rep["daily_breakdowns"]["validation"][m_name]
            )
            assert (
                test_rep["partitions"]["test"][m_name]
                == comb_eval_rep["partitions"]["test"][m_name]
            )
            assert (
                test_rep["daily_breakdowns"]["test"][m_name]
                == comb_eval_rep["daily_breakdowns"]["test"][m_name]
            )
