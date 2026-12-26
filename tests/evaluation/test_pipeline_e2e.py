"""End-to-end integration test for classical baseline training and evaluation pipeline."""

from __future__ import annotations

import gzip
from pathlib import Path

from graphsentinel.schema.enums import SplitPartition
from scripts.evaluate import run_evaluation_pipeline
from scripts.train_baselines import run_training_pipeline


def _create_synthetic_dataset(data_dir: Path) -> tuple[Path, Path]:
    """Create miniature gzipped auth and redteam datasets spanning Train, Val, and Test."""
    auth_path = data_dir / "auth.txt.gz"
    redteam_path = data_dir / "redteam.txt.gz"

    # Days:
    # Train: 0 <= t < 691200 (Day 0: t=100..500)
    # Val: 691200 <= t < 1036800 (Day 8: t=695000..700000)
    # Test: 1036800 <= t < 1296000 (Day 12: t=1040000..1050000)

    auth_lines = [
        # Train lines (Days 0-1)
        "100,U1@DOM1,U1@DOM1,C100,C200,Kerberos,Network,LogOn,Success",
        "200,U2@DOM1,U2@DOM1,C100,C300,Kerberos,Network,LogOn,Success",
        "300,U1@DOM1,U1@DOM1,C100,C200,Kerberos,Network,LogOn,Success",
        "400,U3@DOM1,U3@DOM1,C200,C300,NTLM,Network,LogOn,Success",
        "500,U4@DOM1,U4@DOM1,C400,C500,Kerberos,Network,LogOff,Success",
        # Validation lines (Day 8)
        "695000,U1@DOM1,U1@DOM1,C100,C200,Kerberos,Network,LogOn,Success",  # Known edge
        # RED TEAM POSITIVE on Day 8:
        "696000,U_RED@DOM1,U_RED@DOM1,C_ATTACK,C_VICTIM1,NTLM,Network,LogOn,Success",
        "697000,U5@DOM1,U5@DOM1,C100,C999,Kerberos,Network,LogOn,Success",  # Novel edge
        # Test lines (Day 12)
        "1040000,U1@DOM1,U1@DOM1,C100,C200,Kerberos,Network,LogOn,Success",  # Known edge
        # RED TEAM POSITIVE on Day 12:
        "1045000,U_RED@DOM1,U_RED@DOM1,C_ATTACK,C_VICTIM2,NTLM,Network,LogOn,Success",
        "1046000,U6@DOM1,U6@DOM1,C700,C800,Kerberos,Network,LogOn,Success",  # Novel edge
    ]

    with gzip.open(auth_path, "wt", encoding="utf-8") as f:
        for line in auth_lines:
            f.write(line + "\n")

    redteam_lines = [
        "696000,U_RED@DOM1,C_ATTACK,C_VICTIM1",
        "1045000,U_RED@DOM1,C_ATTACK,C_VICTIM2",
    ]

    with gzip.open(redteam_path, "wt", encoding="utf-8") as f:
        for line in redteam_lines:
            f.write(line + "\n")

    return auth_path, redteam_path


def test_end_to_end_pipeline(tmp_path: Path) -> None:
    """Verify end-to-end execution: train baselines -> score events -> evaluate Recall@K."""
    data_dir = tmp_path / "data"
    models_dir = tmp_path / "models"
    analysis_dir = tmp_path / "analysis"
    data_dir.mkdir(parents=True)

    auth_path, redteam_path = _create_synthetic_dataset(data_dir)

    # 1. Train baselines strictly on training partition
    train_report = run_training_pipeline(
        auth_path=auth_path,
        output_dir=models_dir,
        logon_only=True,
    )
    assert train_report["rows_processed"] == 5
    assert train_report["candidate_rows"] == 4
    assert (models_dir / "first_seen_edge.pkl").exists()
    assert (models_dir / "isolation_forest.pkl").exists()
    assert (models_dir / "one_class_svm.pkl").exists()

    # 2. Evaluate baselines across validation and test partitions
    # Synthetic test universe has exactly 1 positive in Val and 1 positive in Test
    eval_report = run_evaluation_pipeline(
        auth_path=auth_path,
        redteam_path=redteam_path,
        models_dir=models_dir,
        output_dir=analysis_dir,
        logon_only=True,
        authoritative_partition_positives={
            SplitPartition.VAL: 1,
            SplitPartition.TEST: 1,
        },
    )
    assert (analysis_dir / "baselines_evaluation_report.json").exists()

    # Check validation results
    val_res = eval_report["partitions"]["validation"]
    assert "FirstSeenEdge" in val_res
    assert "IsolationForest" in val_res
    assert "OneClassSVM" in val_res

    # FirstSeenEdge on Validation:
    # In validation, C_ATTACK -> C_VICTIM1 and C100 -> C999 are novel edges (score=1.0)
    # The positive event was flagged as novel edge
    fs_val = val_res["FirstSeenEdge"]
    assert fs_val["total_partition_positives"] == 1
    assert fs_val["candidates_positive_count"] == 1
    assert not fs_val["is_partial_evaluation"]
    assert fs_val["budget_results"][50]["recall_at_k"] == 1.0
    assert fs_val["rank_distribution"]["positives_ranked"] == 1
    assert fs_val["rank_distribution"]["mrr"] > 0.0

    # Isolation Forest on Validation:
    if_val = val_res["IsolationForest"]
    assert if_val["total_partition_positives"] == 1
    assert if_val["candidates_positive_count"] == 1
    assert not if_val["is_partial_evaluation"]
    assert if_val["budget_results"][50]["recall_at_k"] == 1.0
    assert if_val["rank_distribution"]["positives_ranked"] == 1
    assert if_val["rank_distribution"]["mrr"] > 0.0
    assert if_val["rank_distribution"]["mean_rank"] >= 1.0

    # One-Class SVM on Validation:
    oc_val = val_res["OneClassSVM"]
    assert oc_val["total_partition_positives"] == 1
    assert oc_val["candidates_positive_count"] == 1
    assert not oc_val["is_partial_evaluation"]
    assert oc_val["budget_results"][50]["recall_at_k"] == 1.0
    assert oc_val["rank_distribution"]["positives_ranked"] == 1
    assert oc_val["rank_distribution"]["mrr"] > 0.0
    assert oc_val["rank_distribution"]["mean_rank"] >= 1.0

    # Check test results
    test_res = eval_report["partitions"]["test"]
    assert "FirstSeenEdge" in test_res
    assert "IsolationForest" in test_res
    assert "OneClassSVM" in test_res

    # FirstSeenEdge on Test:
    fs_test = test_res["FirstSeenEdge"]
    assert fs_test["total_partition_positives"] == 1
    assert fs_test["candidates_positive_count"] == 1
    assert fs_test["budget_results"][50]["recall_at_k"] == 1.0
    assert fs_test["rank_distribution"]["positives_ranked"] == 1
    assert fs_test["rank_distribution"]["mrr"] > 0.0

    # Isolation Forest on Test:
    if_test = test_res["IsolationForest"]
    assert if_test["total_partition_positives"] == 1
    assert if_test["candidates_positive_count"] == 1
    assert if_test["budget_results"][50]["recall_at_k"] == 1.0
    assert if_test["rank_distribution"]["positives_ranked"] == 1
    assert if_test["rank_distribution"]["mrr"] > 0.0
    assert if_test["rank_distribution"]["mean_rank"] >= 1.0

    # One-Class SVM on Test:
    oc_test = test_res["OneClassSVM"]
    assert oc_test["total_partition_positives"] == 1
    assert oc_test["candidates_positive_count"] == 1
    assert oc_test["budget_results"][50]["recall_at_k"] == 1.0
    assert oc_test["rank_distribution"]["positives_ranked"] == 1
    assert oc_test["rank_distribution"]["mrr"] > 0.0
    assert oc_test["rank_distribution"]["mean_rank"] >= 1.0
