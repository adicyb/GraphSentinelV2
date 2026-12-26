"""Unit tests for dual-vocabulary inductive EntityIndexer."""

from graphsentinel.graph.entity_index import EntityIndexer


def test_deterministic_sequential_interning() -> None:
    indexer = EntityIndexer()

    u0 = indexer.intern_user("U1001")
    u1 = indexer.intern_user("U1002")
    u2 = indexer.intern_user("U1001")  # repeat
    u3 = indexer.intern_user("U1003")

    assert u0 == 0
    assert u1 == 1
    assert u2 == 0
    assert u3 == 2
    assert indexer.num_users == 3

    h0 = indexer.intern_host("C5001")
    h1 = indexer.intern_host("C5002")
    assert h0 == 0  # Separate host namespace
    assert h1 == 1
    assert indexer.num_hosts == 2


def test_unseen_entity_isolation_no_shared_sink() -> None:
    """Verifies every unseen entity receives a unique distinct integer ID."""
    indexer = EntityIndexer()

    # Intern baseline entities
    indexer.intern_user("U1")
    indexer.intern_user("U2")
    indexer.freeze_training_vocabulary()

    # Intern novel unseen entities
    u_novel_1 = indexer.intern_user("U_NEW_A")
    u_novel_2 = indexer.intern_user("U_NEW_B")

    assert u_novel_1 == 2
    assert u_novel_2 == 3
    assert u_novel_1 != u_novel_2, "Unseen entities must not map to a shared unknown sink node"

    assert indexer.is_novel_user("U_NEW_A")
    assert indexer.is_novel_user("U_NEW_B")
    assert not indexer.is_novel_user("U1")


def test_bidirectional_lookup() -> None:
    indexer = EntityIndexer()
    uid = indexer.intern_user("U9999")
    hid = indexer.intern_host("C9999")

    assert indexer.get_user_name(uid) == "U9999"
    assert indexer.get_host_name(hid) == "C9999"
    assert indexer.lookup_user("U9999") == uid
    assert indexer.lookup_host("C9999") == hid
    assert indexer.lookup_user("NON_EXISTENT") is None


def test_frozen_training_vocabulary_preservation() -> None:
    indexer = EntityIndexer()
    for i in range(10):
        indexer.intern_user(f"U_TRAIN_{i}")
        indexer.intern_host(f"C_TRAIN_{i}")

    n_u, n_h = indexer.freeze_training_vocabulary()
    assert n_u == 10
    assert n_h == 10
    assert indexer.frozen_user_count == 10
    assert indexer.frozen_host_count == 10

    # Add 5 test users
    for i in range(5):
        indexer.intern_user(f"U_TEST_{i}")

    assert indexer.num_users == 15
    assert indexer.frozen_user_count == 10  # Baseline count preserved
    for i in range(10):
        assert not indexer.is_novel_user(f"U_TRAIN_{i}")
    for i in range(5):
        assert indexer.is_novel_user(f"U_TEST_{i}")


def test_serialization_roundtrip() -> None:
    indexer = EntityIndexer()
    indexer.intern_user("U1")
    indexer.intern_host("C1")
    indexer.freeze_training_vocabulary()
    indexer.intern_user("U2")

    state = indexer.to_dict()
    restored = EntityIndexer.from_dict(state)

    assert restored.num_users == 2
    assert restored.num_hosts == 1
    assert restored.frozen_user_count == 1
    assert restored.is_novel_user("U2")
    assert not restored.is_novel_user("U1")
