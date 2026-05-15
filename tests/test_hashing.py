"""Hashing determinism and sensitivity tests."""

from __future__ import annotations

import torch

from src.hashing import hash_evidence, hash_gat_update, hash_metadata, hash_state_dict


def test_hash_state_dict_is_deterministic():
    sd = {"a": torch.ones(3, 4), "b": torch.zeros(2)}
    h1 = hash_state_dict(sd)
    h2 = hash_state_dict(sd)
    assert h1 == h2
    assert len(h1) == 64  # sha256 hex digest


def test_hash_state_dict_is_key_order_independent():
    sd1 = {"a": torch.ones(3), "b": torch.zeros(3)}
    sd2 = {"b": torch.zeros(3), "a": torch.ones(3)}
    assert hash_state_dict(sd1) == hash_state_dict(sd2)


def test_hash_state_dict_changes_when_values_change():
    sd1 = {"a": torch.ones(3)}
    sd2 = {"a": torch.ones(3) * 1.000001}
    assert hash_state_dict(sd1) != hash_state_dict(sd2)


def test_hash_state_dict_changes_when_keys_change():
    sd1 = {"a": torch.ones(3)}
    sd2 = {"b": torch.ones(3)}
    assert hash_state_dict(sd1) != hash_state_dict(sd2)


def test_hash_metadata_is_key_order_independent():
    h1 = hash_metadata({"round": 1, "weights": {"c1": 0.4, "c2": 0.6}})
    h2 = hash_metadata({"weights": {"c2": 0.6, "c1": 0.4}, "round": 1})
    assert h1 == h2


def test_hash_evidence_deterministic():
    ev = {"top_node_ids": [3, 7, 12], "scores": [0.9, 0.8, 0.7]}
    assert hash_evidence(ev) == hash_evidence(ev)


def test_hash_evidence_order_independent():
    ev1 = {"top_node_ids": [3, 7], "scores": [0.9, 0.8]}
    ev2 = {"top_node_ids": [7, 3], "scores": [0.8, 0.9]}
    # After sort, pairs are same → hashes equal
    assert hash_evidence(ev1) == hash_evidence(ev2)


def test_hash_evidence_changes_when_nodes_change():
    ev1 = {"top_node_ids": [1, 2], "scores": [0.9, 0.8]}
    ev2 = {"top_node_ids": [1, 3], "scores": [0.9, 0.8]}
    assert hash_evidence(ev1) != hash_evidence(ev2)


def test_hash_evidence_changes_when_scores_change():
    ev1 = {"top_node_ids": [1, 2], "scores": [0.9, 0.8]}
    ev2 = {"top_node_ids": [1, 2], "scores": [0.9, 0.7]}
    assert hash_evidence(ev1) != hash_evidence(ev2)


def test_hash_gat_update_changes_with_evidence():
    sd = {"w": torch.ones(3)}
    ev1 = {"top_node_ids": [1], "scores": [0.9]}
    ev2 = {"top_node_ids": [2], "scores": [0.9]}
    assert hash_gat_update(sd, ev1) != hash_gat_update(sd, ev2)


def test_hash_gat_update_changes_with_model():
    sd1 = {"w": torch.ones(3)}
    sd2 = {"w": torch.ones(3) * 2.0}
    ev = {"top_node_ids": [1], "scores": [0.9]}
    assert hash_gat_update(sd1, ev) != hash_gat_update(sd2, ev)


def test_hash_gat_update_is_deterministic():
    sd = {"w": torch.tensor([1.0, 2.0, 3.0])}
    ev = {"top_node_ids": [0, 5], "scores": [0.95, 0.85]}
    assert hash_gat_update(sd, ev) == hash_gat_update(sd, ev)
