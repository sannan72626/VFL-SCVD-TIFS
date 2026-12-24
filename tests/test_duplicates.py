"""A client cannot contribute two updates to one round."""

from __future__ import annotations

import os
import tempfile

import pytest
import torch

from src.aggregator import FedAvgAggregator
from src.client import ClientUpdate
from src.validator import Validator
from src.evidence_policy import HISTORICAL_EVIDENCE_POLICY
from tests.test_validator_weights import _post_weighted, _two_clients


def test_aggregator_refuses_duplicate_client_updates():
    u = ClientUpdate("c1", 1, {"w": torch.ones(2)}, "h", 10)
    with pytest.raises(ValueError, match="duplicate client updates"):
        FedAvgAggregator(evidence_policy=HISTORICAL_EVIDENCE_POLICY).aggregate([u, u], 1)


def test_validator_rejects_second_commitment_from_same_client():
    with tempfile.TemporaryDirectory() as tmp:
        artifact_dir, chain, updates = _two_clients(tmp)
        chain.submit_update(1, "c1", "0" * 64)
        _post_weighted(chain, updates, {"c1": 0.25, "c2": 0.75})
        v = Validator("v0", artifact_dir, require_metadata=True, evidence_policy=HISTORICAL_EVIDENCE_POLICY).verify_round(1, chain)
        assert v.verdict == "REJECT"
        assert v.reason == "duplicate_client_update:c1"


def test_validator_accepts_single_commitments():
    with tempfile.TemporaryDirectory() as tmp:
        artifact_dir, chain, updates = _two_clients(tmp)
        _post_weighted(chain, updates, {"c1": 0.25, "c2": 0.75})
        v = Validator("v0", artifact_dir, require_metadata=True, evidence_policy=HISTORICAL_EVIDENCE_POLICY).verify_round(1, chain)
        assert v.verdict == "OK", v.reason
