"""Supported operating modes and run guards.

validate_config() rejects configurations that the code accepts syntactically
but cannot implement as described (see PHASE1_AUDIT.md), and returns the
caveats that must accompany any result produced in a supported mode.
mode_summary() returns machine-readable labels that fl_loop records in
final_metrics.json so a result can be traced to the mechanism that produced it.
refuse_existing_outputs() prevents a run from overwriting a previous
experiment's artifacts.
"""

from __future__ import annotations

import os
from typing import Any


class UnsupportedModeError(ValueError):
    """Raised when a configuration requests a mode the code does not implement."""


AGGREGATION_RULES = {
    "fedavg": "sample-weighted FedAvg (w_i = n_i / N)",
    "krum": "Multi-Krum (Blanchard et al. 2017), uniform mean of the selected updates",
    "fltrust": (
        "HISTORICAL FLTrust variant: trust-normalised average of full client states, "
        "no update-norm normalisation, uniform fallback when every trust score is zero, "
        "root data = first 50 samples of client_00"
    ),
    "fltrust_ndss21": (
        "FLTrust as in Cao et al. (NDSS 2021); aggregation component only, "
        "validators cannot recompute it"
    ),
}

# Attack types FederatedClient actually implements. model_replacement and
# backdoor are accepted by the CLI but the client never applies them.
IMPLEMENTED_CLIENT_ATTACKS = {"random", "noise", "sign_flip", "label_flip"}

DP_MECHANISMS = {
    "legacy_batch_clip": (
        "clip of the batch-mean gradient + per-coordinate noise std sigma*C/sqrt(d); "
        "no supported (epsilon, delta) guarantee"
    ),
    "dpsgd_per_example": (
        "per-example clipping, N(0, sigma^2 C^2) on the clipped sum, Poisson sampling "
        "(Abadi et al. 2016); epsilon still requires per-client accounting"
    ),
}

SECAGG_CAVEAT = (
    "secure aggregation is SIMULATED pairwise masking: masks are derived from the "
    "public config seed (any party holding the config can regenerate and remove them), "
    "mask std is 1e-3, integer buffers are not masked, evidence summaries are sent in "
    "the clear, and there is no key agreement, secret sharing or dropout recovery. "
    "It exercises mask-cancellation arithmetic only and provides no confidentiality."
)

LIFECYCLE_CAVEAT = (
    "vulnerability lifecycle records are written to a local JSON file (mock, off-chain); "
    "no lifecycle transaction is sent, and VERIFIED means the FL round reached validator "
    "quorum, not that the prediction was checked."
)


def _rule(cfg: dict[str, Any]) -> str:
    return cfg.get("aggregation", {}).get("rule", "fedavg")


V3_MODEL_KEY = "function_gat_v3"
V3_LOADER = "function_graph_manifest_v3"

V3_EVIDENCE_CAVEAT = (
    "model.architecture='function_gat_v3': FunctionGATv3 produces no node-attribution "
    "evidence. Client commitments carry evidence_status="
    "'unavailable:FunctionGATv3_no_node_attribution' in their committed metadata, no "
    "evidence file is written, the posted evidence_hash is empty, and prediction records "
    "carry evidence=null with the same status. No explanation claim is made."
)


def _validate_v3(cfg, arch, loader, rule, backend, secagg, privacy, attack) -> list[str]:
    """FunctionGATv3 runs only in the combination that has been integrated."""
    def no(msg: str) -> None:
        raise UnsupportedModeError(f"function_gat_v3 integration: {msg}")

    if arch != V3_MODEL_KEY:
        no(f"dataset.loader={V3_LOADER!r} requires model.architecture={V3_MODEL_KEY!r}, "
           f"got {arch!r} (historical models take untyped fgat_v1/v2 graphs)")
    if loader != V3_LOADER:
        no(f"model.architecture={V3_MODEL_KEY!r} requires dataset.loader={V3_LOADER!r}, "
           f"got {loader!r}")
    model = cfg.get("model", {})
    if model.get("norm", "groupnorm") != "groupnorm":
        no(f"model.norm={model.get('norm')!r}; only groupnorm is integrated (FedAvg returns "
           "float32 tensors and no integer-buffer aggregation policy exists)")
    if rule != "fedavg":
        no(f"aggregation.rule={rule!r}; only fedavg is integrated")
    if backend != "mock":
        no(f"blockchain.backend={backend!r}; only the mock backend is integrated")
    if privacy.get("dp_enabled", False):
        no("privacy.dp_enabled=true is not integrated")
    if secagg:
        no("privacy.secagg_enabled=true is not integrated")
    if attack.get("client_attack_enabled", False) or attack.get("aggregator_dishonest", False) \
            or attack.get("dishonest_evidence", False):
        no("attacks are not integrated")
    fed = cfg.get("federated", {})
    if fed.get("fedprox_mu", 0.0):
        no("federated.fedprox_mu must be 0")
    if fed.get("init_checkpoint"):
        no("federated.init_checkpoint is refused: no warm-start provenance check exists for "
           "v3, and historical checkpoints have another architecture")
    steps = fed.get("max_steps_per_round")
    if steps is not None and (not isinstance(steps, int) or isinstance(steps, bool) or steps < 1):
        no(f"federated.max_steps_per_round must be a positive int, got {steps!r}")
    caveats = [V3_EVIDENCE_CAVEAT]
    if "population" in cfg.get("dataset", {}):
        caveats.append(_validate_full_training(cfg, no))
    return caveats


FULL_TRAINING_POPULATION = "full_training_v1"

FULL_TRAINING_CAVEAT = (
    "dataset.population='full_training_v1' (exploratory_protocol_v1): all 7,376 rows of "
    "the frozen training population, family-atomic source-stratified client ownership; "
    "evidence units and equivalent inputs may be shared between clients; no selection or "
    "test set is built during training; global training class counts are shared with every "
    "condition through the declared class weights; exploratory, not confirmatory."
)

# Execution support for full_training_v1 (exploratory_protocol_v1 §9) is
# implemented in src/fl_loop.py (_run_full_training): dispatch to
# build_v3_full_training_datasets, no selection/test set, no per-round
# evaluation or lifecycle inference, fixed final-stage checkpoint, and
# protocol failure (abort) on a rejected or uninstalled stage. Nothing is
# missing for that population; the tuple is kept, empty, for readers of the
# earlier dry-run record.
FULL_TRAINING_DRIVER_MISSING: tuple[str, ...] = ()

# Populations fl_loop.run can execute, and the loader they require.
FULL_TRAINING_IMPLEMENTED = {FULL_TRAINING_POPULATION: V3_LOADER}

# exploratory_protocol_v1 §4: five stages, one complete local epoch each.
FULL_TRAINING_STAGES = 5
FULL_TRAINING_LOCAL_EPOCHS = 1


def _validate_full_training(cfg: dict[str, Any], no) -> str:
    ds = cfg.get("dataset", {})
    if ds.get("population") != FULL_TRAINING_POPULATION:
        no(f"dataset.population={ds.get('population')!r}; only {FULL_TRAINING_POPULATION!r} "
           "is defined")
    if ds.get("subset"):
        no("dataset.subset cannot be combined with dataset.population (the full-training "
           "mode applies no row cap and reserves no hold-out)")
    if ds.get("ownership") != "source_family":
        no(f"dataset.ownership={ds.get('ownership')!r}; full_training_v1 requires "
           "'source_family' (complete families as ownership blocks)")
    for key in ("allocation_clients", "allocation_seed"):
        v = ds.get(key)
        if not isinstance(v, int) or isinstance(v, bool) or (key == "allocation_clients" and v < 1):
            no(f"dataset.{key} must be an int, got {v!r}")
    if not isinstance(ds.get("assignment_sha256"), str) or len(ds["assignment_sha256"]) != 64:
        no("dataset.assignment_sha256 must name the frozen assignment (64 hex characters)")
    if "selection_split" not in ds or ds["selection_split"] is not None:
        no("dataset.selection_split must be null: no selection set is built during training")
    if ds.get("evaluate_test", True) is not False:
        no("dataset.evaluate_test must be false: test is not evaluated inside a training run")
    if cfg.get("clients", {}).get("size_fractions") is not None:
        no("clients.size_fractions does not apply: ownership is family-atomic")
    cw = ds.get("class_weights")
    nc = ds.get("num_classes", 4)
    if not (isinstance(cw, list) and len(cw) == nc and
            all(isinstance(w, (int, float)) and not isinstance(w, bool) and w > 0 for w in cw)):
        no("dataset.class_weights must be an explicit list of positive weights declared by the "
           "protocol (the same in every condition), not computed per view")
    view = ds.get("training_view")
    n = cfg.get("clients", {}).get("num_clients")
    if view == "all_clients":
        if n != ds["allocation_clients"]:
            no(f"training_view='all_clients' needs clients.num_clients="
               f"{ds['allocation_clients']}, got {n!r}")
    elif view == "pooled" or (isinstance(view, str) and view.startswith("client_")
                              and view[7:].isdigit()):
        if n != 1:
            no(f"training_view={view!r} trains one dataset; clients.num_clients must be 1")
        if view != "pooled" and int(view[7:]) >= ds["allocation_clients"]:
            no(f"training_view={view!r}: only {ds['allocation_clients']} allocation clients")
    else:
        no(f"dataset.training_view={view!r}; use all_clients, pooled or client_NN")
    if cfg.get("clients", {}).get("participation_rate", 1.0) != 1.0:
        no("clients.participation_rate must be 1.0")
    if cfg.get("federated", {}).get("max_steps_per_round") is None:
        no("federated.max_steps_per_round must be set to a cap of at least one complete epoch")
    fed = cfg.get("federated", {})
    if fed.get("rounds") != FULL_TRAINING_STAGES:
        no(f"federated.rounds must be {FULL_TRAINING_STAGES} (one round per protocol stage), "
           f"got {fed.get('rounds')!r}")
    if fed.get("local_epochs") != FULL_TRAINING_LOCAL_EPOCHS:
        no(f"federated.local_epochs must be {FULL_TRAINING_LOCAL_EPOCHS} (one complete epoch "
           f"per stage), got {fed.get('local_epochs')!r}")
    return FULL_TRAINING_CAVEAT


def refuse_unimplemented_full_training(cfg: dict[str, Any]) -> None:
    """Called by fl_loop.run before anything is written or read.

    full_training_v1 on the v3 manifest loader is implemented and passes.
    Any other population, or a population key on another loader (which the
    loop would otherwise ignore and run through that loader's own path), is
    refused.
    """
    ds = cfg.get("dataset", {})
    if "population" not in ds:
        return
    pop = ds.get("population")
    loader = ds.get("loader", "synthetic")
    if FULL_TRAINING_IMPLEMENTED.get(pop) != loader:
        raise UnsupportedModeError(
            f"dataset.population={pop!r} with dataset.loader={loader!r} is not implemented "
            f"by fl_loop.run (implemented: {FULL_TRAINING_IMPLEMENTED}). The run is refused "
            "rather than run through another loader's or the smoke/val selection path.")


# Committed metadata sidecars are an invariant of the verifiable loop (the
# validator is always built with require_metadata=True). A config cannot turn
# that off, so the key is refused at every location a reader might expect to
# configure it, whatever its value; True is refused too so that no config
# appears to have a choice.
METADATA_OVERRIDE_LOCATIONS = ("", "blockchain", "federated", "aggregation")


def _reject_metadata_overrides(cfg: dict[str, Any]) -> None:
    for section in METADATA_OVERRIDE_LOCATIONS:
        holder = cfg if section == "" else cfg.get(section)
        if isinstance(holder, dict) and "require_metadata" in holder:
            where = "require_metadata" if section == "" else f"{section}.require_metadata"
            raise UnsupportedModeError(
                f"{where}={holder['require_metadata']!r} is not a configuration option: "
                "committed metadata sidecars are always required by the verifiable loop. "
                "Remove the key."
            )


def validate_config(cfg: dict[str, Any]) -> list[str]:
    """Raise UnsupportedModeError for unsupported combinations; return caveats."""
    _reject_metadata_overrides(cfg)
    privacy = cfg.get("privacy", {})
    attack = cfg.get("attack", {})
    rule = _rule(cfg)
    secagg = bool(privacy.get("secagg_enabled", False))
    backend = cfg.get("blockchain", {}).get("backend", "mock")
    caveats: list[str] = []

    if rule not in AGGREGATION_RULES:
        raise UnsupportedModeError(f"unknown aggregation.rule {rule!r}")

    if secagg and rule != "fedavg":
        raise UnsupportedModeError(
            f"aggregation.rule={rule!r} with privacy.secagg_enabled=true is not supported: "
            f"{rule} scores individual client updates, which secure aggregation exists to "
            "hide. No compatibility protocol is implemented. The code would run only "
            "because the simulated masks (std 1e-3) barely perturb the updates; no "
            "saved run combines the two."
        )

    if rule == "fltrust_ndss21":
        raise UnsupportedModeError(
            "aggregation.rule='fltrust_ndss21' is implemented as an aggregation component "
            "(trust_aggregator.FLTrustNDSS21Aggregator) but validators cannot recompute it: "
            "its output is an affine combination of client states and the previous global "
            "model, and the trust scores depend on server-held root data. Design the "
            "validator protocol before running it in the verifiable FL loop."
        )

    if rule != "fedavg" and attack.get("aggregator_dishonest", False):
        raise UnsupportedModeError(
            f"attack.aggregator_dishonest=true is implemented only by FedAvgAggregator; "
            f"with aggregation.rule={rule!r} the flag would be silently ignored."
        )

    if attack.get("client_attack_enabled", False):
        attack_type = attack.get("attack_type", "sign_flip")
        if attack_type not in IMPLEMENTED_CLIENT_ATTACKS:
            raise UnsupportedModeError(
                f"attack.attack_type={attack_type!r} is not applied by FederatedClient; "
                "malicious clients would train honestly."
            )

    loader = cfg.get("dataset", {}).get("loader", "synthetic")
    arch = cfg.get("model", {}).get("architecture")
    if arch == V3_MODEL_KEY or loader == V3_LOADER:
        caveats.extend(_validate_v3(cfg, arch, loader, rule, backend, secagg, privacy, attack))
    if loader == "function_graph_manifest" and rule == "fltrust":
        raise UnsupportedModeError(
            "aggregation.rule='fltrust' with dataset.loader='function_graph_manifest' is not "
            "supported: the historical FLTrust variant takes its root data from client_00, "
            "and the reserved fltrust_root manifest is not wired into the loop (its graphs "
            "share exact contents with client_train; see split_report.json)."
        )
    if loader in {"smartbugs_function_graph", "smartbugs_graph"}:
        caveats.append(
            f"dataset.loader={loader!r} uses the legacy random graph-level train/test split: "
            "exact duplicate graphs, misattributed parse copies and same-contract functions "
            "fall on both sides, and the test set is evaluated every round. Use "
            "dataset.loader='function_graph_manifest' for confirmatory results."
        )

    if secagg:
        caveats.append(SECAGG_CAVEAT)

    if rule == "fltrust":
        caveats.append(
            "aggregation.rule='fltrust' is the HISTORICAL variant ("
            + AGGREGATION_RULES["fltrust"]
            + "); the root data overlaps client_00, which is malicious whenever "
            "client attacks are enabled. Use it only to reproduce historical runs."
        )
    if rule in {"fltrust", "krum"}:
        caveats.append(
            f"with aggregation.rule={rule!r} validators check aggregation arithmetic only"
            + (
                "; trust weights are taken from the aggregator because validators hold "
                "no root data."
                if rule == "fltrust"
                else "; the Multi-Krum selection is recomputed by each validator."
            )
        )

    if privacy.get("dp_enabled", False):
        mechanism = privacy.get("dp_mechanism", "legacy_batch_clip")
        if mechanism not in DP_MECHANISMS:
            raise UnsupportedModeError(f"unknown privacy.dp_mechanism {mechanism!r}")
        if mechanism == "legacy_batch_clip":
            caveats.append(
                "privacy.dp_mechanism='legacy_batch_clip' ("
                + DP_MECHANISMS[mechanism]
                + "); do not report epsilon for this run."
            )
        else:
            caveats.append(
                "privacy.dp_mechanism='dpsgd_per_example': models containing BatchNorm "
                "are rejected at training time; epsilon must be computed per client from "
                "q_i = batch_size / n_i and the realised number of steps."
            )

    if backend != "mock":
        caveats.append(
            f"blockchain.backend={backend!r}: every transaction is signed by a single key, "
            "validators read the adapter's in-process mirror ledger rather than chain "
            "state, and finalize_round() is computed off-chain."
        )

    caveats.append(LIFECYCLE_CAVEAT)
    return caveats


def mode_summary(cfg: dict[str, Any]) -> dict[str, str]:
    """Machine-readable mode labels recorded alongside a run's results."""
    privacy = cfg.get("privacy", {})
    dp = "off"
    if privacy.get("dp_enabled", False):
        dp = privacy.get("dp_mechanism", "legacy_batch_clip")
    extra = {}
    if cfg.get("model", {}).get("architecture") == V3_MODEL_KEY:
        extra = {"model": V3_MODEL_KEY,
                 "training_evidence": "unavailable:FunctionGATv3_no_node_attribution"}
    return {
        **extra,
        "aggregation": _rule(cfg),
        "secure_aggregation": (
            "simulated_masking_no_confidentiality"
            if privacy.get("secagg_enabled", False) else "off"
        ),
        "dp_mechanism": dp,
        "chain_backend": cfg.get("blockchain", {}).get("backend", "mock"),
        "lifecycle_backend": "mock_json_offchain",
    }


def refuse_existing_outputs(out_root: str) -> None:
    """Refuse to run if out_root already holds files from an earlier run."""
    if os.path.isdir(out_root) and any(os.scandir(out_root)):
        raise FileExistsError(
            f"{out_root} already contains outputs; refusing to overwrite a previous "
            "experiment's artifacts. Choose a new --experiment-name."
        )
