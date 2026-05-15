// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

import "@openzeppelin/contracts/access/AccessControl.sol";

/**
 * @title ModelRegistry
 * @notice Stores per-round global model hash, aggregation rule, client
 *         weights (in basis points), and the map of per-client update hashes.
 *         Only addresses holding the AGGREGATOR_ROLE may write.
 *
 * Weight encoding: weights are floats on the Python side; multiply by 10_000
 * before submitting (basis-point precision) and divide on read.
 *
 * Deployment checklist:
 *   1. Deploy this contract.
 *   2. Call grantRole(AGGREGATOR_ROLE, <aggregator_address>).
 *   3. Point PureChainAdapter.model_registry_address at the deployed address.
 */
contract ModelRegistry is AccessControl {
    bytes32 public constant AGGREGATOR_ROLE = keccak256("AGGREGATOR_ROLE");

    struct ClientWeightEntry {
        string  clientId;
        uint32  weightBps;      // weight * 10_000, e.g. 0.25 -> 2500
        bytes32 updateHash;
    }

    struct GlobalEntry {
        bytes32 globalModelHash;
        string  aggregationRule;
        uint256 timestamp;
        bool    exists;
    }

    // round => GlobalEntry
    mapping(uint256 => GlobalEntry) private _globals;

    // round => array of per-client entries (for validator recomputation)
    mapping(uint256 => ClientWeightEntry[]) private _clientEntries;

    event GlobalSubmitted(
        uint256 indexed round,
        bytes32 globalModelHash,
        string  aggregationRule,
        uint256 timestamp
    );

    constructor(address admin) {
        _grantRole(DEFAULT_ADMIN_ROLE, admin);
    }

    /**
     * @notice Aggregator commits the global model hash and per-client metadata.
     * @param round_           The FL round number.
     * @param globalModelHash  SHA-256 hash of the distributed global model.
     * @param aggregationRule  Human-readable rule identifier, e.g. "weighted_fedavg".
     * @param clientIds        Ordered list of client identifier strings.
     * @param weightsBps       Corresponding weights in basis points (sum must equal 10000).
     * @param updateHashes     Per-client update hashes in the same order as clientIds.
     */
    function submitGlobal(
        uint256 round_,
        bytes32 globalModelHash,
        string calldata aggregationRule,
        string[] calldata clientIds,
        uint32[] calldata weightsBps,
        bytes32[] calldata updateHashes
    ) external onlyRole(AGGREGATOR_ROLE) {
        require(!_globals[round_].exists, "ModelRegistry: already submitted");
        require(
            clientIds.length == weightsBps.length &&
            clientIds.length == updateHashes.length,
            "ModelRegistry: array length mismatch"
        );

        uint32 totalBps = 0;
        for (uint256 i = 0; i < weightsBps.length; i++) {
            totalBps += weightsBps[i];
        }
        require(totalBps == 10_000, "ModelRegistry: weights must sum to 10000 bps");

        _globals[round_] = GlobalEntry({
            globalModelHash: globalModelHash,
            aggregationRule: aggregationRule,
            timestamp: block.timestamp,
            exists: true
        });

        for (uint256 i = 0; i < clientIds.length; i++) {
            _clientEntries[round_].push(ClientWeightEntry({
                clientId:   clientIds[i],
                weightBps:  weightsBps[i],
                updateHash: updateHashes[i]
            }));
        }

        emit GlobalSubmitted(round_, globalModelHash, aggregationRule, block.timestamp);
    }

    /**
     * @notice Fetch the global entry for a round.
     */
    function getGlobal(uint256 round_)
        external
        view
        returns (bytes32 globalModelHash, string memory aggregationRule, uint256 timestamp, bool exists)
    {
        GlobalEntry storage e = _globals[round_];
        return (e.globalModelHash, e.aggregationRule, e.timestamp, e.exists);
    }

    /**
     * @notice Fetch the per-client weight and hash entries for a round.
     *         Validators call this to reproduce the aggregation.
     */
    function getClientEntries(uint256 round_)
        external
        view
        returns (ClientWeightEntry[] memory)
    {
        return _clientEntries[round_];
    }
}
