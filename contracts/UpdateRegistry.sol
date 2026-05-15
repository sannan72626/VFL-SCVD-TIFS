// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

import "@openzeppelin/contracts/access/AccessControl.sol";

/**
 * @title UpdateRegistry
 * @notice Stores per-(round, clientId) update hashes on-chain.
 *         Only addresses holding the CLIENT_ROLE may submit hashes.
 *         Mirrors the UpdateRegistry concept in mock_chain.py.
 *
 * Deployment checklist:
 *   1. Deploy this contract.
 *   2. Call grantRole(CLIENT_ROLE, <client_address>) for each participant.
 *   3. Point PureChainAdapter.update_registry_address at the deployed address.
 */
contract UpdateRegistry is AccessControl {
    bytes32 public constant CLIENT_ROLE = keccak256("CLIENT_ROLE");

    struct UpdateEntry {
        bytes32 updateHash;
        uint256 timestamp;
        bool exists;
    }

    // round => clientId => UpdateEntry
    mapping(uint256 => mapping(string => UpdateEntry)) private _updates;

    // round => clientIds (for enumeration)
    mapping(uint256 => string[]) private _clientsForRound;

    event UpdateSubmitted(
        uint256 indexed round,
        string indexed clientId,
        bytes32 updateHash,
        uint256 timestamp
    );

    constructor(address admin) {
        _grantRole(DEFAULT_ADMIN_ROLE, admin);
    }

    /**
     * @notice Register a client's update hash for a given round.
     * @param round_      The federated learning round number.
     * @param clientId    Off-chain identifier string for the client.
     * @param updateHash  SHA-256 hash of the client's update artifact (hex -> bytes32).
     */
    function submitUpdate(
        uint256 round_,
        string calldata clientId,
        bytes32 updateHash
    ) external onlyRole(CLIENT_ROLE) {
        require(!_updates[round_][clientId].exists, "UpdateRegistry: already submitted");
        _updates[round_][clientId] = UpdateEntry({
            updateHash: updateHash,
            timestamp: block.timestamp,
            exists: true
        });
        _clientsForRound[round_].push(clientId);
        emit UpdateSubmitted(round_, clientId, updateHash, block.timestamp);
    }

    /**
     * @notice Retrieve the update entry for a specific (round, clientId) pair.
     */
    function getUpdate(uint256 round_, string calldata clientId)
        external
        view
        returns (bytes32 updateHash, uint256 timestamp, bool exists)
    {
        UpdateEntry storage e = _updates[round_][clientId];
        return (e.updateHash, e.timestamp, e.exists);
    }

    /**
     * @notice Return all client IDs that submitted for a given round.
     */
    function getClientsForRound(uint256 round_)
        external
        view
        returns (string[] memory)
    {
        return _clientsForRound[round_];
    }
}
