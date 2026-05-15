"""Solidity source for the three on-chain registries.

These are kept as Python string constants so purechainlib can compile and
deploy them inline — no separate build toolchain required.

Each contract is intentionally minimal (no OpenZeppelin, no constructor args)
so purechainlib's built-in solc can handle them without extra remappings.
"""

UPDATE_REGISTRY_SOL = """
// SPDX-License-Identifier: MIT
pragma solidity >=0.8.19;

contract UpdateRegistry {
    // round => clientId => updateHash
    mapping(uint256 => mapping(string => bytes32)) public roundClientHash;

    event UpdateCommitted(uint256 indexed round, string clientId, bytes32 updateHash);

    function submitUpdate(
        uint256 round,
        string calldata clientId,
        bytes32 updateHash
    ) external {
        roundClientHash[round][clientId] = updateHash;
        emit UpdateCommitted(round, clientId, updateHash);
    }

    function getUpdateHash(uint256 round, string calldata clientId)
        external
        view
        returns (bytes32)
    {
        return roundClientHash[round][clientId];
    }
}
"""

MODEL_REGISTRY_SOL = """
// SPDX-License-Identifier: MIT
pragma solidity >=0.8.19;

contract ModelRegistry {
    struct GlobalRecord {
        bytes32 globalHash;
        string  metadataJson;
        bool    exists;
    }

    // round => GlobalRecord
    mapping(uint256 => GlobalRecord) private _globals;

    event GlobalCommitted(uint256 indexed round, bytes32 globalHash);

    function submitGlobal(
        uint256 round,
        bytes32 globalHash,
        string calldata metadataJson
    ) external {
        _globals[round] = GlobalRecord(globalHash, metadataJson, true);
        emit GlobalCommitted(round, globalHash);
    }

    function getGlobal(uint256 round)
        external
        view
        returns (bytes32 globalHash, string memory metadataJson)
    {
        GlobalRecord storage r = _globals[round];
        return (r.globalHash, r.metadataJson);
    }
}
"""

VULN_LIFECYCLE_SOL = """
// SPDX-License-Identifier: MIT
pragma solidity >=0.8.19;

contract VulnLifecycle {
    enum State { REPORTED, VERIFIED, PATCHED, CLOSED }

    struct VulnEntry {
        bytes32 contractHash;
        uint8   vulnClass;
        bytes32 evidenceHash;
        uint256 round;
        uint8   confidence;
        uint8   state;
        bytes32 patchedHash;
        bytes32 auditHash;
        uint256 reportedAt;
        uint256 verifiedAt;
        uint256 patchedAt;
        uint256 closedAt;
        uint8   quorumCount;
    }

    mapping(bytes32 => VulnEntry) public entries;
    bytes32[] public entryIds;

    event VulnReported(bytes32 indexed id, uint8 vulnClass,
                       uint256 round, bytes32 evidenceHash);
    event VulnVerified(bytes32 indexed id, uint8 quorumCount);
    event VulnPatched (bytes32 indexed id, bytes32 newHash);
    event VulnClosed  (bytes32 indexed id, bytes32 auditHash);

    function reportVuln(
        bytes32 contractHash,
        uint8   vulnClass,
        bytes32 evidenceHash,
        uint256 round,
        uint8   confidence
    ) external returns (bytes32 id) {
        id = keccak256(abi.encodePacked(contractHash, round));
        entries[id] = VulnEntry(contractHash, vulnClass, evidenceHash, round,
            confidence, 0, bytes32(0), bytes32(0),
            block.timestamp, 0, 0, 0, 0);
        entryIds.push(id);
        emit VulnReported(id, vulnClass, round, evidenceHash);
    }

    function verifyVuln(bytes32 id, uint8 quorumCount) external {
        require(entries[id].state == 0, "Wrong state");
        entries[id].state = 1;
        entries[id].quorumCount = quorumCount;
        entries[id].verifiedAt = block.timestamp;
        emit VulnVerified(id, quorumCount);
    }

    function patchVuln(bytes32 id, bytes32 newContractHash) external {
        require(entries[id].state == 1, "Wrong state");
        entries[id].state = 2;
        entries[id].patchedHash = newContractHash;
        entries[id].patchedAt = block.timestamp;
        emit VulnPatched(id, newContractHash);
    }

    function closeVuln(bytes32 id, bytes32 auditHash) external {
        require(entries[id].state == 2, "Wrong state");
        entries[id].state = 3;
        entries[id].auditHash = auditHash;
        entries[id].closedAt = block.timestamp;
        emit VulnClosed(id, auditHash);
    }

    function getEntryCount() external view returns (uint256) {
        return entryIds.length;
    }
}
"""

VERIFICATION_LOG_SOL = """
// SPDX-License-Identifier: MIT
pragma solidity >=0.8.19;

contract VerificationLog {
    struct VerdictRecord {
        string  validatorId;
        uint8   verdict;          // 1 = OK, 2 = REJECT
        bytes32 recomputedHash;
        bytes32 reportedHash;
    }

    // round => array of verdicts
    mapping(uint256 => VerdictRecord[]) private _verdicts;

    event VerdictSubmitted(
        uint256 indexed round,
        string  validatorId,
        uint8   verdict,
        bytes32 recomputedHash
    );

    function submitVerdict(
        uint256 round,
        string calldata validatorId,
        uint8   verdict,
        bytes32 recomputedHash,
        bytes32 reportedHash
    ) external {
        _verdicts[round].push(VerdictRecord(validatorId, verdict, recomputedHash, reportedHash));
        emit VerdictSubmitted(round, validatorId, verdict, recomputedHash);
    }

    function getVerdicts(uint256 round)
        external
        view
        returns (uint8[] memory verdicts, bytes32[] memory recomputedHashes)
    {
        VerdictRecord[] storage vs = _verdicts[round];
        verdicts          = new uint8[](vs.length);
        recomputedHashes  = new bytes32[](vs.length);
        for (uint256 i = 0; i < vs.length; i++) {
            verdicts[i]         = vs[i].verdict;
            recomputedHashes[i] = vs[i].recomputedHash;
        }
    }
}
"""
