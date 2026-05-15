// SPDX-License-Identifier: MIT
pragma solidity >=0.8.19;

contract VulnLifecycle {
    enum State { REPORTED, VERIFIED, PATCHED, CLOSED }

    struct VulnEntry {
        bytes32 contractHash;
        uint8   vulnClass;       // 0=clean,1=reentrancy,2=overflow,3=timestamp
        bytes32 evidenceHash;
        uint256 round;
        uint8   confidence;      // 0-100
        State   state;
        bytes32 patchedHash;
        bytes32 auditHash;
        uint256 reportedAt;
        uint256 verifiedAt;
        uint256 patchedAt;
        uint256 closedAt;
        uint8   quorumCount;
    }

    mapping(bytes32 => VulnEntry) public entries;
    bytes32[]                      public entryIds;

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
        // Deterministic id: no block.timestamp so Python can pre-compute it.
        id = keccak256(abi.encodePacked(contractHash, round));
        entries[id] = VulnEntry({
            contractHash: contractHash,
            vulnClass:    vulnClass,
            evidenceHash: evidenceHash,
            round:        round,
            confidence:   confidence,
            state:        State.REPORTED,
            patchedHash:  bytes32(0),
            auditHash:    bytes32(0),
            reportedAt:   block.timestamp,
            verifiedAt:   0,
            patchedAt:    0,
            closedAt:     0,
            quorumCount:  0
        });
        entryIds.push(id);
        emit VulnReported(id, vulnClass, round, evidenceHash);
    }

    function verifyVuln(bytes32 id, uint8 quorumCount) external {
        require(entries[id].state == State.REPORTED, "Wrong state");
        entries[id].state = State.VERIFIED;
        entries[id].quorumCount = quorumCount;
        entries[id].verifiedAt = block.timestamp;
        emit VulnVerified(id, quorumCount);
    }

    function patchVuln(bytes32 id, bytes32 newContractHash) external {
        require(entries[id].state == State.VERIFIED, "Wrong state");
        entries[id].state = State.PATCHED;
        entries[id].patchedHash = newContractHash;
        entries[id].patchedAt = block.timestamp;
        emit VulnPatched(id, newContractHash);
    }

    function closeVuln(bytes32 id, bytes32 auditHash) external {
        require(entries[id].state == State.PATCHED, "Wrong state");
        entries[id].state = State.CLOSED;
        entries[id].auditHash = auditHash;
        entries[id].closedAt = block.timestamp;
        emit VulnClosed(id, auditHash);
    }

    function getEntry(bytes32 id)
        external view returns (VulnEntry memory) {
        return entries[id];
    }

    function getEntryCount() external view returns (uint256) {
        return entryIds.length;
    }
}
