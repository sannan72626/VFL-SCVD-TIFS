// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

import "@openzeppelin/contracts/access/AccessControl.sol";

/**
 * @title VerificationLog
 * @notice Stores per-(round, validator) verdicts. Exposes a finalizeRound
 *         view returning the OK/REJECT count and the consensus hash once a
 *         quorum is reached.
 *
 *         Only addresses holding VALIDATOR_ROLE may submit verdicts.
 *         The quorum threshold is set at deploy time and is immutable.
 *
 * Deployment checklist:
 *   1. Deploy with the desired quorum value, e.g. 3 for a 3f+1=4 committee.
 *   2. Call grantRole(VALIDATOR_ROLE, <validator_address>) for each validator.
 *   3. Point PureChainAdapter.verification_log_address at the deployed address.
 */
contract VerificationLog is AccessControl {
    bytes32 public constant VALIDATOR_ROLE = keccak256("VALIDATOR_ROLE");

    /// Minimum number of OK verdicts required to finalize a round.
    uint256 public immutable quorum;

    struct VerdictEntry {
        string  validatorId;
        bool    isOk;
        bytes32 recomputedHash;
        bytes32 reportedHash;
        uint256 timestamp;
    }

    // round => array of verdicts
    mapping(uint256 => VerdictEntry[]) private _verdicts;

    // round => validatorId => already submitted (prevent double-vote)
    mapping(uint256 => mapping(string => bool)) private _submitted;

    event VerdictSubmitted(
        uint256 indexed round,
        string  indexed validatorId,
        bool    isOk,
        bytes32 recomputedHash,
        bytes32 reportedHash,
        uint256 timestamp
    );

    event RoundFinalized(
        uint256 indexed round,
        bool    finalized,
        uint256 numOk,
        uint256 numReject,
        bytes32 consensusHash
    );

    constructor(address admin, uint256 quorum_) {
        require(quorum_ > 0, "VerificationLog: quorum must be > 0");
        quorum = quorum_;
        _grantRole(DEFAULT_ADMIN_ROLE, admin);
    }

    /**
     * @notice Validator submits its verdict for a round.
     * @param round_          The FL round number.
     * @param validatorId     Off-chain identifier string for this validator.
     * @param isOk            True if the recomputed hash matches the reported hash.
     * @param recomputedHash  Hash the validator computed independently.
     * @param reportedHash    Hash the aggregator posted to ModelRegistry.
     */
    function submitVerdict(
        uint256 round_,
        string calldata validatorId,
        bool isOk,
        bytes32 recomputedHash,
        bytes32 reportedHash
    ) external onlyRole(VALIDATOR_ROLE) {
        require(!_submitted[round_][validatorId], "VerificationLog: already voted");
        _submitted[round_][validatorId] = true;
        _verdicts[round_].push(VerdictEntry({
            validatorId:    validatorId,
            isOk:           isOk,
            recomputedHash: recomputedHash,
            reportedHash:   reportedHash,
            timestamp:      block.timestamp
        }));
        emit VerdictSubmitted(round_, validatorId, isOk, recomputedHash, reportedHash, block.timestamp);
    }

    /**
     * @notice Tally verdicts for a round and return finalization status.
     *
     * @return finalized     True iff numOk >= quorum and all OK validators agree
     *                       on the same recomputedHash.
     * @return numOk         Count of OK verdicts.
     * @return numReject     Count of REJECT verdicts.
     * @return consensusHash The agreed hash from OK validators, or bytes32(0) if
     *                       not finalized or no OK verdicts.
     *
     * This is a view — it does not write state. Call an emitting wrapper if you
     * need the RoundFinalized event (e.g. from a keeper/relayer).
     */
    function finalizeRound(uint256 round_)
        external
        view
        returns (bool finalized, uint256 numOk, uint256 numReject, bytes32 consensusHash)
    {
        VerdictEntry[] storage vs = _verdicts[round_];
        for (uint256 i = 0; i < vs.length; i++) {
            if (vs[i].isOk) {
                numOk++;
            } else {
                numReject++;
            }
        }

        if (numOk < quorum) {
            return (false, numOk, numReject, bytes32(0));
        }

        // Verify all OK validators agree on the same recomputedHash.
        bytes32 candidate = bytes32(0);
        bool first = true;
        for (uint256 i = 0; i < vs.length; i++) {
            if (!vs[i].isOk) continue;
            if (first) {
                candidate = vs[i].recomputedHash;
                first = false;
            } else if (vs[i].recomputedHash != candidate) {
                // Quorum met in count but disagreed on hash — not finalized.
                return (false, numOk, numReject, bytes32(0));
            }
        }

        return (true, numOk, numReject, candidate);
    }

    /**
     * @notice Return all verdicts submitted for a round (for off-chain inspection).
     */
    function getVerdicts(uint256 round_)
        external
        view
        returns (VerdictEntry[] memory)
    {
        return _verdicts[round_];
    }
}
