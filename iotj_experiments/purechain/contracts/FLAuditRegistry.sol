// SPDX-License-Identifier: MIT
pragma solidity 0.8.20;

/// @title FLAuditRegistry (IoT-J E8, iotj_experiments/PROTOCOL_E8.md section 1)
/// @notice Role-bound, write-once records of a replay-verified federated round, an
///         on-chain q-of-n quorum that finalizes or rejects each round, and a
///         function-level finding lifecycle that accepts only findings produced by
///         an on-chain-finalized model.
contract FLAuditRegistry {
    // ------------------------------------------------------------------ roles
    address public immutable owner;
    uint8   public immutable quorum;
    bool    public isSealed;

    address public aggregator;
    address public gateway;
    mapping(address => bool)   public isValidator;
    mapping(address => string) public clientIdOf;      // "" = not a client
    address[] public clients;
    address[] public validators;

    // ------------------------------------------------------------------ rounds
    uint8 constant NONE = 0; uint8 constant POSTED = 1;
    uint8 constant FINALIZED = 2; uint8 constant REJECTED = 3;

    struct Round {
        uint8   status;
        uint8   nUpdates;
        uint8   nOk;
        uint8   nReject;
        bytes32 posted;          // candidate digest posted by the aggregator
        bytes32 accepted;        // set on FINALIZED
        string  metadataJson;    // aggregation rule, weights, client update hashes, evidence hash
    }
    struct Verdict {
        address validator;
        uint8   verdict;         // 1 = OK, 2 = REJECT
        bytes32 recomputed;
        bytes32 reported;
        bool    counted;         // false if it arrived after the decision
    }
    mapping(uint256 => Round) private _rounds;
    mapping(uint256 => mapping(address => bytes32)) public updateOf;  // round => client => hash
    mapping(uint256 => address[]) private _updaters;
    mapping(uint256 => Verdict[]) private _verdicts;
    mapping(uint256 => mapping(address => bool)) public hasVoted;

    // ------------------------------------------------------------------ findings
    uint8 constant F_NONE = 0; uint8 constant F_REPORTED = 1; uint8 constant F_VERIFIED = 2;
    uint8 constant F_PATCHED = 3; uint8 constant F_CLOSED = 4;

    struct Finding {
        bytes32 sourceHash;
        bytes32 functionKey;
        uint256 round;
        bytes32 modelDigest;
        bytes32 recordDigest;
        uint8   vulnClass;
        uint8   confidence;
        uint8   state;
        uint8   confirmations;
        uint8   closures;
        bytes32 patchedSourceHash;
        bytes32 reassessDigest;
        uint8   reassessClass;
    }
    mapping(bytes32 => Finding) private _findings;
    mapping(bytes32 => mapping(address => bool)) public hasConfirmed;
    mapping(bytes32 => mapping(address => bool)) public hasClosed;
    bytes32[] public findingIds;

    // ------------------------------------------------------------------ events
    event RolesSealed(uint8 clients, uint8 validators, uint8 quorum);
    event UpdateCommitted(uint256 indexed round, address indexed client, bytes32 updateHash);
    event GlobalPosted(uint256 indexed round, bytes32 digest);
    event VerdictSubmitted(uint256 indexed round, address indexed validator, uint8 verdict,
                           bytes32 recomputed, bool counted);
    event RoundFinalized(uint256 indexed round, bytes32 accepted);
    event RoundRejected(uint256 indexed round, bytes32 posted);
    event FindingReported(bytes32 indexed id, uint256 round, bytes32 modelDigest, uint8 vulnClass);
    event FindingStateChanged(bytes32 indexed id, uint8 state);

    constructor(uint8 quorum_) {
        owner = msg.sender;
        quorum = quorum_;
    }

    // ------------------------------------------------------------------ registration
    modifier onlyOwnerUnsealed() {
        require(msg.sender == owner, "not owner");
        require(!isSealed, "sealed");
        _;
    }

    function registerClient(address a, string calldata clientId) external onlyOwnerUnsealed {
        require(bytes(clientId).length > 0 && bytes(clientIdOf[a]).length == 0, "bad client");
        clientIdOf[a] = clientId;
        clients.push(a);
    }

    function registerValidator(address a) external onlyOwnerUnsealed {
        require(!isValidator[a], "dup validator");
        isValidator[a] = true;
        validators.push(a);
    }

    function setAggregator(address a) external onlyOwnerUnsealed { aggregator = a; }
    function setGateway(address a) external onlyOwnerUnsealed { gateway = a; }

    function seal() external onlyOwnerUnsealed {
        require(aggregator != address(0) && gateway != address(0), "roles missing");
        require(clients.length > 0, "no clients");
        require(quorum > 0 && validators.length >= quorum && 2 * uint256(quorum) > validators.length,
                "bad quorum");
        isSealed = true;
        emit RolesSealed(uint8(clients.length), uint8(validators.length), quorum);
    }

    // ------------------------------------------------------------------ rounds
    function submitUpdate(uint256 round, bytes32 updateHash) external {
        require(isSealed, "not sealed");
        require(bytes(clientIdOf[msg.sender]).length > 0, "not client");
        require(round == 1 || _rounds[round - 1].status == FINALIZED, "previous round not finalized");
        Round storage r = _rounds[round];
        require(r.status == NONE, "candidate already posted");
        require(updateOf[round][msg.sender] == bytes32(0), "duplicate update");
        require(updateHash != bytes32(0), "empty hash");
        updateOf[round][msg.sender] = updateHash;
        _updaters[round].push(msg.sender);
        r.nUpdates += 1;
        emit UpdateCommitted(round, msg.sender, updateHash);
    }

    function submitGlobal(uint256 round, bytes32 digest, string calldata metadataJson) external {
        require(msg.sender == aggregator, "not aggregator");
        Round storage r = _rounds[round];
        require(r.status == NONE, "already posted");
        require(r.nUpdates == clients.length, "missing updates");
        require(digest != bytes32(0), "empty digest");
        r.status = POSTED;
        r.posted = digest;
        r.metadataJson = metadataJson;
        emit GlobalPosted(round, digest);
    }

    function submitVerdict(uint256 round, uint8 verdict, bytes32 recomputed, bytes32 reported) external {
        require(isValidator[msg.sender], "not validator");
        Round storage r = _rounds[round];
        require(r.status != NONE, "no candidate");
        require(!hasVoted[round][msg.sender], "duplicate verdict");
        require(reported == r.posted, "reported != posted");
        require(verdict == 1 || verdict == 2, "bad verdict");
        require(verdict == 2 || recomputed == r.posted, "OK requires recomputed == posted");
        hasVoted[round][msg.sender] = true;
        bool counted = r.status == POSTED;
        _verdicts[round].push(Verdict(msg.sender, verdict, recomputed, reported, counted));
        emit VerdictSubmitted(round, msg.sender, verdict, recomputed, counted);
        if (!counted) return;
        if (verdict == 1) {
            r.nOk += 1;
            if (r.nOk >= quorum) {
                r.status = FINALIZED;
                r.accepted = r.posted;
                emit RoundFinalized(round, r.posted);
            }
        } else {
            r.nReject += 1;
            if (uint256(r.nReject) > validators.length - quorum) {
                r.status = REJECTED;
                emit RoundRejected(round, r.posted);
            }
        }
    }

    // ------------------------------------------------------------------ findings
    function findingId(bytes32 sourceHash, bytes32 functionKey, uint256 round, bytes32 modelDigest)
        public pure returns (bytes32)
    {
        return keccak256(abi.encode(sourceHash, functionKey, round, modelDigest));
    }

    function reportFinding(bytes32 sourceHash, bytes32 functionKey, uint256 round, bytes32 modelDigest,
                           uint8 vulnClass, bytes32 recordDigest, uint8 confidence)
        external returns (bytes32 id)
    {
        require(msg.sender == gateway, "not gateway");
        Round storage r = _rounds[round];
        require(r.status == FINALIZED && r.accepted == modelDigest, "model not finalized");
        require(vulnClass > 0 && recordDigest != bytes32(0), "bad finding");
        id = findingId(sourceHash, functionKey, round, modelDigest);
        require(_findings[id].state == F_NONE, "duplicate finding");
        Finding storage f = _findings[id];
        f.sourceHash = sourceHash; f.functionKey = functionKey; f.round = round;
        f.modelDigest = modelDigest; f.recordDigest = recordDigest; f.vulnClass = vulnClass;
        f.confidence = confidence; f.state = F_REPORTED;
        findingIds.push(id);
        emit FindingReported(id, round, modelDigest, vulnClass);
    }

    function confirmFinding(bytes32 id, bytes32 recordDigest) external {
        require(isValidator[msg.sender], "not validator");
        Finding storage f = _findings[id];
        require(f.state == F_REPORTED, "not reported");
        require(!hasConfirmed[id][msg.sender], "duplicate confirmation");
        require(recordDigest == f.recordDigest, "record mismatch");
        hasConfirmed[id][msg.sender] = true;
        f.confirmations += 1;
        if (f.confirmations >= quorum) {
            f.state = F_VERIFIED;
            emit FindingStateChanged(id, F_VERIFIED);
        }
    }

    function patchFinding(bytes32 id, bytes32 patchedSourceHash, bytes32 reassessDigest, uint8 reassessClass)
        external
    {
        require(msg.sender == gateway, "not gateway");
        Finding storage f = _findings[id];
        require(f.state == F_VERIFIED, "not verified");
        require(patchedSourceHash != bytes32(0) && patchedSourceHash != f.sourceHash, "bad patch");
        f.patchedSourceHash = patchedSourceHash;
        f.reassessDigest = reassessDigest;
        f.reassessClass = reassessClass;
        f.state = F_PATCHED;
        emit FindingStateChanged(id, F_PATCHED);
    }

    function confirmClosure(bytes32 id, bytes32 reassessDigest) external {
        require(isValidator[msg.sender], "not validator");
        Finding storage f = _findings[id];
        require(f.state == F_PATCHED, "not patched");
        require(!hasClosed[id][msg.sender], "duplicate closure");
        require(reassessDigest == f.reassessDigest, "reassessment mismatch");
        hasClosed[id][msg.sender] = true;
        f.closures += 1;
        if (f.closures >= quorum && f.reassessClass == 0) {
            f.state = F_CLOSED;
            emit FindingStateChanged(id, F_CLOSED);
        }
    }

    // ------------------------------------------------------------------ views
    function getRound(uint256 round) external view returns (
        uint8 status, uint8 nUpdates, uint8 nOk, uint8 nReject,
        bytes32 posted, bytes32 accepted, string memory metadataJson)
    {
        Round storage r = _rounds[round];
        return (r.status, r.nUpdates, r.nOk, r.nReject, r.posted, r.accepted, r.metadataJson);
    }

    function getUpdates(uint256 round) external view returns (
        address[] memory accounts, string[] memory clientIds, bytes32[] memory hashes)
    {
        address[] storage us = _updaters[round];
        accounts = new address[](us.length);
        clientIds = new string[](us.length);
        hashes = new bytes32[](us.length);
        for (uint256 i = 0; i < us.length; i++) {
            accounts[i] = us[i];
            clientIds[i] = clientIdOf[us[i]];
            hashes[i] = updateOf[round][us[i]];
        }
    }

    function getVerdicts(uint256 round) external view returns (Verdict[] memory) {
        return _verdicts[round];
    }

    function getFinding(bytes32 id) external view returns (Finding memory) {
        return _findings[id];
    }

    function getRoles() external view returns (
        address owner_, address aggregator_, address gateway_, address[] memory clients_,
        address[] memory validators_, uint8 quorum_, bool sealed_)
    {
        return (owner, aggregator, gateway, clients, validators, quorum, isSealed);
    }

    function findingCount() external view returns (uint256) { return findingIds.length; }
}
