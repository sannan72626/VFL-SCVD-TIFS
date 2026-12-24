#!/bin/bash
# Emits repo<TAB>commit<TAB>license<TAB>size<TAB>path for the frozen E12 selection rule.
REPOS="Thegaram/device-rental-platform yaronhb/smartcontract_iot_mng-org_poc tiwariadarsh/Secure-IoT-Data-Access-Management-System-using-Blockchain chronicled/open-registry-ethereum ssimunic/iot-device-management song-guo/sharemud Robonomics/robonomics_contracts shuzang/BBRAC SiddharthJoy/blockchain-based-access-control-with-two-factor-authentication iotexproject/ioID-contracts sandrasprasad/IoT-driven-blockchain-platform-for-drug-supply-chain-transparency buraqkhan/Medical-IOT-SmartContract rokibulroni/IoTSecurityBlockchain iagotd/edge-chain GodwinOkwuibe/Smart-Contract-for-P2P-Energy-Trading-in-a-Blockchain-platform BEC2020/GridMix Yassin-MT/EETP changchaishi/et-smart-contract-truffle aalaoui12/energy-trading tzi21/p2p-energy-trading-smart-contracts BlockInfinity/SmartMeterSignatureVerification Ellops/solargrid-p2p"
PATH_EXCL='node_modules|openzeppelin|(^|/)lib/|[Tt]est|[Mm]igrations|[Mm]ock|[Ii]nterface|(^|/)I[A-Z][A-Za-z]*\\.sol$|MetaCoin|ConvertLib|(^|/)ens/|(^|/)(ERC20|ABDKMathQuad|ECRecovery|MerkleProof|Lock|HelloBlockchain)\\.sol$|^truffle/'
for r in $REPOS; do
  b=$(gh api "repos/$r" --jq .default_branch)
  lic=$(gh api "repos/$r" --jq '.license.spdx_id // "none"')
  sha=$(gh api "repos/$r/commits/$b" --jq .sha)
  gh api "repos/$r/git/trees/$sha?recursive=1" --jq "[.tree[] | select(.type==\"blob\") | select(.path|endswith(\".sol\")) | select(.size>=50) | select(.path|test(\"$PATH_EXCL\")|not) | \"\(.size)\t\(.path)\"] | .[]" | sed "s|^|$r\t$sha\t$lic\t|"
done
