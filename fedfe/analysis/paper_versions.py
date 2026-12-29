"""Exact historical implementation fingerprints, for reading completed measurements only."""
# The original worker, proof engine and single-machine session were measured
# together. Never silently mix an old component with a new one.
DELIVERY = {
    "configs/cohort_inputs.json": "e8b44dc2a3f4b8c6d2bf35e636f418915b607ee41837e2c449750993e31e1197",
    "experiments/cohort_worker.py": "eb74d18e4d37ff0d1239e89b0a6f094562cc6e21ea036ec13f840195486001d6",
    "fedfe/range_check/review.py": "7a74eaed636f9a7ee30a6462061ffcce795c0d6f62ae558d4a07d5f5d80ac038",
    "fedfe/crypto/cost_meter.py": "28c703a3bbbc19a734576ea768b6be85d1a4da958864d3f43f24ffbf94d95539",
    "fedfe/crypto/protocol.py": "f219bca5c96381d5779956fecd2fda4d824fd2fe0581212997bcf8bf5e565136",
    "fedfe/crypto/verification.py": "738537e76daefdca9b059b6c0b2c10241bd54b61ca68172b098264c53757525a",
    "fedfe/crypto/block_proof.py": "05b9555bb42066c71a2df70b3b360705125f8ba27a5ebc6b8b657f5c606e2f48",
    "fedfe/crypto/distribution.py": "6a1f18ad808e841c1f6e395b553733d157558193363409337bffc597cc7ab89d"
}

BLOCK = DELIVERY["fedfe/crypto/block_proof.py"]
COST_PROTOCOL = "9db9415b2de7635671b7fcc9d7261c35c9abc4641ccabf4f2c83bbf569d095c5"
