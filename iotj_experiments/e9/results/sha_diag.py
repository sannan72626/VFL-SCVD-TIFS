"""Diagnostic (not an E9 measurement): cost of the identity-check digest on this machine.
Usage: python sha_diag.py <bundle_root>"""
import hashlib, os, sys, time, platform, statistics
sys.path.insert(0, sys.argv[1])
import torch
from src.model_binding import raw_state_digest
torch.manual_seed(0)
n_total, parts = 1_460_000, 30          # ~1.46M float32 parameters, as in the E6 model
state = {f"p{i}": torch.randn(n_total // parts) for i in range(parts)}
buf = os.urandom(n_total * 4)
def bench(fn, reps=20):
    fn(); ts = []
    for _ in range(reps):
        t = time.perf_counter(); fn(); ts.append((time.perf_counter() - t) * 1e3)
    return statistics.median(ts)
plain = bench(lambda: hashlib.sha256(buf).digest())
digest = bench(lambda: raw_state_digest(state))
print(f"{platform.node()} {platform.machine()} openssl={__import__('ssl').OPENSSL_VERSION.split()[1]} "
      f"sha256_5.8MB_ms={plain:.2f} MB_per_s={len(buf)/1e6/(plain/1e3):.0f} raw_state_digest_ms={digest:.2f} "
      f"two_digests_per_inference_ms={2*digest:.1f}")
