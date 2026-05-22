"""Compute (ε, δ)-DP privacy budget for FunctionGAT FL DP experiments.

DP mechanism: per-batch gradient clipping + Gaussian noise (DP-SGD style),
applied at every mini-batch step during local training.

Privacy accounting: autodp SubsampleGaussianMechanism with Poisson subsampling.
  q   = batch_size / n_local_samples   (sampling rate per step)
  T   = local_steps_per_round * n_rounds   (total compositions)
  local_steps_per_round = local_epochs * ceil(n_local_samples / batch_size)
"""
import json, math, os
from pathlib import Path

ROOT = Path(__file__).parent.parent
os.makedirs(ROOT / "outputs", exist_ok=True)

sigmas      = [0.5, 1.0, 2.0]
n_samples   = 3209   # IID: ~3209 samples per client (16047 / 5 clients)
batch_size  = 64
local_epochs = 3
n_rounds    = 15
delta       = 1e-5

steps_per_round = local_epochs * math.ceil(n_samples / batch_size)
T_total     = steps_per_round * n_rounds
q           = batch_size / n_samples

print("FunctionGAT FL DP-SGD accounting (per-batch gradient noise)")
print(f"  n_samples/client = {n_samples}  batch_size = {batch_size}")
print(f"  local_epochs = {local_epochs}  n_rounds = {n_rounds}")
print(f"  steps/round = {steps_per_round}  T_total = {T_total}")
print(f"  q (sampling rate) = {q:.5f}  delta = {delta}")
print()

results = {}

try:
    from autodp import mechanism_zoo

    for sigma in sigmas:
        mech = mechanism_zoo.SubsampleGaussianMechanism(
            {'prob': q, 'sigma': sigma, 'coeff': T_total}
        )
        raw = mech.get_eps(delta=delta)
        eps = raw[0] if isinstance(raw, (list, tuple)) else float(raw)
        results[str(sigma)] = {
            "sigma": sigma, "epsilon": round(eps, 6), "delta": delta,
            "q": round(q, 6), "T_total": T_total, "method": "autodp_SubsampleGaussian",
        }
        print(f"  sigma={sigma:.1f}  q={q:.4f}  T={T_total}"
              f"  ->  ε={eps:.4f}  (δ={delta})")

except Exception as e:
    print(f"autodp error: {e}")
    # Analytic fallback
    for sigma in sigmas:
        alpha = max(2, int(1 + math.sqrt(2 * T_total * math.log(1/delta)) * sigma))
        rdp = T_total * q**2 * alpha / (2 * sigma**2)
        eps = rdp + math.log(1/delta) / (alpha - 1)
        results[str(sigma)] = {
            "sigma": sigma, "epsilon": round(eps, 6), "delta": delta,
            "q": round(q, 6), "T_total": T_total, "method": "analytic_approx",
        }
        print(f"  sigma={sigma:.1f}  ->  ε≈{eps:.4f}  [analytic]")

out_path = ROOT / "outputs" / "dp_epsilon_fn.json"
with open(out_path, "w") as f:
    json.dump(results, f, indent=2)
print(f"\nSaved -> {out_path}")
