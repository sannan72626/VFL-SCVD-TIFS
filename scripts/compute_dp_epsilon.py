"""Compute (ε, δ)-DP privacy budget for each noise level in the σ sweep.

Uses autodp RDP accounting with subsampling amplification.
Falls back to a manual approximate RDP bound if autodp API differs.
"""
import json
import math
import os

os.makedirs("outputs", exist_ok=True)

sigmas = [0.01, 0.1, 0.5, 1.0]
params = dict(
    n_clients=5,
    n_samples_per_client=400,
    batch_size=32,
    local_epochs=3,
    rounds=15,
    delta=1e-5,
)

steps = (params["n_samples_per_client"] // params["batch_size"]) * params["local_epochs"]
total_steps = steps * params["rounds"]
prob = params["batch_size"] / params["n_samples_per_client"]
delta = params["delta"]

print(f"Steps per round per client: {steps}")
print(f"Total steps: {total_steps}")
print(f"Subsampling probability: {prob:.4f}")
print()

results = {}

try:
    from autodp import mechanism_zoo, transformer_zoo

    for sigma in sigmas:
        gauss = mechanism_zoo.GaussianMechanism(sigma=sigma)
        subsample = transformer_zoo.AmplificationBySampling()
        compose  = transformer_zoo.Composition()
        # API in autodp 0.2.x: amplify single step, then compose T times
        subsampled = subsample(gauss, prob=prob)
        rdp = compose([subsampled], [total_steps])
        raw = rdp.get_eps(delta=delta)
        eps = raw[0] if isinstance(raw, (tuple, list)) else float(raw)
        results[str(sigma)] = {"sigma": sigma, "epsilon": round(eps, 6),
                               "delta": delta, "method": "autodp_rdp"}
        print(f"sigma={sigma:5.2f} → ε={eps:.4f} (δ=1e-5)  [autodp RDP]")

except Exception as e:
    print(f"autodp error: {e}")
    print("Falling back to manual approximate RDP bound.\n")

    for sigma in sigmas:
        alpha = 10
        # Subsampled Gaussian RDP (Mironov 2017): q²·α/(2σ²) per step
        eps_rdp = total_steps * prob ** 2 * alpha / (2.0 * sigma ** 2)
        # Convert RDP(α) → (ε,δ)-DP: ε = ε_rdp(α) + log(1/δ)/(α-1)
        eps = eps_rdp + math.log(1.0 / delta) / (alpha - 1)
        results[str(sigma)] = {"sigma": sigma, "epsilon": round(eps, 6),
                               "delta": delta, "method": "manual_approx_rdp"}
        print(f"sigma={sigma:5.2f} → ε={eps:.4f} (δ=1e-5)  [approximate RDP, α={alpha}]")

with open("outputs/dp_epsilon.json", "w") as f:
    json.dump(results, f, indent=2)

print(f"\nSaved → outputs/dp_epsilon.json")
