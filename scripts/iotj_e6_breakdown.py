"""E6 supplementary: split bound-inference cost into identity check vs forward (host, 1 thread)."""
import json, os, time, statistics, sys, yaml, torch
sys.path.insert(0, '.')
from torch_geometric.data import Batch
from src import graph_v3 as G, model_binding as mb
from src.fgat_v3_federated import load_run_checkpoint_v3
from src.model import build_model_from_config
from src.model_dispatch import graph_forward
torch.set_num_threads(1)
rd = 'iotj_experiments/runs/cv/iotj_cv_f0_s20261124_fedavg'
cfg = yaml.safe_load(open(f'{rd}/config_used.yaml'))
model, side = load_run_checkpoint_v3(f'{rd}/results/artifacts/global_model_final_stage.pt', lambda: build_model_from_config(cfg))
ident = mb.ActiveModelIdentity(state_digest=side['model_state_sha256'], raw_state_sha256=side['model_state_raw_sha256'], origin=side['model_origin'], accepted_round=side['model_accepted_round'])
model.eval()
sample = json.load(open('iotj_experiments/e6/sample.json'))['functions']
chk, fwd, bound = [], [], []
for fn in sample:
    raw = open(fn['path'], 'rb').read(); ctx = G.FileContext(raw)
    node = next(n for n in G.function_nodes(ctx.tree.root_node) if (n.start_byte, n.end_byte) == (fn['start_byte'], fn['end_byte']))
    b = Batch.from_data_list([G.to_data(G.build_function(ctx, node))])
    t = time.perf_counter(); mb.check_model_identity(model, ident); chk.append(time.perf_counter() - t)
    t = time.perf_counter()
    with torch.no_grad(): graph_forward(model, b)
    fwd.append(time.perf_counter() - t)
    t = time.perf_counter()
    with mb.bound_inference(model, ident): graph_forward(model, b)
    bound.append(time.perf_counter() - t)
m = lambda x: round(1e3 * statistics.median(x), 2)
out = {"threads": 1, "n": len(sample), "identity_check_median_ms": m(chk), "forward_no_grad_median_ms": m(fwd), "bound_inference_median_ms": m(bound)}
json.dump(out, open('iotj_experiments/results/e6/host_inference_breakdown.json', 'w'), indent=1); print(out)
