"""Short actual-data GPU fits for both encoders, without touching comparison outputs."""
import json
import pickle
from pathlib import Path
import sys
import time
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.models.graph_survival import resolve_device, fit, predict, distribution


def main():
    torch.set_num_threads(1)
    device = resolve_device("cuda")
    print("GPU:",torch.cuda.get_device_name(device),"HIP:",torch.version.hip,"PyTorch:",torch.__version__,flush=True)
    with (ROOT / "data/predictions/encoder_depth/store_v1.pkl").open("rb") as fh:
        st = pickle.load(fh)["store"]
    af = st.att_fold["puzzle"]
    train = np.flatnonzero((af != 0) & (af != 1))[:128]
    val = np.flatnonzero(af == 1)[:64]
    rows = []
    for encoder in ("gine","gat"):
        cfg = dict(d=64,layers=6,hidden=64,dropout=.1,lr=.001,encoder=encoder,heads=4)
        torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        net,hc,info = fit(st,train,val,cfg,0,10,max_epochs=2,patience=2,lr=.001,device=device)
        sid,logits = predict(net,st,val,cfg,hc)
        p,tail,_ = distribution(logits)
        assert next(net.parameters()).is_cuda
        assert np.isfinite(p).all() and np.allclose(p.sum(1)+tail,1,atol=1e-5)
        torch.cuda.synchronize(device)
        rows.append(dict(encoder=encoder,layers=6,seconds=time.perf_counter()-start,
                         peak_memory_mb=torch.cuda.max_memory_allocated(device)/1024**2,
                         n_validation_snapshots=len(sid),**info))
        print(json.dumps(rows[-1]),flush=True)
    (ROOT / "results/encoder_depth/gpu_verification.json").write_text(json.dumps(rows,indent=2))


if __name__ == "__main__":
    main()
