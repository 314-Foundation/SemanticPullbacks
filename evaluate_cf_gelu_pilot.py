"""First 100 samples of the original PVT CF sweep. Only GELU temperature changes."""
import torch
import pandas as pd
from pathlib import Path
from itertools import islice
import evaluate_counterfactuals_pvt_pair as p
import evaluate_counterfactuals as cf
from lib.surrogates import SurrogateGELU, SurrogatePVTAttention

out = Path("results/rebuttal/pvt_gelu_pilot_100")
out.mkdir(parents=True, exist_ok=False)
base, ref = p.load_reference(p.REFERENCE)
ref = ref.iloc[:100]
cf.seed_everything(314)
device = cf.setup_device()
loader = torch.utils.data.DataLoader(cf.get_imagenette(imagenette_labels=True),
    batch_size=20, shuffle=True, generator=torch.Generator().manual_seed(314))
models = {}
for name in cf.DEFAULT_MODELS:
    model = cf.setup_model(device, model_name=name, model_source=cf.BACKBONES[name], imagenette_head=True)
    cf.soften_module_inplace_(model, temperatures=cf.get_default_kwargs()[0], standard_backward=True)
    models[name] = model
batches = list(islice(loader, 5))
gelus = [m for m in models[p.SOURCE].modules() if isinstance(m, SurrogateGELU)]
attns = [m for m in models[p.SOURCE].modules() if isinstance(m, SurrogatePVTAttention)]
assert gelus and attns
assert all(m.temperature == cf.get_default_kwargs()[0][torch.nn.GELU] for m in gelus)
assert all(m.temperature == 1 for m in attns)
print(len(gelus), "GELUs", len(attns), "attention modules")
frames = []
for tau in [1., .1, .25, .5, .75, 1.5, 2., 4.]:
    for module in gelus:
        module.temperature = tau
    for i, (x, y) in enumerate(batches):
        df = p.evaluate(models, x.to(device), y.to(device), ref.iloc[20*i:20*i+20], "PA-All")
        assert all(not m.standard_backward and m.temperature == tau for m in gelus)
        assert all(not m.standard_backward and m.temperature == 1 for m in attns)
        df["tau"] = tau
        frames.append(df)
        cf.save_checkpoint(pd.concat(frames, ignore_index=True), out / "sweep.pkl")
    print("finished", tau, flush=True)

