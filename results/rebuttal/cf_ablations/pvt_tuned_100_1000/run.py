from pathlib import Path
import pandas as pd, numpy as np, torch
from torch import nn
from itertools import islice
import evaluate_counterfactual_ablations as a
from lib.surrogates import PVTAttention
cf=a.cf
out=Path(__file__).resolve().parent
old=pd.read_pickle(out.parent/"samples_0_100"/"all"/"scores.pkl")
_,ref=a.load_reference(a.REFERENCE)
defaults=cf.get_default_kwargs()[0]
assert [defaults[k] for k in (nn.ReLU,nn.MaxPool2d,nn.GELU,PVTAttention)]==[.6,.3,.5,1.]
jobs={"pvt_v2_b1":{"tau_attention=5":{PVTAttention:5.}}}
for s, configs in jobs.items():
    orig=old[old.source==s]
    assert set(configs)<=set(orig.method.unique())
    for col in ["label","target","prediction"]:
        assert orig[col].eq(orig["sample"].map(ref[s if col=="prediction" else col])).all()
cf.seed_everything(314)
device=cf.setup_device()
loader=torch.utils.data.DataLoader(cf.get_imagenette(imagenette_labels=True),batch_size=20,shuffle=True,generator=torch.Generator().manual_seed(314))
models={}
for s in cf.DEFAULT_MODELS:
    m=cf.setup_model(device, model_name=s, model_source=cf.BACKBONES[s],imagenette_head=True)
    cf.soften_module_inplace_(m,temperatures=defaults,standard_backward=True)
    models[s]=m
print("Reference verified",device,flush=True)
files=[]
for i,(x,y) in enumerate(islice(loader,5,50),start=5):
    r=ref.iloc[i*20:(i+1)*20]
    x,y=x.to(device),y.to(device)
    clean=a.clean_logits(models,x,y,r)
    for s, configs in jobs.items():
        dest=out/f"{s}_{i}.pkl"
        files.append(dest)
        if dest.exists():continue
        frames=[]
        for name, changes in configs.items():
            f=a.evaluate(models,s,x,r,clean,name,defaults|changes,10,20,{})
            for k,v in changes.items():
                layers=[m for m in models[s].modules() if isinstance(m,k)]
                assert layers and all(m.temperature==v for m in layers)
            frames.append(f)
        cf.save_checkpoint(pd.concat(frames,ignore_index=True),dest)
        print("Saved",dest.name,flush=True)
new=pd.concat([pd.read_pickle(p) for p in files],ignore_index=True)
assert len(new)==5400 and not new.duplicated(["source","method","sample","eps"]).any()
assert (new.l2-new.eps).abs().max()<1e-4
cf.save_checkpoint(new,out/"scores.pkl")
pilot=old.query("source=='pvt_v2_b1' and method=='tau_attention=5'")
merged=pd.concat([pilot,new],ignore_index=True)
assert len(merged)==6000 and not merged.duplicated(["sample","eps"]).any()
cf.save_checkpoint(merged,out/"tuned_1000.pkl")
print("DONE",len(new),len(merged))
