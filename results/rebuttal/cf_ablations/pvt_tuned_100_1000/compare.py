from pathlib import Path
import numpy as np,pandas as pd
o=Path(__file__).resolve().parent
root=o.parents[1]/'split_1000'
t=pd.read_pickle(o/'tuned_1000.pkl')
c=pd.read_pickle(root/'counterfactuals_pvt_ln_attention.pkl')
cols=['sample','eps','target','label','prediction','alpha','steps','source']
metrics=['transfer_mean','all_success','success','transfer_resnet50','transfer_vgg11_bn']
for d in [t,c]:
 assert len(d)==6000 and d['sample'].nunique()==1000 and not d.duplicated(['sample','eps']).any()
 assert (d.l2-d.eps).abs().max()<1e-4
 d['all_success']=d.success*(d.transfer_mean==1)
 assert not d[metrics].isna().any().any()
t,c=[d.set_index(cols).sort_index() for d in [t,c]]
assert t.index.equals(c.index)
out=[]
for n,ids in [(900,range(100,1000)),(1000,range(1000)),(100,range(100))]:
 arr=[]
 for d in [c,t]:
  x=d[metrics].reset_index().pivot(index='sample',columns='eps',values=metrics).loc[ids].to_numpy(dtype=float).reshape(n,len(metrics),6)*100
  arr.append(np.concatenate([x,x.mean(axis=2,keepdims=True)],axis=2))
 a,b=arr
 rng=np.random.default_rng(314)
 diff=(b-a).reshape(n,-1)
 ci=np.percentile(np.concatenate([rng.multinomial(n,np.full(n,1/n),size=500)@diff/n for _ in range(20)]),[2.5,97.5],axis=0).reshape(2,len(metrics),7)
 for j,m in enumerate(metrics):
  for k,e in enumerate([10,20,40,80,120,160,'mean']):
   out.append([n,m,e,a[:,j,k].mean(),b[:,j,k].mean(),(b-a)[:,j,k].mean(),*ci[:,j,k]])
df=pd.DataFrame(out,columns=['n','metric','eps','LN_Att','tuned','diff','lo','hi'])
df.to_csv(o/'paired_vs_ln_attention.csv',index=False)
print(df[(df.eps=='mean') | ((df.n==900)&(df.metric.isin(metrics[:3]))) | ((df.n==1000)&(df.metric=='transfer_mean'))].round(2).to_string(index=False))

