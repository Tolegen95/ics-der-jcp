import pandas as pd,numpy as np
from pathlib import Path
out=Path('results/revision');r=pd.read_csv(out/'rank_metrics_alerts.csv');rows=[];rng=np.random.default_rng(72026)
for target,z in r.groupby('target'):
 for comp in ['generic top-5','hybrid (3 evidence + 2 generic)']:
  for metric in ['p_fixed','ndcg5']:
   s=z[z.method.isin(['AE + error attribution + rules',comp])];w=s.pivot(index=['seed','alert_id','class','flow_start'],columns='method',values=metric).dropna();w['delta']=w['AE + error attribution + rules']-w[comp];f=w.delta.groupby(['alert_id','class','flow_start']).mean().reset_index();f['block']=np.floor((f.flow_start-f.flow_start.min())/600).astype(int);bs=np.zeros(5000);point=0;n=0
   for cls,g in f.groupby('class'):
    b=g.groupby('block').delta.agg(['sum','count']);ix=rng.integers(0,len(b),size=(5000,len(b)));bs+=b['sum'].to_numpy()[ix].sum(1)/b['count'].to_numpy()[ix].sum(1)/f['class'].nunique();point+=b['sum'].sum()/b['count'].sum()/f['class'].nunique();n+=len(b)
   rows.append(dict(target=target,comparator=comp,metric=metric,difference=point,ci_low=np.quantile(bs,.025),ci_high=np.quantile(bs,.975),class_block_clusters=n))
pd.DataFrame(rows).to_csv(out/'block_bootstrap_sensitivity.csv',index=False);print(pd.DataFrame(rows).to_string(index=False))
