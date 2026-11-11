"""Third-round consistency checks on saved predictions; no model refitting."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

out=Path('results/round3');out.mkdir(parents=True,exist_ok=True)
AE='AE + error attribution + rules';CL='cross-dataset classifier';GEN='generic top-5'
a=pd.read_csv('results/tables/exp05c_autoencoder_alerts.csv',keep_default_na=False)
a=a[a.role=='held-out'];rows=[]
for target,g in a[a.method==CL].groupby('target'):
 generic=a[(a.target==target)&(a.method==GEN)].set_index(['seed','point','alert_id']).recommended
 g=g.copy();g['list_length']=g.recommended.map(lambda s:len(s.split('|')) if s else 0)
 g['generic_equal']=[r.recommended==generic.loc[(r.seed,r.point,r.alert_id)] for r in g.itertuples()]
 for seed,h in [(-1,g)]+list(g.groupby('seed')):
  for (tech,length,equal),z in h.groupby(['pred_techniques','list_length','generic_equal']):
   rows.append(dict(target=target,seed=seed,pred_techniques=tech or '(none)',list_length=length,same_ordered_list_as_generic=equal,count=len(z),total_alert_evaluations=len(h),share=len(z)/len(h)))
pd.DataFrame(rows).to_csv(out/'classifier_output_distribution.csv',index=False)

w=pd.read_csv('results/minor_revision/window_1s_alerts.csv',keep_default_na=False)
old=a[a.target.str.startswith('CIC')];common=set(old[old.method==AE].true_class)
for seed in [0,1,2]:
 common &= set(old[(old.seed==seed)&(old.method==AE)].true_class)
 common &= set(w[(w.seed==seed)&(w.method==AE)].true_class)
assert len(common)==6 and 'baseline_replay' not in common
rows=[]
for window,df in [('0.5 s',old),('1.0 s',w)]:
 df=df.copy();df['p_fixed']=df.precision_at_5*df.recommended.map(lambda s:len(s.split('|')) if s else 0)/5
 for method in [AE,CL,GEN]:
  h=df[(df.method==method)&df.true_class.isin(common)]
  m=h.groupby(['seed','true_class'])[['technique_hit','precision_at_5','p_fixed']].mean().groupby('seed').mean()
  for col in m:
   rows.append(dict(window=window,method=method,metric=col,mean=m[col].mean(),std=m[col].std(),classes=len(common),class_set='|'.join(sorted(common))))
summary=pd.DataFrame(rows);summary.to_csv(out/'window_common_classes.csv',index=False)
assert np.allclose(summary[(summary.method==GEN)&(summary.metric=='precision_at_5')]['mean'],.4)

# Independently reconstruct the disputed conditional point estimate and interval.
r=pd.read_csv('results/revision/rank_metrics_alerts.csv');r=r[r.target.str.startswith('ICS')&r.method.isin([CL,GEN])]
d=r.pivot(index=['seed','alert_id','class','episode'],columns='method',values='p_variable').dropna()
delta=d[CL]-d[GEN]
seed_macro=delta.groupby(['seed','class']).mean().groupby('seed').mean().mean()
flow=delta.groupby(['alert_id','class','episode']).mean().rename('delta').reset_index()
conditional=flow.groupby('class').delta.mean().mean()
ci=pd.read_csv('results/minor_revision/hierarchical_effects.csv')
z=ci[(ci.target.str.startswith('ICS'))&(ci.generator==CL)&(ci.comparator==GEN)&(ci.metric=='p_variable')]
saved=z[z.design=='seed-averaged episode'].iloc[0]
assert np.isclose(saved.difference,conditional,rtol=0,atol=1e-12)
assert np.isclose(z[z.design=='seeds x episodes fixed classes'].iloc[0].difference,seed_macro,rtol=0,atol=1e-12)
assert saved.low < conditional < saved.high and saved.high-saved.low > 0
rng=np.random.default_rng(4011);B=5000;rep=np.zeros(B)
for _,g in flow.groupby('class'):
 ep=g.groupby('episode').delta.agg(['sum','count']);ix=rng.integers(0,len(ep),size=(B,len(ep)))
 rep+=ep['sum'].to_numpy()[ix].sum(1)/ep['count'].to_numpy()[ix].sum(1)/flow['class'].nunique()
independent=np.quantile(rep,[.025,.975])
assert np.allclose(independent,[saved.low,saved.high],atol=5e-5)
report={'seed_macro_difference':float(seed_macro),'seed_averaged_flow_difference':float(conditional),'saved_conditional_interval':[float(saved.low),float(saved.high)],'saved_width':float(saved.high-saved.low),'independent_check':{'seed':4011,'replicates':B,'interval':independent.tolist()},'explanation':'Three-decimal formatting collapses distinct limits; conditional interval targets seed-averaged flows, whereas table delta targets mean seed macros. Alert sets differ between seeds.','status':'PASS'}
(out/'conditional_interval_check.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2));print(summary.to_string(index=False))
