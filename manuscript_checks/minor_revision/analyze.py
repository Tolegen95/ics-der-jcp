from pathlib import Path
import sys,json,math
from collections import Counter
import numpy as np,pandas as pd
sys.path.insert(0,str(Path.cwd()))
from src.icsder.recommend import KnowledgeBase
from src.icsder.exp05b_mapping_sensitivity import ALTERNATIVES,ref_mitigations
out=Path('results/minor_revision');out.mkdir(exist_ok=True);rng=np.random.default_rng(10102026);B=5000
r=pd.read_csv('results/revision/rank_metrics_alerts.csv');a=pd.read_csv('results/tables/exp05c_autoencoder_alerts.csv',keep_default_na=False);a=a[a.role=='held-out'];AE='AE + error attribution + rules';CL='cross-dataset classifier';GEN='generic top-5';HYB='hybrid (3 evidence + 2 generic)';methods=[AE,CL,GEN,HYB];rows=[]
for target,g in a[a.method.isin(methods)].groupby('target'):
 ds='cicmodbus2023' if target.startswith('CIC') else 'icsflow';kb=KnowledgeBase(ds);prior=Counter(m for t in kb.attack['techniques'].values() for m in t['mitigations']);idf={m:1+math.log(98/(prior[m]+1)) for m in kb.attack['mitigations']}
 for z in g.itertuples():
  orig=kb.mapping[z.true_class]['primary'];alt=ALTERNATIVES[ds].get(z.true_class,orig);direction=['T1692.002'] if z.point=='cic_ied' and z.true_class in ['payload_injection','frame_stacking'] else orig;rec=z.recommended.split('|') if z.recommended else [];pred=set(z.pred_techniques.split('|'))-{''}
  def score(ts):
   ref=ref_mitigations(kb,ts);hits=[int(m in ref) for m in rec];ideal=sum(1/math.log2(j+2) for j in range(min(5,len(ref))));return dict(p_variable=sum(hits)/len(rec) if rec else 0,p_fixed=sum(hits)/5,ndcg5=sum(h/math.log2(j+2) for j,h in enumerate(hits))/ideal if ideal else 0,mrr5=next((1/(j+1) for j,h in enumerate(hits) if h),0),idf_precision=sum(idf[m]*h for m,h in zip(rec,hits))/sum(idf[m] for m in rec) if rec else 0)
  for variant,ts in [('original',orig),('alternative',alt),('lenient',sorted(set(orig)|set(alt))),('direction_aware',direction)]:
   vals=score(ts)
   if variant=='lenient':v0=score(orig);v1=score(alt);vals={k:max(v0[k],v1[k]) for k in vals}
   rows.append(dict(target=target,seed=z.seed,alert_id=z.alert_id,**{'class':z.true_class},method=z.method,mapping=variant,technique=int(bool(pred&set(ts))),**vals))
v=pd.DataFrame(rows);v.to_csv(out/'generator_reference_alerts.csv',index=False);cols=['technique','p_variable','p_fixed','ndcg5','mrr5','idf_precision'];macro=v.groupby(['target','method','mapping','seed','class'])[cols].mean().groupby(['target','method','mapping','seed']).mean().groupby(['target','method','mapping']).agg(['mean','std']);macro.to_csv(out/'generator_reference_macro.csv')
# LOCO under original and direction-aware references; no retraining or selection.
loco=[]
for (target,method,mapping),g in v.groupby(['target','method','mapping']):
 if method!=AE or mapping not in ['original','direction_aware']:continue
 for dropped in list(g['class'].unique())+['frame_stacking+payload_injection']:
  removed=dropped.split('+');sub=g[~g['class'].isin(removed)];z=sub.groupby(['seed','class'])[cols].mean().groupby('seed').mean();m=z.agg(['mean','std'])
  loco.append(dict(target=target,method=method,mapping=mapping,excluded=dropped,remaining_classes=sub['class'].nunique(),**{col+'_mean':m.loc['mean',col] for col in cols},**{col+'_std':m.loc['std',col] for col in cols}))
pd.DataFrame(loco).to_csv(out/'leave_class_out.csv',index=False)
# Paired bootstrap contrasts. Conditional intervals keep seed-averaged flows, hierarchical resampling includes run variation.
ci=[]
for target,g in r.groupby('target'):
 for generator in [AE,CL]:
  for comparator in [GEN,HYB]:
   for metric in ['p_variable','p_fixed','ndcg5','technique']:
    sub=g[g.method.isin([generator,comparator])];w=sub.pivot(index=['seed','alert_id','class','episode'],columns='method',values=metric).dropna();w['delta']=w[generator]-w[comparator];classes=sorted(w.reset_index()['class'].unique());seeds=sorted(w.reset_index().seed.unique());conditional=[];by_sc={};seed_points=[]
    for cls in classes:
     f=w.delta.groupby(['alert_id','class','episode']).mean().reset_index();c=f[f['class']==cls].groupby('episode').delta.agg(['sum','count']);conditional.append(c)
     for seed in seeds:by_sc[seed,cls]=w.xs(seed,level='seed').reset_index().query('`class` == @cls').groupby('episode').delta.agg(['sum','count'])
    point=np.mean([c['sum'].sum()/c['count'].sum() for c in conditional]);bs=np.zeros(B)
    for c in conditional:
     ix=rng.integers(0,len(c),size=(B,len(c)));bs+=c['sum'].to_numpy()[ix].sum(1)/c['count'].to_numpy()[ix].sum(1)/len(classes)
    ci.append(dict(target=target,generator=generator,comparator=comparator,metric=metric,design='seed-averaged episode',difference=point,low=np.quantile(bs,.025),high=np.quantile(bs,.975),runs=len(seeds),classes=len(classes)))
    # Seed-class cells: preserve paired predictions, resample episode groups within each selected seed/class.
    arr=np.empty((B,len(seeds),len(seeds),len(classes)))
    for slot in range(len(seeds)):
     for si,seed in enumerate(seeds):
      for cj,cls in enumerate(classes):
       c=by_sc[seed,cls];ix=rng.integers(0,len(c),size=(B,len(c)));arr[:,slot,si,cj]=c['sum'].to_numpy()[ix].sum(1)/c['count'].to_numpy()[ix].sum(1)
    seed_draw=rng.integers(0,len(seeds),size=(B,len(seeds)));chosen=arr[np.arange(B)[:,None],np.arange(len(seeds))[None,:],seed_draw,:];hier=chosen.mean((1,2))
    actual=np.mean([w.xs(seed,level='seed').delta.groupby('class').mean().mean() for seed in seeds])
    ci.append(dict(target=target,generator=generator,comparator=comparator,metric=metric,design='seeds x episodes fixed classes',difference=actual,low=np.quantile(hier,.025),high=np.quantile(hier,.975),runs=len(seeds),classes=len(classes)))
    class_draw=rng.integers(0,len(classes),size=(B,len(classes)));sampled=chosen[np.arange(B)[:,None,None],np.arange(len(seeds))[None,:,None],class_draw[:,None,:]].mean((1,2))
    ci.append(dict(target=target,generator=generator,comparator=comparator,metric=metric,design='seeds x classes x episodes',difference=actual,low=np.quantile(sampled,.025),high=np.quantile(sampled,.975),runs=len(seeds),classes=len(classes)))
pd.DataFrame(ci).to_csv(out/'hierarchical_effects.csv',index=False)
# Exact reconciliation with prior mapping sensitivity and original rank calculations.
prior=pd.read_csv('results/tables/exp05b_mapping_sensitivity.csv');checks=[]
for row in prior[(prior.detector=='AE')&(prior.role=='held-out')&prior.method.isin(methods)].itertuples():
 z=macro.loc[(row.target,row.method,row.mapping)];assert np.isclose(z['technique','mean'],row.technique_hit_mean);assert np.isclose(z['p_variable','mean'],row.precision_at_5_mean)
checks.append('all saved four-reference technique/P<=5 means reproduced')
raw=pd.DataFrame(json.load(open('data/raw/kb_sources/ics-attack.json'))['objects']);ids=[]
for z in raw.to_dict('records'):
 if z.get('type')=='attack-pattern':
  for ext in z.get('external_references',[]) or []:
   if ext.get('external_id') in ['T1692.001','T1692.002']:ids.append(dict(technique=ext['external_id'],name=z['name'],stix_id=z['id'],url=ext.get('url'),modified=z.get('modified'),version=z.get('x_mitre_version'),revoked=z.get('revoked',False)))
assert {z['technique'] for z in ids}=={'T1692.001','T1692.002'};pd.DataFrame(ids).to_csv(out/'frozen_subtechnique_verification.csv',index=False);checks.append('both T1692 subtechniques present in the frozen STIX')
(out/'verification.json').write_text(json.dumps(checks,indent=2))
print(macro.to_string());print(pd.DataFrame(ci).query("target.str.startswith('ICS') and metric=='p_fixed'",engine='python').to_string(index=False));print(pd.DataFrame(loco).query("target.str.startswith('CIC')",engine='python').to_string(index=False));print(ids)
