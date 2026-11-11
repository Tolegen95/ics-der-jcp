from pathlib import Path
import sys,json
from collections import Counter
import numpy as np,pandas as pd
from sklearn.preprocessing import QuantileTransformer
sys.path.insert(0,str(Path.cwd()))
from src.icsder.exp04_cross_dataset import load_cic_frame,load_icsflow_frame
from src.icsder.exp05_unknown_attacks import features,infer_technique,mitigations_for,RULES
from src.icsder.detectors import AE
from src.icsder.recommend import KnowledgeBase,NOT_EFFECTIVE
out=Path('results/revision');out.mkdir(exist_ok=True)
c=load_cic_frame(np.random.default_rng(0));i=load_icsflow_frame();a=pd.read_csv('results/tables/exp05c_autoencoder_alerts.csv',keep_default_na=False);a=a[(a.role=='held-out')&(a.method=='AE + error attribution + rules')]
rules=[];fa=[]
for target,d,mb in [('CIC (unknown to model)',c[c.scenario=='cic_ied'],True),('ICS-Flow (unknown to model)',i,False)]:
 X=features(d,mb);base=d[d.split=='target_normal_train'];test=d[d.split=='test'];cols=list(X.columns);kb=KnowledgeBase('cicmodbus2023' if mb else 'icsflow');prior=Counter(m for t in kb.attack['techniques'].values() for m in t['mitigations']);generic=[m for m,_ in prior.most_common() if m not in NOT_EFFECTIVE][:5]
 sub=a[a.target==target]
 # Retrospective sensitivity of frozen evidence rules, conditional on unchanged saved alerts.
 for k in [4,8]:
  for low in [.025,.05,.10]:
   lo=X.loc[base.index].quantile(low);hi=X.loc[base.index].quantile(1-low)
   for row in sub.itertuples():
    values=json.loads(row.top_feature_values);contrib=json.loads(row.score_contributions);order=sorted(contrib,key=lambda f:-contrib[f])[:k];scores=Counter()
    for name in order:
     direction='high' if values[name]>hi[name] else 'low' if values[name]<lo[name] else None
     if direction:
      for tid,rule in RULES['v1'].items():
       if rule['features'].get(name)==direction:scores[tid]+=contrib[name]
    if scores and any(name in ['mb_writes','mb_readwrites'] and values[name]>hi[name] for name in order):
     boost=max(scores.values())
     for tid in ['T0806','T1692.001']:
      if tid in scores:scores[tid]+=boost
    tid=scores.most_common(1)[0][0] if scores else None;rec=mitigations_for(kb,[tid],prior) if tid else generic;ref=kb.reference_mitigations(row.true_class)
    rules.append({'target':target,'seed':row.seed,'class':row.true_class,'k':k,'lower_quantile':low,'technique':int(tid in kb.mapping[row.true_class]['primary']),'p_variable':len(set(rec)&ref)/len(rec) if rec else 0,'p_fixed':len(set(rec)&ref)/5})
 print('Rule sensitivity complete',target,flush=True)
 lo=X.loc[base.index].quantile(.05).to_numpy();hi=X.loc[base.index].quantile(.95).to_numpy()
 span=(test.end.max()-test.start.min())/3600
 # Three-seed refits solely to evaluate false-alert specificity; validate detection against saved counts.
 old=pd.read_csv('results/tables/exp05c_autoencoder_detection.csv');old=old[(old.target==target)&(old.point==('cic_ied' if mb else 'icsflow'))]
 for seed in [0,1,2]:
  qt=QuantileTransformer(n_quantiles=200,output_distribution='uniform',random_state=seed).fit(X.loc[base.index]);xb=qt.transform(X.loc[base.index]);xt=qt.transform(X.loc[test.index]);m=AE(seed).fit(xb);thr=np.quantile(m.score(xb),.95);err=m.errors(xt);hit=err.mean(axis=1)>thr;normal=(test.label=='Normal').to_numpy();nf=int((hit&normal).sum());nt=int((hit&~normal).sum());expected=old[old.seed==seed].iloc[0];assert nf==expected.false_alerts and nt==expected.attack_alerts,(target,seed,nf,nt,expected.to_dict())
  specific=0
  for pos in np.where(hit&normal)[0]:
   tid,_=infer_technique(err[pos],X.loc[test.index[pos]].to_numpy(),lo,hi,cols,'v1');specific+=int(tid is not None)
  alerted=test.loc[test.index[hit&normal]];bins=np.floor((alerted.start-test.start.min())/3600).astype(int);hour_n=int(np.ceil(span));hour_counts=bins.value_counts().reindex(range(hour_n),fill_value=0)
  fa.append({'target':target,'seed':seed,'normal_flows':int(normal.sum()),'false_alerts':nf,'specific_false_alerts':specific,'specific_fraction':specific/max(nf,1),'recorded_test_span_hours':span,'false_alerts_per_span_hour':nf/span,'max_false_alerts_in_hour_bin':int(hour_counts.max()),'note':'CIC normal flows sampled; span includes recording gaps; not monitoring uptime or deduplicated incident alerts'})
  print('False-alert diagnostics',target,seed,nf,specific,flush=True)
pd.DataFrame(fa).to_csv(out/'false_alert_diagnostics.csv',index=False)
r=pd.DataFrame(rules);z=r.groupby(['target','k','lower_quantile','seed','class'])[['technique','p_variable','p_fixed']].mean().groupby(['target','k','lower_quantile','seed']).mean().groupby(['target','k','lower_quantile']).agg(['mean','std']);z.to_csv(out/'rule_sensitivity.csv')
# Quantify ambiguity in all labelled CIC flows, before sampling.
amb=[]
for point in ['cic_external','cic_scada','cic_ied']:
 d=pd.read_parquet('data/processed/'+point+'_labelled.parquet');amb.append({'point':point,'all_flows':len(d),'ambiguous_flows':int((d.n_episodes>1).sum()),'attack_flows':int((d.label!='Normal').sum()),'ambiguous_attacks':int(((d.n_episodes>1)&(d.label!='Normal')).sum())})
pd.DataFrame(amb).to_csv(out/'label_ambiguity.csv',index=False)
print(pd.DataFrame(fa).to_string(index=False));print(z.to_string());print(pd.DataFrame(amb).to_string(index=False))
