from pathlib import Path
import sys,json,math
from collections import Counter
import numpy as np,pandas as pd
sys.path.insert(0,str(Path.cwd()))
from src.icsder.exp04_cross_dataset import load_cic_frame,load_icsflow_frame
from src.icsder.data import episode_groups
from src.icsder.recommend import KnowledgeBase,NOT_EFFECTIVE
from src.icsder.exp05b_mapping_sensitivity import ALTERNATIVES,ref_mitigations
from src.icsder.exp05_unknown_attacks import features,RULES
OUT=Path('results/revision');OUT.mkdir(exist_ok=True)
print('Loading fixed evaluation frames',flush=True)
c=load_cic_frame(np.random.default_rng(0));i=load_icsflow_frame();i['episode_group']=episode_groups(i)
c['episode_group']=''
for point,g in c.groupby('scenario'):c.loc[g.index,'episode_group']=episode_groups(g)
frames={'CIC (unknown to model)':c,'ICS-Flow (unknown to model)':i}
a=pd.read_csv('results/tables/exp05c_autoencoder_alerts.csv',keep_default_na=False);a=a[a.role=='held-out'].copy()
kbs={t:KnowledgeBase('cicmodbus2023' if t.startswith('CIC') else 'icsflow') for t in frames}
rows=[];mapping=[];baseinfo=[]
for target,d in frames.items():
 ds='cicmodbus2023' if target.startswith('CIC') else 'icsflow';kb=kbs[target];held=d[(d.split=='test')&((d.scenario=='cic_ied') if 'scenario' in d else True)].copy()
 att=held[held.label!='Normal'];prior=Counter(m for t in kb.attack['techniques'].values() for m in t['mitigations']);idf={m:math.log((len(kb.attack['techniques'])+1)/(prior[m]+1))+1 for m in kb.attack['mitigations']};constant=Counter(t for cls in frames[target][(frames[target].split=='test')&((frames[target].scenario.isin(['cic_external','cic_scada'])) if 'scenario' in d else False)].label if cls!='Normal' for t in kb.mapping[cls]['primary']) if target.startswith('CIC') else Counter(t for t in c[(c.split=='test')&(c.label!='Normal')].label for t in kbs['CIC (unknown to model)'].mapping[t]['primary'])
 most=constant.most_common(1)[0][0];target_most=Counter(t for cls in att.label for t in kb.mapping[cls]['primary']).most_common(1)[0][0];print(target,'held-out attacks',len(att),'most frequent source/development technique',most,flush=True)
 # All primary mappings for the full dataset, not just detected classes.
 for cls,v in kb.mapping.items():
  orig=v['primary'];alt=ALTERNATIVES[ds].get(cls,orig);direction=['T1692.002'] if ds=='cicmodbus2023' and cls in ['payload_injection','frame_stacking'] else orig
  mapping.append({'dataset':ds,'class':cls,'original':'|'.join(orig),'alternative':'|'.join(alt),'lenient':'|'.join(sorted(set(orig)|set(alt))),'direction_aware_ied':'|'.join(direction),'evidence':v['evidence']})
 def recommendation(tids):
  return sorted(ref_mitigations(kb,tids),key=lambda m:(-prior[m],m))[:5]
 # Baselines apply to same AE detected true attacks; do not use held-out labels to choose constant.
 sub=a[a.target==target];ae=sub[sub.method=='AE + error attribution + rules']
 extra=[]
 for row in ae.itertuples():
  for method,tids in [('constant source/development technique',[most]),('oracle technique',kb.mapping[row.true_class]['primary']),('target-majority technique (label-informed)',[target_most])]:
   extra.append({'target':target,'seed':row.seed,'alert_id':row.alert_id,'point':row.point,'true_class':row.true_class,'method':method,'recommended':'|'.join(recommendation(tids)),'pred_techniques':'|'.join(tids)})
 sub=pd.concat([sub,pd.DataFrame(extra)],ignore_index=True)
 for row in sub.itertuples():
  rec=[m for m in row.recommended.split('|') if m];truth=kb.mapping[row.true_class]['primary'];ref=ref_mitigations(kb,truth);hit=[int(m in ref) for m in rec];discount=[1/math.log2(j+2) for j in range(len(rec))];ideal=sum(1/math.log2(j+2) for j in range(min(5,len(ref))));dcg=sum(h*w for h,w in zip(hit,discount));first=next((1/(j+1) for j,h in enumerate(hit) if h),0)
  weighted=sum(idf[m]*h for m,h in zip(rec,hit))/sum(idf[m] for m in rec) if rec else 0
  flow=held.loc[int(row.alert_id)];episode=str(flow.episode_group)
  rows.append({'target':target,'seed':row.seed,'alert_id':row.alert_id,'class':row.true_class,'episode':episode,'flow_start':float(flow.start),'method':row.method,'list_n':len(rec),'technique':int(bool(set(row.pred_techniques.split('|'))&set(truth))),'p_variable':sum(hit)/len(rec) if rec else 0,'p_fixed':sum(hit)/5,'ndcg5':dcg/ideal if ideal else 0,'mrr5':first,'idf_precision':weighted,'relevant':int(any(hit))})
 # Quantify label ambiguity and fixed test episode support.
 baseinfo.append({'target':target,'test_attacks':len(att),'test_normal':int((held.label=='Normal').sum()),'attack_episodes':int(att.episode_group.nunique()),'annotation_episodes':int(att.episode.nunique()) if target.startswith('CIC') else None,'ambiguous_test_attacks':int((att.n_episodes>1).sum()) if 'n_episodes' in att else None,'ambiguous_test_all':int((held.n_episodes>1).sum()) if 'n_episodes' in held else None,'constant_technique':most})
 print('Metrics done',target,flush=True)
r=pd.DataFrame(rows);r.to_csv(OUT/'rank_metrics_alerts.csv',index=False)
cols=['technique','p_variable','p_fixed','ndcg5','mrr5','idf_precision','list_n']
macro=r.groupby(['target','method','seed','class'])[cols].mean().groupby(['target','method','seed']).mean().groupby(['target','method']).agg(['mean','std']);macro.to_csv(OUT/'rank_metrics_macro.csv')
r.groupby(['target','method','list_n']).size().rename('n_alert_evaluations').to_csv(OUT/'list_lengths.csv')
pd.DataFrame(mapping).to_csv(OUT/'all_mappings.csv',index=False);pd.DataFrame(baseinfo).to_csv(OUT/'test_support.csv',index=False)
# Episode-level end-to-end coverage; a flow detected in at least one seed is NOT an independent run.
coverage=[];ci=[];rng=np.random.default_rng(48271)
for target,d in frames.items():
 held=d[(d.split=='test')&((d.scenario=='cic_ied') if 'scenario' in d else True)];att=held[held.label!='Normal'].copy();att['ep']=att.episode_group.astype(str)
 ae=r[(r.target==target)&(r.method=='AE + error attribution + rules')]
 for seed in [0,1,2]:
  pred=ae[ae.seed==seed];det=set(pred.alert_id);relevant=set(pred[pred.relevant==1].alert_id)
  for (cls,ep),group in att.groupby(['label','ep']):
   coverage.append({'target':target,'seed':seed,'class':cls,'episode':ep,'flow_n':len(group),'detected_episode':int(any(j in det for j in group.index)),'relevant_episode':int(any(j in relevant for j in group.index))})
 # Compare methods on matched saved detected alerts. Average seeds for each unique flow before clustering.
 for method in sorted(set(ae.method)|{'generic top-5','hybrid (3 evidence + 2 generic)','constant source/development technique','target-majority technique (label-informed)'}):
  if method=='AE + error attribution + rules':continue
  for metric in ['technique','p_fixed','ndcg5','idf_precision']:
   sub=r[(r.target==target)&r.method.isin(['AE + error attribution + rules',method])]
   wide=sub.pivot(index=['seed','alert_id','class','episode'],columns='method',values=metric).dropna();wide['difference']=wide['AE + error attribution + rules']-wide[method]
   flow=wide['difference'].groupby(['alert_id','class','episode']).mean().reset_index();clusters=[]
   for cls,g in flow.groupby('class'):
    ep=g.groupby('episode').difference.agg(['sum','count']);clusters.append(ep)
   point=float(np.mean([ep['sum'].sum()/ep['count'].sum() for ep in clusters]));bs=np.zeros(5000)
   for ep in clusters:
    ix=rng.integers(0,len(ep),size=(5000,len(ep)));bs+=ep['sum'].to_numpy()[ix].sum(axis=1)/ep['count'].to_numpy()[ix].sum(axis=1)/len(clusters)
   ci.append({'target':target,'comparator':method,'metric':metric,'difference':point,'ci_low':np.quantile(bs,.025),'ci_high':np.quantile(bs,.975),'episode_clusters':flow.episode.nunique(),'detected_classes':len(clusters),'bootstrap_replicates':5000})
pd.DataFrame(coverage).to_csv(OUT/'episode_coverage.csv',index=False);pd.DataFrame(ci).to_csv(OUT/'episode_bootstrap.csv',index=False)
# Ambiguity-exclusion diagnostics on matched saved attack outputs.
ex=[]
for target in frames:
 sub=r[r.target==target]
 if target.startswith('CIC'):
  d=frames[target];sub=sub[sub.alert_id.map(d.n_episodes)<=1]
  z=sub.groupby(['method','seed','class'])[cols].mean().groupby(['method','seed']).mean().groupby('method').mean().reset_index();z['target']=target;ex.append(z)
pd.concat(ex).to_csv(OUT/'ambiguity_exclusion.csv',index=False)
print('Revision analyses saved',flush=True)
print(macro.to_string())
print(pd.DataFrame(baseinfo).to_string(index=False));print(pd.DataFrame(ci).to_string(index=False))
