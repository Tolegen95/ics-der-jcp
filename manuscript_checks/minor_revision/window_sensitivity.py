from pathlib import Path
import sys,json
import pandas as pd,numpy as np
sys.path.insert(0,str(Path.cwd()))
from src.icsder.convert_cic import SCENARIOS,_first_ts,_part
from src.icsder.flowgen import convert_to_parquet
from src.icsder import label_cic
from src.icsder import exp04_cross_dataset as cross
from src.icsder.exp05c_autoencoder_explain import run_target
from src.icsder.recommend import KnowledgeBase
base=Path('paper/qa/minor_revision/window_1s');proc=base/'data/processed';proc.mkdir(parents=True,exist_ok=True);out=Path('results/minor_revision');folder=SCENARIOS['cic_ied'][0];files=sorted(folder.glob('*.pcap*'),key=lambda f:(_first_ts(f),_part(f)))
print('IED complete captures',len(files),'bytes',sum(f.stat().st_size for f in files),flush=True)
p=proc/'cic_ied.parquet'
if not p.exists():convert_to_parquet([str(f) for f in files],p,1.0,extra={'scenario':'cic_ied'})
flows=pd.read_parquet(p);eps=label_cic.episodes(label_cic.read_logs('cic_ied'));d=label_cic.label(flows,eps,'185.175.0.5');d.to_parquet(proc/'cic_ied_labelled.parquet',index=False);eps.to_csv(proc/'cic_ied_episodes.csv',index=False)
for scen in ['cic_external','cic_scada']:
 for suffix in ['_labelled.parquet','_episodes.csv']:
  dst=proc/(scen+suffix)
  if not dst.exists():dst.symlink_to((Path.cwd()/'data/processed'/(scen+suffix)).resolve())
# Only IED window changes; other points retain their original frames for the same global sampling policy.
cross.PROC=proc;c=cross.load_cic_frame(np.random.default_rng(0));i=cross.load_icsflow_frame();held=c[c.scenario=='cic_ied'];kc,ki=KnowledgeBase('cicmodbus2023'),KnowledgeBase('icsflow');rows=[];det=[]
for seed in [0,1,2]:
 r,z=run_target('CIC (unknown to model)',held,i,kc,ki,True,seed);rows+=r;det+=z;print('one-second window run',seed,z,flush=True)
a=pd.DataFrame(rows);a.to_csv(out/'window_1s_alerts.csv',index=False);pd.DataFrame(det).to_csv(out/'window_1s_detection.csv',index=False);a['p_fixed']=a.precision_at_5*a.recommended.str.split('|').map(len)/5;a.groupby(['method','seed','true_class'])[['technique_hit','precision_at_5','p_fixed']].mean().groupby(['method','seed']).mean().groupby('method').agg(['mean','std']).to_csv(out/'window_1s_macro.csv')
held.groupby(['split','label']).size().rename('flows').to_csv(out/'window_1s_support.csv');print('one-second sensitivity complete',flush=True)
