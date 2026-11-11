"""Reconcile an isolated exp05c rerun with archived original tables."""
import argparse, json
from pathlib import Path
import pandas as pd

p=argparse.ArgumentParser()
p.add_argument('--original', type=Path, required=True, help='Original results/tables directory')
p.add_argument('--rerun', type=Path, required=True, help='Rerun results/tables directory')
args=p.parse_args()
checks=[]
for name in ['exp05c_autoencoder_alerts.csv','exp05c_autoencoder_detection.csv','exp05c_autoencoder_summary_macro.csv']:
 a=pd.read_csv(args.original/name,keep_default_na=False)
 b=pd.read_csv(args.rerun/name,keep_default_na=False)
 cols=[c for c in a if c!='explain_recommend_ms_per_alert']
 pd.testing.assert_frame_equal(a[cols],b[cols],check_exact=False,rtol=1e-10,atol=1e-12)
 checks.append({'file':name,'rows':len(a),'status':'PASS'})
print(json.dumps(checks,indent=2))
