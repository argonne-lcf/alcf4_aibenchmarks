"""Reduce scaling JSONL; reject failed checks and incomplete epochs."""
import argparse,csv,json
from collections import defaultdict
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--expected-timed',type=int,required=True);p.add_argument('--isolated-timed',type=int);a=p.parse_args()
groups=defaultdict(list)
for line in a.input.read_text().splitlines():
 x=json.loads(line)
 if not x.get('correct'):raise ValueError('failed correctness')
 if x['warmup']:continue
 edges=x.get('edges',[f['edge'] for f in x.get('flows',[])])
 groups[(x['kind'],x.get('mode','fanout'),str(edges),x.get('repeat',0))].append((x,edges))
if not groups:raise ValueError('no timed samples')
rows=[]
for (kind,mode,edges,repeat),items in groups.items():
 if len(items)!=(a.isolated_timed if mode=='isolated' and a.isolated_timed is not None else a.expected_timed):raise ValueError('incomplete timed sample count')
 epochs=[x['epoch'] for x,e in items]
 if len(set(epochs))!=len(epochs) or sorted(epochs)!=list(range(min(epochs),max(epochs)+1)):raise ValueError('duplicate/missing epochs')
 rows.append({'kind':kind,'mode':mode,'repeat':repeat,'edges':edges,'samples':len(items),'GBps':sum(x['bytes_per_edge']*len(e) for x,e in items)/sum(x['aggregate_ms'] for x,e in items)/1e6})
with a.output.open('w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
print('Summarized',len(rows),'cases; sample counts must match the requested run configuration')
