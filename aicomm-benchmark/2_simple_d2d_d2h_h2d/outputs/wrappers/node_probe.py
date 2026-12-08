"""Diagnostic-only per-node topology probe: GPU UUID/BDF, NUMA, local CPUs, NUMA-closest CPU choice for GPU0."""
import json, os, socket, subprocess, sys
be, out = sys.argv[1], sys.argv[2]
host = socket.gethostname(); allowed = sorted(os.sched_getaffinity(0))
def cpulist(s):
    r=[]
    for part in s.strip().split(','):
        if '-' in part: a,b=part.split('-'); r+=range(int(a),int(b)+1)
        elif part: r.append(int(part))
    return r
gpus=[]
if be=='cuda':
    q=subprocess.run(['nvidia-smi','--query-gpu=index,uuid,pci.bus_id,serial','--format=csv,noheader'],capture_output=True,text=True).stdout
    for l in q.strip().splitlines():
        i,u,b,s=[x.strip() for x in l.split(',')]; d,rest=b.split(':',1); bdf=f"{int(d,16):04x}:{rest}".lower()
        gpus.append(dict(index=int(i),uuid=u,bdf=bdf,serial=s))
else:
    j=json.loads(subprocess.run([os.environ['ZEPROBE'],'0','2'],capture_output=True,text=True).stdout)
    for x in j['devices']: gpus.append(dict(index=x['index'],uuid=x['uuid'],bdf=x['bdf'],tile=x['subdeviceId'],card_uuid_prefix=x['uuid'][:16]))
for g in gpus:
    p=f"/sys/bus/pci/devices/{g['bdf']}"
    try: g['numa_node']=int(open(p+'/numa_node').read()); g['local_cpulist']=open(p+'/local_cpulist').read().strip()
    except Exception as e: g['sysfs_error']=repr(e)
g0=gpus[0]; local=cpulist(g0.get('local_cpulist','')); cand=[c for c in local if c in allowed and c!=0]
choice=cand[0] if cand else None
res=dict(host=host,backend=be,allowed_cpus_count=len(allowed),gpus=gpus,gpu0_numa=g0.get('numa_node'),gpu0_local_cpulist=g0.get('local_cpulist'),
         chosen_cpu=choice,choice_rule='lowest CPU in GPU0 PCI local_cpulist that is in process affinity, excluding CPU0')
os.makedirs(os.path.dirname(out),exist_ok=True); json.dump(res,open(out,'w'),indent=1); print('NODEPROBE',host,'gpu0',g0['uuid'],g0['bdf'],'numa',g0.get('numa_node'),'cpu',choice,flush=True)
