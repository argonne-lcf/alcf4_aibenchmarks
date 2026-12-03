import os,json,runpy,socket
import torch
from mpi4py import MPI
rank=MPI.COMM_WORLD.rank
props=[]
for i in range(torch.xpu.device_count()):
 p=torch.xpu.get_device_properties(i)
 props.append({'index':i,'repr':str(p),'attributes':{k:str(getattr(p,k)) for k in dir(p) if not k.startswith('_') and not callable(getattr(p,k))}})
open(f'topology_rank{rank}.json','w').write(json.dumps({'host':socket.gethostname(),'devices':props,'peer':{f'{a}->{b}':torch.xpu.can_device_access_peer(a,b) for a,b in [(0,1),(1,0),(0,6),(6,0)]}},indent=2))
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.XPU]) as prof:
 runpy.run_path(os.environ['PROFILE_SOURCE'],run_name='__main__')
prof.export_chrome_trace(f'trace_rank{rank}.json')
