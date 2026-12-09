"""Complete logical directed-pair census; host-staged inter-node GPU transfers."""
import argparse,ctypes,json,os,socket,time
from pathlib import Path
import torch
from mpi4py import MPI
p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--smoke',action='store_true');p.add_argument('--repeat',type=int,default=0);p.add_argument('--suite',choices=['all','isolated','alltoall'],default='all');p.add_argument('--kind',choices=['all','d2d','d2h','h2d','h2h'],default='all');p.add_argument('--total-bytes',type=int,default=48*1073741824);p.add_argument('--isolated-bytes',type=int,default=268435456);a=p.parse_args()
c=MPI.COMM_WORLD;r=c.rank;n=c.size;assert n in (8,16);local=r%4;node=r//4
os.sched_setaffinity(0,{local*72+1});torch.set_num_threads(1);torch.cuda.set_device(local)
names=c.allgather(socket.gethostname());assert len(set(names))==n//4
assert all(len(set(names[k:k+4]))==1 for k in range(0,n,4)), 'MPI ranks must be contiguous four per host'
assert a.total_bytes>0 and a.isolated_bytes>0 and a.isolated_bytes%8==0, 'positive aligned payloads required'
lib=ctypes.CDLL(str(Path(__file__).with_name('gate.so')));ptr=ctypes.POINTER(ctypes.c_uint)
lib.make_gate.argtypes=[ctypes.POINTER(ptr),ctypes.POINTER(ptr)];lib.queue_gate.argtypes=[ptr,ctypes.c_ulonglong];lib.release_gate.argtypes=[ptr];lib.reset_gate.argtypes=[ptr]
h=ptr();d=ptr();assert lib.make_gate(ctypes.byref(h),ctypes.byref(d))==0
out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
def emit(x):
 if r==0:
  with out.open('a') as f:f.write(json.dumps(x)+'\n')
def host(b):return torch.empty(b//8,dtype=torch.int64,pin_memory=True)
def gpu(b,g=local):return torch.empty(b//8,dtype=torch.int64,device=f'cuda:{g}')
def pattern(t,e,epoch):
 # Position-sensitive pattern, no giant temporary expected buffer.
 for off in range(0,t.numel(),1048576):
  length=min(1048576,t.numel()-off);t[off:off+length].copy_(torch.arange(off,off+length,dtype=torch.int64,device=t.device)^((e+1)*1000003+epoch*7919))
def check(t,e,epoch):
 for off in range(0,t.numel(),1048576):
  length=min(1048576,t.numel()-off)
  if not torch.equal(t[off:off+length],torch.arange(off,off+length,dtype=torch.int64,device=t.device)^((e+1)*1000003+epoch*7919)):return False
 return True
for kind in (['d2d','d2h','h2d','h2h'] if a.kind=='all' else [a.kind]):
 pairs=[(i,j) for i in range(n) for j in range(n) if i!=j or kind in ('d2h','h2d')]
 cases=[('isolated',[e],1048576 if a.smoke else a.isolated_bytes) for e in pairs]
 cases.append(('alltoall',pairs,1048576 if a.smoke else ((a.total_bytes//len(pairs))//8)*8))
 for mode,edges,b in cases:
  if a.suite!='all' and mode!=a.suite:continue
  if b<=0 or b%8:raise ValueError("payload must be positive and aligned to 8 bytes")
  buf={};streams={}
  for i,j in edges:
   ident=i*n+j;remote=i//4!=j//4
   if not remote:
    if r!=i:continue
    src=host(b) if kind in ('h2d','h2h') else gpu(b)
    if kind=='d2h':
     old=os.sched_getaffinity(0);os.sched_setaffinity(0,{(j%4)*72+1});dst=host(b);dst.zero_();os.sched_setaffinity(0,old)
    elif kind=='h2h':dst=host(b)
    else:dst=gpu(b,j%4)
    stream=torch.cuda.Stream(device=local if kind!='h2d' else j%4);buf[ident]=(src,dst,None,None);streams[ident]=stream
   else:
    if r==i:
     src=host(b) if kind in ('h2d','h2h') else gpu(b);stage=host(b) if kind in ('d2d','d2h') else src
     buf[ident]=(src,None,stage,None);streams[ident]=torch.cuda.Stream(device=local)
    if r==j:
     dst=gpu(b) if kind in ('d2d','h2d') else host(b);stage=host(b) if kind in ('d2d','h2d') else dst
     buf[ident]=(None,dst,None,stage);streams[ident]=torch.cuda.Stream(device=local)
  epochs=2 if a.smoke else (7 if mode=='isolated' else 25);warm=1 if a.smoke else (2 if mode=='isolated' else 5)
  for epoch in range(epochs):
   for ident,(src,dst,send,recv) in buf.items():
    if src is not None:pattern(src,ident,epoch)
    if dst is not None:dst.fill_(-1)
   for dev in range(4):torch.cuda.synchronize(dev)
   lib.reset_gate(h)
   receives=[];sends=[]
   for i,j in edges:
    ident=i*n+j
    if i//4!=j//4 and r==j:receives.append(c.Irecv([buf[ident][3].numpy(),MPI.BYTE],source=i,tag=ident))
   # Queue local copies and outgoing staging before release. Destination-GPU streams
   # require gate pointers in their contexts; create mapped pointer on current device.
   gateptrs=[]
   for i,j in edges:
    ident=i*n+j
    if r!=i:continue
    src,dst,send,recv=buf[ident];remote=i//4!=j//4
    if kind=='h2h' or (remote and kind=='h2d'):continue
    stream=streams[ident]
    with torch.cuda.device(stream.device):
     mapped=ptr();runtime=ctypes.CDLL('libcudart.so');runtime.cudaHostGetDevicePointer.argtypes=[ctypes.POINTER(ptr),ptr,ctypes.c_uint]
     assert runtime.cudaHostGetDevicePointer(ctypes.byref(mapped),h,0)==0;gateptrs.append(mapped)
     assert lib.queue_gate(mapped,stream.cuda_stream)==0
     with torch.cuda.stream(stream):(send if remote else dst).copy_(src,non_blocking=True)
   c.Barrier();start=time.perf_counter_ns();c.bcast(True,root=0);lib.release_gate(h)
   for i,j in edges:
    ident=i*n+j
    if r!=i:continue
    src,dst,send,recv=buf[ident];remote=i//4!=j//4
    if remote:
     if kind in ('d2d','d2h'):streams[ident].synchronize()
     sends.append(c.Isend([send.numpy(),MPI.BYTE],dest=j,tag=ident))
    elif kind=='h2h':dst.copy_(src)
   MPI.Request.Waitall(receives)
   for i,j in edges:
    ident=i*n+j
    if i//4!=j//4 and r==j and kind in ('d2d','h2d'):
     with torch.cuda.stream(streams[ident]):buf[ident][1].copy_(buf[ident][3],non_blocking=True)
   MPI.Request.Waitall(sends)
   for stream in streams.values():stream.synchronize()
   duration=(time.perf_counter_ns()-start)/1e6;times=c.gather(duration,root=0);end=time.perf_counter_ns()
   ok=all(check(dst,ident,epoch) for ident,(src,dst,send,recv) in buf.items() if dst is not None)
   assert all(c.allgather(ok)),f'payload mismatch {kind} {mode}'
   emit({'kind':kind,'mode':mode,'nodes':n//4,'edges':edges,'bytes_per_edge':b,'repeat':a.repeat,'epoch':epoch,'warmup':epoch<warm,'aggregate_ms':(end-start)/1e6,'rank_ms':times,'correct':True,'route':'host_staged_crossnode_cuda_local','numa':'CPU_binding_only_actual_page_placement_unverified','hostnames':names})
  del buf,streams;torch.cuda.empty_cache()
  if r==0:print('CASE_COMPLETE',kind,mode,edges[0],len(edges),flush=True)
if r==0:print('COMPLETE',flush=True)
