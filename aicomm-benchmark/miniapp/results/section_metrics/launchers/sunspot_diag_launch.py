import os, sys, time, socket
t0=time.time()
def p(*a): print(f"[diag {socket.gethostname()} t={time.time()-t0:.1f}s]", *a, flush=True)
p("python", sys.executable, sys.version.split()[0])
from mpi4py import MPI
r, n = MPI.COMM_WORLD.Get_rank(), MPI.COMM_WORLD.Get_size()
p("mpi rank", r, "of", n, "lib", MPI.Get_library_version().splitlines()[0])
import torch, torch.distributed as d
dev = sys.argv[1]
api = getattr(torch, dev)
p("torch", torch.__version__, "cuda_build", torch.version.cuda, "avail", api.is_available(), "count", api.device_count())
if dev == "cuda": p("nccl", torch.cuda.nccl.version(), "devname", torch.cuda.get_device_name(0))
assert api.is_available() and api.device_count() >= 1, "no device"
hosts = MPI.COMM_WORLD.allgather(socket.gethostname()); p("hosts", hosts)
assert len(set(hosts)) == n, "not one rank per distinct host"
if len(sys.argv) > 2 and sys.argv[2] == "init":
    backend = "xccl" if dev == "xpu" else "nccl"
    api.set_device(0)
    if r == 0:
        s = socket.socket(); s.bind(("", 0)); port = s.getsockname()[1]; s.close()
    else: port = None
    port = MPI.COMM_WORLD.bcast(port, 0)
    os.environ.update(MASTER_ADDR=hosts[0], MASTER_PORT=str(port))
    p("init_process_group start", backend, hosts[0], port)
    d.init_process_group(backend=backend, init_method="env://", world_size=n, rank=r)
    p("init_process_group done")
    x = torch.full((1024,), float(r + 1), device=f"{dev}:0")
    d.all_reduce(x); getattr(torch, dev).synchronize()
    exp = n * (n + 1) / 2
    p("allreduce_check", "PASS" if bool((x == exp).all()) else f"FAIL {x[0].item()} != {exp}")
    d.destroy_process_group()
MPI.COMM_WORLD.Barrier(); p("DIAG_OK")
