"""Diagnostic-only: bind torch device indices to UUID/PCI as seen by torch."""
import json, sys, torch
be=sys.argv[1]; api=getattr(torch,be); out={"backend":be,"torch":torch.__version__,"count":api.device_count(),"devices":[]}
for i in range(api.device_count()):
    p=api.get_device_properties(i); d={"index":i,"str":str(p)}
    for k in ("name","uuid","pci_bus_id","pci_device_id","pci_domain_id","total_memory"):
        if hasattr(p,k): d[k]=str(getattr(p,k))
    out["devices"].append(d)
print(json.dumps(out,indent=1))
