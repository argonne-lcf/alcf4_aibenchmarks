#include <cuda_runtime.h>
extern "C" {
__global__ void hold(volatile unsigned *p){while(!*p){} __threadfence_system();}
int make_gate(unsigned **host,unsigned **dev){auto e=cudaHostAlloc(host,4096,cudaHostAllocMapped|cudaHostAllocPortable);if(e)return e;**host=0;return cudaHostGetDevicePointer(dev,*host,0);}
int queue_gate(unsigned *dev,unsigned long long stream){hold<<<1,1,0,(cudaStream_t)stream>>>(dev);return cudaGetLastError();}
void release_gate(unsigned *host){__atomic_store_n(host,1,__ATOMIC_SEQ_CST);}
void reset_gate(unsigned *host){__atomic_store_n(host,0,__ATOMIC_SEQ_CST);}
}
