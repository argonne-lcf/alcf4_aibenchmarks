#include <cuda_runtime.h>
#include <numa.h>
#include <sched.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>
#include <string>
#include <stdexcept>
#include <cstring>
#define CK(x) do {cudaError_t status_=(x);if(status_!=cudaSuccess){fprintf(stderr,"%s: %s\n",#x,cudaGetErrorString(status_));exit(2);}}while(0)
__global__ void gate(volatile unsigned *flag){while(*flag==0){} __threadfence_system();}
__global__ void fill(unsigned long long *p,size_t n,unsigned long long seed){for(size_t i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x)p[i]=i^seed;}
__global__ void verify(const unsigned long long *p,size_t n,unsigned long long seed,unsigned *bad){for(size_t i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x)if(p[i]!=(i^seed))atomicExch(bad,1);}
using Clock=std::chrono::steady_clock;
struct Edge{int i,j,dev;void *src,*dst;cudaStream_t stream;cudaEvent_t begin,end;};
void *host(size_t bytes,int node){void *p=numa_alloc_onnode(bytes,node);if(!p)throw std::runtime_error("NUMA allocation failed");numa_run_on_node(node);auto q=(unsigned long long*)p;for(size_t k=0;k<bytes/8;k++)q[k]=0;CK(cudaHostRegister(p,bytes,cudaHostRegisterPortable));return p;}
int main(int argc,char **argv){if(argc!=5){fprintf(stderr,"kind bytes output iterations\n");return 1;}std::string kind=argv[1];size_t bytes=strtoull(argv[2],0,10);std::ofstream out(argv[3]);int timed=atoi(argv[4]);if(kind!="d2d"&&kind!="d2h"&&kind!="h2d")return 1;
 int count;CK(cudaGetDeviceCount(&count));if(count!=4)return 3;
 unsigned *flag;CK(cudaHostAlloc(&flag,4096,cudaHostAllocMapped|cudaHostAllocPortable));
 std::vector<Edge> edges;
 for(int i=0;i<(kind=="d2d"?1:4);i++)for(int j=(kind=="d2d"?1:0);j<4;j++){
  Edge e;e.i=i;e.j=j;e.dev=kind=="h2d"?j:i;CK(cudaSetDevice(e.dev));
  if(kind=="h2d")e.src=host(bytes,i);else CK(cudaMalloc(&e.src,bytes));
  if(kind=="d2d"){CK(cudaSetDevice(j));CK(cudaMalloc(&e.dst,bytes));CK(cudaSetDevice(i));int yes;CK(cudaDeviceCanAccessPeer(&yes,i,j));if(!yes)return 4;auto rc=cudaDeviceEnablePeerAccess(j,0);if(rc!=cudaSuccess&&rc!=cudaErrorPeerAccessAlreadyEnabled)CK(rc);}
  else if(kind=="d2h")e.dst=host(bytes,j);else CK(cudaMalloc(&e.dst,bytes));
  CK(cudaStreamCreateWithFlags(&e.stream,cudaStreamNonBlocking));CK(cudaEventCreate(&e.begin));CK(cudaEventCreate(&e.end));edges.push_back(e);
 }
 for(int epoch=0;epoch<timed+5;epoch++){
  for(size_t k=0;k<edges.size();k++){auto &e=edges[k];auto seed=0x1234567812340000ULL+(epoch*256+k);CK(cudaSetDevice(e.dev));if(kind=="h2d"){auto p=(unsigned long long*)e.src;for(size_t n=0;n<bytes/8;n++)p[n]=n^seed;}else{fill<<<512,256>>>((unsigned long long*)e.src,bytes/8,seed);CK(cudaGetLastError());}if(kind=="d2h")memset(e.dst,255,bytes);else{CK(cudaSetDevice(kind=="d2d"?e.j:e.dev));CK(cudaMemset(e.dst,255,bytes));}}
  for(int d=0;d<4;d++){CK(cudaSetDevice(d));CK(cudaDeviceSynchronize());}
  *flag=0;
  for(auto &e:edges){CK(cudaSetDevice(e.dev));unsigned *dp;CK(cudaHostGetDevicePointer(&dp,flag,0));gate<<<1,1,0,e.stream>>>(dp);CK(cudaGetLastError());CK(cudaEventRecord(e.begin,e.stream));if(kind=="d2d")CK(cudaMemcpyPeerAsync(e.dst,e.j,e.src,e.i,bytes,e.stream));else CK(cudaMemcpyAsync(e.dst,e.src,bytes,kind=="d2h"?cudaMemcpyDeviceToHost:cudaMemcpyHostToDevice,e.stream));CK(cudaEventRecord(e.end,e.stream));}
  auto start=Clock::now();__atomic_store_n(flag,1,__ATOMIC_SEQ_CST);
  for(auto &e:edges){CK(cudaSetDevice(e.dev));CK(cudaEventSynchronize(e.end));}
  double ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();std::vector<float> times;
  for(size_t k=0;k<edges.size();k++){auto &e=edges[k];float t;CK(cudaSetDevice(e.dev));CK(cudaEventElapsedTime(&t,e.begin,e.end));times.push_back(t);auto seed=0x1234567812340000ULL+(epoch*256+k);if(kind=="d2h"){auto p=(unsigned long long*)e.dst;for(size_t n=0;n<bytes/8;n++)if(p[n]!=(n^seed)){fprintf(stderr,"BAD host edge%zu offset%zu\n",k,n);return 5;}}else{CK(cudaSetDevice(kind=="d2d"?e.j:e.dev));unsigned *bad;CK(cudaMalloc(&bad,4));CK(cudaMemset(bad,0,4));verify<<<512,256>>>((unsigned long long*)e.dst,bytes/8,seed,bad);CK(cudaGetLastError());unsigned h;CK(cudaMemcpy(&h,bad,4,cudaMemcpyDeviceToHost));CK(cudaFree(bad));if(h)return 6;}}
  out<<"{\"kind\":\""<<kind<<"\",\"epoch\":"<<epoch<<",\"warmup\":"<<(epoch<5?"true":"false")<<",\"bytes_per_edge\":"<<bytes<<",\"aggregate_ms\":"<<ms<<",\"correct\":true,\"gate\":\"mapped_host_flag_kernel\",\"flows\":[";
  for(size_t k=0;k<edges.size();k++){if(k)out<<",";out<<"{\"edge\":["<<edges[k].i<<","<<edges[k].j<<"],\"event_ms\":"<<times[k]<<"}";}out<<"]}\n";out.flush();printf("ITER %s %d %.4f ms\n",kind.c_str(),epoch,ms);fflush(stdout);
 }
 printf("COMPLETE %s\n",kind.c_str());return 0;
}
