// Process-local VMM registry. A caller may share only memory allocated
// here through an explicit POSIX file descriptor. Local non-peer selftests
// use the very same physical allocation and import paths.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <unistd.h>
#include <array>
#include <memory>
#include <limits>
namespace vm22 {
struct Segment {
 CUdeviceptr ptr=0;
 CUmemGenericAllocationHandle handle{};
 bool allocated=false,mapped=false,reserved=false;
 size_t n=0;
 int owner=-1;
 int cleanup(){
   int status=0;
   if(mapped){auto x=cuMemUnmap(ptr,n);if(x)status=x;else mapped=false;}
   if(allocated){auto x=cuMemRelease(handle);if(x)status=x;else allocated=false;}
   if(reserved&&!mapped){auto x=cuMemAddressFree(ptr,n);if(x)status=x;else reserved=false;}
   return status;
 }
 ~Segment(){cleanup();}
};
struct Mapping{
 int local=-1,world=0;CUcontext context=nullptr;
 size_t bytes=0;
 Segment sub[8];
};
#define CU22(op) do{auto x=(op);if(x!=CUDA_SUCCESS){std::fprintf(stderr,"mapping step %d status %d\n",__LINE__,int(x));return int(x);}}while(0)
int verify(Mapping*p,int src){
 if(!p||src<0||src>=p->world||src>=8||p->local<0)return -21;
 CUcontext current=nullptr;CU22(cuCtxGetCurrent(&current));
 if(!current||current!=p->context)return -22;
 CUdevice dev;CU22(cuCtxGetDevice(&dev));
 if(int(dev)!=p->local)return -23;
 return 0;
}
int access(Mapping*p,int owner) {
 auto&m=p->sub[owner];
 if(!m.allocated||m.reserved)return -24;
 m.n=p->bytes;m.owner=owner;
 CUmemAllocationProp prop{};
 CU22(cuMemGetAllocationPropertiesFromHandle(&prop,m.handle));
 if(prop.type!=CU_MEM_ALLOCATION_TYPE_PINNED||prop.location.type!=CU_MEM_LOCATION_TYPE_DEVICE||prop.location.id!=owner)return -25;
 CU22(cuMemAddressReserve(&m.ptr,m.n,0,0,0));m.reserved=true;
 CU22(cuMemMap(m.ptr,m.n,0,m.handle,0));m.mapped=true;
 CUmemAccessDesc desc{};
 desc.location.type=CU_MEM_LOCATION_TYPE_DEVICE;desc.location.id=p->local;
 desc.flags=CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
 CU22(cuMemSetAccess(m.ptr,m.n,&desc,1));
 unsigned long long flags=0;
 CU22(cuMemGetAccess(&flags,&desc.location,m.ptr));
 if(flags!=CU_MEM_ACCESS_FLAGS_PROT_READWRITE)return -26;
 return 0;
}
}
extern "C" int new22(int local,int world,size_t bytes,void**store,int*fd,uint64_t*addr){
 using namespace vm22;
 if(!store||!fd||!addr||local<0||world<1||world>8||local>=world||bytes>(12u<<20)||bytes<(2u<<20))return -31;
 CU22(cuInit(0));int count;
 CU22(cuDeviceGetCount(&count));
 if(count<world)return -32;
 auto obj=std::make_unique<Mapping>();obj->local=local;obj->world=world;obj->bytes=bytes;
 CU22(cuCtxGetCurrent(&obj->context));
 int rc=verify(obj.get(),local);if(rc)return rc;
 CUmemAllocationProp prop{};
 prop.type=CU_MEM_ALLOCATION_TYPE_PINNED;prop.location.type=CU_MEM_LOCATION_TYPE_DEVICE;
 prop.location.id=local;prop.requestedHandleTypes=CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
 size_t gran=0;CU22(cuMemGetAllocationGranularity(&gran,&prop,CU_MEM_ALLOC_GRANULARITY_MINIMUM));
 if(gran==0||bytes%gran)return -33;
 auto&r=obj->sub[local];r.n=bytes;
 CU22(cuMemCreate(&r.handle,bytes,&prop,0));r.allocated=true;
 rc=access(obj.get(),local);if(rc)return rc;
 CU22(cuMemsetD8(r.ptr,0,r.n));CU22(cuCtxSynchronize());
 int other=-1;CU22(cuMemExportToShareableHandle(&other,r.handle,CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,0));
 if(other<0)return -34;
 *addr=r.ptr;*fd=other;*store=obj.release();return 0;
}
extern "C" int other22(void*store,int owner,int fd,uint64_t*out){
 using namespace vm22;
 if(!store||!out||fd<0)return -35;
 auto*p=static_cast<Mapping*>(store);
 int rc=verify(p,owner);if(rc)return rc;
 auto& r=p->sub[owner];
 if(r.allocated||p->local==owner)return -36;
 int can=0;CU22(cuDeviceCanAccessPeer(&can,p->local,owner));
 if(!can)return -37;
 CU22(cuMemImportFromShareableHandle(&r.handle,reinterpret_cast<void*>(intptr_t(fd)),CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR));
 r.allocated=true;rc=access(p,owner);if(rc)return rc;
 *out=r.ptr;return 0;
}
extern "C" int free22(void*store){
 using namespace vm22;
 if(!store)return 0;
 auto*p=static_cast<Mapping*>(store);
 int rc=verify(p,p->local);if(rc)return rc;
 CU22(cuCtxSynchronize());
 int result=0;
 for(int i=0;i<p->world;i++)if(i!=p->local){int err=p->sub[i].cleanup();if(err)result=err;}
 int err=p->sub[p->local].cleanup();if(err)result=err;
 delete p;return result;
}
namespace vm22 {
__device__ __forceinline__ unsigned int signature(unsigned seed,unsigned pos,int sender){
 unsigned int a=seed+(pos*0x7f4a7c15u)+unsigned(sender)*0x9e3779b9u;
 a=(a^(a>>16))*0x85ebca6bu;
 return a^(a>>13);
}
__global__ void send(unsigned int* out,unsigned seed,unsigned count,int src){
 for(int j=blockIdx.x*blockDim.x+threadIdx.x;j<count;j+=blockDim.x*gridDim.x)
     out[j]=signature(seed,j,src);
}
__global__ void verify_all(const unsigned int*mem,unsigned seed,unsigned stride,int num,unsigned*errors){
 unsigned bad=0;
 for(unsigned j=blockIdx.x*blockDim.x+threadIdx.x;j<num*stride;j+=blockDim.x*gridDim.x){
    const int src=j/stride,loc=j%stride;
    auto expected=(loc<32||loc>=stride-32)?0u:signature(seed,loc-32,src);
    bad+=mem[j]!=expected;
 }
 if(bad)atomicAdd(errors,bad);
}
}
extern "C" int verify_send22(void*store,unsigned seed){
 using namespace vm22;
 if(!store)return -41;
 auto*p=static_cast<Mapping*>(store);int rc=verify(p,p->local);if(rc)return rc;
 unsigned stride=p->bytes/(4*p->world);
 for(int j=0;j<p->world;j++){
    if(!p->sub[j].mapped)return -43;
    unsigned int* target=reinterpret_cast<unsigned int*>(p->sub[j].ptr);
    send<<<128,256>>>(target+stride*p->local+32,seed,stride-64,p->local);
    if(cudaGetLastError()!=cudaSuccess)return -44;
 }
 return int(cudaDeviceSynchronize());
}
extern "C" int verify_get22(void*store,unsigned seed){
 using namespace vm22;
 if(!store)return -45;
 auto*p=static_cast<Mapping*>(store);int rc=verify(p,p->local);if(rc)return rc;
 unsigned stride=p->bytes/(4*p->world),*err=nullptr;
 if(cudaMalloc(&err,4)!=cudaSuccess)return -46;
 unsigned* mine=reinterpret_cast<unsigned*>(p->sub[p->local].ptr);
 if(cudaMemset(err,0,4)!=cudaSuccess){cudaFree(err);return -47;}
 verify_all<<<128,256>>>(mine,seed,stride,p->world,err);
 unsigned bad=~0u;
 auto e=cudaMemcpy(&bad,err,4,cudaMemcpyDeviceToHost);cudaFree(err);
 if(e!=cudaSuccess||bad)return -48;
 if(cudaMemset(mine,0,p->bytes)!=cudaSuccess)return -49;
 return int(cudaDeviceSynchronize());
}
