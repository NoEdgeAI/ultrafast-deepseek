#pragma once
// The test maps only buffers created by this process. Avoid global legacy
// peer enablement, which is unsuitable for a small BAR and a large model.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <stdexcept>
namespace arena22 {
inline void checked(CUresult rc,const char* op){
 if(rc==CUDA_SUCCESS)return;
 const char *msg=nullptr;cuGetErrorString(rc,&msg);
 std::fprintf(stderr,"VMM %s: %d %s\n",op,int(rc),msg?msg:"");
 throw std::runtime_error("VMM operation failed");
}
inline void rt(cudaError_t rc,const char* op){
 if(rc==cudaSuccess)return;
 std::fprintf(stderr,"runtime %s: %d %s\n",op,int(rc),cudaGetErrorString(rc));
 throw std::runtime_error("runtime operation failed");
}
inline int init(bool peers){
 checked(cuInit(0),"init");
 int n=-1;rt(cudaGetDeviceCount(&n),"count");
 if(n<1||n>10)throw std::runtime_error("check GPU visibility");
 if(peers){
    const char *approved=std::getenv("P102_ISOLATED_PEER_CHECK");
    if(!approved||std::strcmp(approved,"allocated-windows")!=0)throw std::runtime_error("offline peer tests not enabled");
 }
 for(int i=0;i<n;i++){
    int v=0;checked(cuDeviceGetAttribute(&v,CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,i),"vmm");
    if(!v)throw std::runtime_error("no VMM");
    if(peers)for(int j=0;j<n;j++)if(i!=j){
       int enabled=0;checked(cuDeviceCanAccessPeer(&enabled,i,j),"capability");
       if(!enabled)throw std::runtime_error("peer direction not supported");
    }
    rt(cudaSetDevice(i),"choose");rt(cudaFree(nullptr),"initialize device");
 }
 return n;
}
struct Mapping {
  CUdeviceptr addr=0;
  CUmemGenericAllocationHandle handle=0;
  size_t bytes=0,granularity=0;
  bool reserved=false,allocated=false,mapped=false;
  int owner=-1;
  Mapping()=default;
  Mapping(const Mapping&)=delete;
  Mapping&operator=(const Mapping&)=delete;
  void setup(int peer,int count,size_t need,bool all,bool ipc=false){
     if(need==0||need>(16u<<20)||count>8||peer<0||peer>=count||reserved)throw std::runtime_error("bad buffer request");
     owner=peer;rt(cudaSetDevice(owner),"allocation device");
     CUmemAllocationProp property{};
     property.type=CU_MEM_ALLOCATION_TYPE_PINNED;
     property.location.type=CU_MEM_LOCATION_TYPE_DEVICE;
     property.location.id=owner;
     if(ipc)property.requestedHandleTypes=CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
     checked(cuMemGetAllocationGranularity(&granularity,&property,CU_MEM_ALLOC_GRANULARITY_MINIMUM),"granularity");
     bytes=((need+granularity-1)/granularity)*granularity;
     if(bytes>(16u<<20))throw std::runtime_error("large mapping");
     checked(cuMemAddressReserve(&addr,bytes,0,0,0),"reserve");reserved=true;
     checked(cuMemCreate(&handle,bytes,&property,0),"physical");allocated=true;
     checked(cuMemMap(addr,bytes,0,handle,0),"map");mapped=true;
     std::vector<CUmemAccessDesc> visible;
     for(int i=0;i<count;i++)if(all||i==owner){
        CUmemAccessDesc a{};
        a.location.type=CU_MEM_LOCATION_TYPE_DEVICE;a.location.id=i;
        a.flags=CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        visible.push_back(a);
     }
     checked(cuMemSetAccess(addr,bytes,visible.data(),visible.size()),"grant");
     for(auto& desc:visible){
        unsigned long long value=0;
        checked(cuMemGetAccess(&value,&desc.location,addr),"rights");
        if(value!=CU_MEM_ACCESS_FLAGS_PROT_READWRITE)throw std::runtime_error("unexpected rights");
     }
  }
  void release(){
     if(owner>=0)rt(cudaSetDevice(owner),"release device");
     if(mapped){checked(cuMemUnmap(addr,bytes),"unmap");mapped=false;}
     if(allocated){checked(cuMemRelease(handle),"release");allocated=false;}
     if(reserved){checked(cuMemAddressFree(addr,bytes),"free");reserved=false;}
     owner=-1;
  }
  ~Mapping(){if(owner>=0)try{release();}catch(...){}}
  template<class T>T* p()const{return reinterpret_cast<T*>(addr);}
};
}
