// Validate actual data at the owning GPU and guard both sides of the
// range. A peer writing and then reading its own alias is insufficient.
#include "arena22.cuh"
#include <algorithm>
using arena22::rt;
using V=unsigned;
__device__ inline V data22(V seed,V pos){
 V x=seed+pos*1500450271u;
 x^=x>>15;x*=0x9e3779b1u;
 return x^(x>>11);
}
__global__ void init22(V*x,V n,V seed){
 for(V k=threadIdx.x+blockIdx.x*blockDim.x;k<n;k+=gridDim.x*blockDim.x)x[k]=data22(seed,k);
}
__global__ void store22(V*x,V first,V size,V seed){
 for(V j=threadIdx.x+blockIdx.x*blockDim.x;j<size;j+=gridDim.x*blockDim.x){
    V k=first+j;x[k]=data22(seed,k);
 }
}
__global__ void scan22(const V*x,V n,V first,V size,V base,V change,V*bad){
 V err=0;
 for(V k=threadIdx.x+blockIdx.x*blockDim.x;k<n;k+=gridDim.x*blockDim.x){
    V seed=(k>=first&&k<first+size)?change:base;
    if(x[k]!=data22(seed,k))err++;
 }
 if(err)atomicAdd(bad,err);
}
inline void sync(){
 rt(cudaGetLastError(),"launch");rt(cudaDeviceSynchronize(),"sync");
}
unsigned compare(int reader,const V*x,V n,V first,V size,V base,V change){
 rt(cudaSetDevice(reader),"check device");
 V*bad;rt(cudaMalloc(&bad,sizeof(V)),"counter");
 rt(cudaMemset(bad,0,sizeof(V)),"clear");
 scan22<<<256,256>>>(x,n,first,size,base,change,bad);sync();
 V result=0;rt(cudaMemcpy(&result,bad,sizeof(V),cudaMemcpyDeviceToHost),"read result");
 rt(cudaFree(bad),"free counter");return result;
}
void run(bool peer,int rounds,int mib){
 int count=arena22::init(peer);
 if((count>8)||(peer&&count<2))throw std::runtime_error("use a subset of 2 to 8 GPUs");
 if(mib<2||mib>16||rounds<1||rounds>12)throw std::runtime_error("bad test bounds");
 arena22::Mapping pools[8];
 for(int i=0;i<count;i++)pools[i].setup(i,count,(size_t)mib<<20,peer);
 unsigned long long checked=0;unsigned pairs=0,ops=0;
 for(int i=0;i<count;i++){
    V n=pools[i].bytes/sizeof(V);auto ptr=pools[i].p<V>();
    for(int k=0;k<count;k++){
        if(peer==(i==k))continue;
        pairs++;
        for(int j=0;j<rounds;j++){
            V base=21612u+1891*i+39*k+67194*j,change=base^0x4b38a29fu;
            rt(cudaSetDevice(i),"owner");
            init22<<<256,256>>>(ptr,n,base);sync();
            if(compare(k,ptr,n,0,0,base,change))throw std::runtime_error("peer-read signature differs");
            checked+=n;
            V size=(j%3==0?1024u:j%3==1?V(131072):n/2);
            V first=(j%3==0?n/2-32u:j%3==1?n-size-1024u:n/4);
            if(!size||first+size>n)throw std::runtime_error("bad data layout");
            rt(cudaSetDevice(k),"sender");store22<<<128,256>>>(ptr,first,size,change);sync();
            if(compare(i,ptr,n,first,size,base,change))throw std::runtime_error("owner verification failed");
            checked+=n;ops++;
        }
        std::printf("verified owner=%d sender=%d rounds=%d MiB=%d\n",i,k,rounds,mib);std::fflush(stdout);
    }
 }
 for(int i=count-1;i>=0;i--)pools[i].release();
 std::printf("complete peer=%d directions=%u operations=%u verified_words=%llu\n",peer,pairs,ops,checked);
}
int main(int argc,char**argv){
 if(argc!=4)return 1;
 bool peer=std::strcmp(argv[1],"peer")==0;
 if(!peer&&std::strcmp(argv[1],"local")!=0)return 1;
 try{run(peer,std::atoi(argv[2]),std::atoi(argv[3]));return 0;}
 catch(const std::exception& e){std::fprintf(stderr,"stopped %s\n",e.what());return 3;}
}
