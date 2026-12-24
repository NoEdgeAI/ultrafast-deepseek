// Small BF16 numerical conformance probe. Each rank allocates exactly two
// image rows slabs and a tiny read-only table. All input values are synthetic.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <nccl.h>
#include <vector>
#include <iostream>
#include <fstream>
#include <array>
#include <string>
#include <cstring>
#include <algorithm>
#include <unistd.h>
#include <cstdlib>
#include <sys/stat.h>
using Half=__nv_bfloat16;
using Word=unsigned short;
using std::string;
#define CUDA_OK(call) do {auto rc=(call); if(rc!=cudaSuccess){std::cerr << "cuda " << int(rc) << " at " << __LINE__ << std::endl;return 9;}}while(0)
#define NCCL_OK(call) do {auto rc=(call); if(rc!=ncclSuccess){std::cerr << "collective " << int(rc) << " at " << __LINE__ << std::endl;return 10;}}while(0)
static int mib(){
 size_t free=0,cap=0;
 if(cudaMemGetInfo(&free,&cap)!=cudaSuccess)return -1;
 return int(free>>20);
}
static bool wait_file(const std::string&name){
 for(int j=0;j<10000;j++){
    if(access(name.c_str(),F_OK)==0)return true;
    usleep(2000);
 }
 return false;
}
static bool latch(int rank,int nr,int step){
 auto name=[step](int j){return "meet"+std::to_string(step)+"_"+std::to_string(j);};
 std::ofstream(name(rank)).put('1');
 for(int j=0;j<nr;j++)if(!wait_file(name(j)))return false;
 return true;
}
__global__ void repeat64(Word* dst,const Word* src,int count){
 for(int j=threadIdx.x+blockDim.x*blockIdx.x;j<count;j+=blockDim.x*gridDim.x)dst[j]=src[j&63];
}
static Word pack(float v){
 unsigned q;std::memcpy(&q,&v,4);q+=0x7fffu+((q>>16)&1u);
 return Word(q>>16);
}
static unsigned rnd(unsigned a){
 a^=a>>16;a*=0x85ebca6bu;a^=a>>13;a*=0xc2b2ae35u;a^=a>>16;return a;
}
static std::array<Word,256> patterns(int rank){
 std::array<Word,256> a{};
 int idx=0;
 for(int i=0;i<6;i++)for(int j=i+1;j<7;j++)for(int k=j+1;k<8;k++){
    int t[]={i,j,k};
    for(int m=0;m<3;m++){
        int z=t[m],x=t[(m+1)%3],y=t[(m+2)%3];
        a[idx++]=pack(rank==z?1.f:rank==x?2048.f:rank==y?-2048.f:0.f);
    }
 }
 for(;idx<256;idx++){
    unsigned u=rnd(731131*idx+rank*82341+47289);
    a[idx]=Word((u&0x807f)|((117+((u>>16)%17))<<7));
 }
 return a;
}
static void compact(const std::string&name,const std::vector<Word>&host,int count){
 // Encode runs of exactly repeated 64-element groups. Reconstruct and
 // verify by simple equality in the independent CPU analysis.
 std::ofstream out(name,std::ios::binary);
 unsigned begin=0;
 for(unsigned q=64;q<=unsigned(count);q+=64){
    if(q==unsigned(count)||std::memcmp(host.data()+begin,host.data()+q,128)){
        unsigned length=(q-begin)/64;
        out.write((const char*)&length,4);
        out.write((const char*)(host.data()+begin),128);
        begin=q;
    }
 }
}
int main(int argc,char**argv){
 umask(0077);
 if(argc!=4)return 2;
 int rank=std::atoi(argv[1]),nr=std::atoi(argv[2]),floor=std::atoi(argv[3]);
 if((nr!=2&&nr!=8)||rank<0||rank>=nr||floor<205)return 2;
 if(rank!=0&&!wait_file("initgo"))return 21;
 int ndev=0;
 CUDA_OK(cudaGetDeviceCount(&ndev));
 if(ndev!=nr)return 22;
 CUDA_OK(cudaSetDevice(rank));
 CUDA_OK(cudaFree(nullptr));
 int m0=mib();
 std::cout<<"context "<<rank<<" "<<m0<<std::endl;
 if(m0<floor+123)return 23;
 if(!rank)std::ofstream("initgo").put('1');
 std::ifstream list("shapes");
 int row;std::vector<int> matrix;
 while(list>>row){
    if(row<1||row>9500||matrix.size()>128)return 24;
    matrix.push_back(row);
 }
 if(matrix.empty())return 25;
 if(!latch(rank,nr,1))return 26;
 cudaStream_t st;
 CUDA_OK(cudaStreamCreateWithFlags(&st,cudaStreamNonBlocking));
 ncclUniqueId id;
 if(rank==0){
    NCCL_OK(ncclGetUniqueId(&id));
    std::ofstream output("peer.stage",std::ios::binary);
    output.write((char*)&id,sizeof(id));output.close();
    if(std::rename("peer.stage","peer.ready")!=0)return 27;
 }else{
    if(!wait_file("peer.ready"))return 28;
    std::ifstream input("peer.ready",std::ios::binary);
    input.read((char*)&id,sizeof(id));if(!input)return 29;
 }
 ncclComm_t group;
 NCCL_OK(ncclCommInitRank(&group,nr,id,rank));
 int m1=mib();int maxn=1024*(*std::max_element(matrix.begin(),matrix.end()));
 int memory=int((4*size_t(maxn)+((1u<<20)-1))>>20);
 std::cout<<"group "<<rank<<" "<<m1<<" "<<memory<<std::endl;
 if(m1<floor+memory+18)return 30;
 Word *a,*b,*p;
 CUDA_OK(cudaMalloc(&a,2*maxn));CUDA_OK(cudaMalloc(&b,2*maxn));CUDA_OK(cudaMalloc(&p,512));
 auto vec=patterns(rank);
 CUDA_OK(cudaMemcpy(p,vec.data(),512,cudaMemcpyHostToDevice));
 std::vector<Word> host(rank==0?maxn:0);
 if(!latch(rank,nr,2))return 31;
 if(rank==0)std::remove("peer.ready");
 int low=mib(),measure=0;
 for(int rows:matrix){
    int count=1024*rows;
    for(int k=-1;k<4;k++){
        if(access("halt",F_OK)==0)return 32;
        repeat64<<<1024,256,0,st>>>(a,p+std::max(0,k)*64,count);
        CUDA_OK(cudaPeekAtLastError());
        NCCL_OK(ncclAllReduce(a,b,count,ncclBfloat16,ncclSum,group,st));
        CUDA_OK(cudaStreamSynchronize(st));
        if(!rank&&k>=0){
            CUDA_OK(cudaMemcpy(host.data(),b,2*count,cudaMemcpyDeviceToHost));
            compact("grid_"+std::to_string(rows)+"_"+std::to_string(k)+".bin",host,count);
            if(nr==2){
                auto orig=patterns(0),other=patterns(1);
                for(int j=0;j<count;j++){
                    int t=k*64+(j&63);
                    unsigned l=unsigned(orig[t])<<16,r=unsigned(other[t])<<16;
                    float a0,b0;std::memcpy(&a0,&l,4);std::memcpy(&b0,&r,4);
                    if(host[j]!=pack(a0+b0))return 33;
                }
            }
        }
        low=std::min(low,mib());
        if(low<floor)return 34;
    }
    measure++;
    if(!rank)std::cout<<"shape "<<rows<<" "<<low<<std::endl;
 }
 if(!latch(rank,nr,3))return 35;
 NCCL_OK(ncclCommDestroy(group));CUDA_OK(cudaFree(a));CUDA_OK(cudaFree(b));CUDA_OK(cudaFree(p));CUDA_OK(cudaStreamDestroy(st));
 std::cout<<"done "<<rank<<" "<<measure<<" "<<low<<std::endl;
 return 0;
}
