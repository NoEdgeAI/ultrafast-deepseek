// Self-test on a single auxiliary GPU, using it as two independent
// producers of two input vectors. All retained values are synthetic.
#define main numbered24
#include "hostbench24.cu"
#undef main
__global__ void testdata24(H*x,int n,unsigned seed,int style){
    for(int i=threadIdx.x+blockIdx.x*blockDim.x;i<n*2;i+=gridDim.x*blockDim.x){
        unsigned a=scramble22(i*521u+seed);
        unsigned j=(i<n?i:i-n);
        unsigned exp=style==0?109+(a>>11)%26:style==1?(i/4+seed+int(i>=n))%232:((a>>12)%235);
        unsigned z=(a&0x807f)|(exp<<7);
        if((i&63)==15)z=0x8000u;
        if((j&1023)==500)z=(i<n?0x0081u:0x8080u);
        x[i]=H(z);
    }
}
__global__ void testresults24(const H*x,const H*y,int n,int count,unsigned*bad){
    for(int i=threadIdx.x+blockIdx.x*blockDim.x;i<n*count;i+=gridDim.x*blockDim.x){
        int j=i/n*2*n+(i%n);
        float a=__uint_as_float(unsigned(x[j])<<16),b=__uint_as_float(unsigned(x[j+n])<<16);
        float s=__fadd_rn(__fadd_rn(0.f,a),b);
        if(y[i]!=__bfloat16_as_ushort(__float2bfloat16_rn(s)))atomicAdd(bad,1);
    }
}
int main(){
    int devices;TRY22(cudaGetDeviceCount(&devices));assert(devices==1);
    TRY22(cudaSetDevice(0));size_t available,size;TRY22(cudaMemGetInfo(&available,&size));assert(available>=9000ull<<20);
    bind22(18);
    Region*h=(Region*)mmap(nullptr,2*sizeof(Region),PROT_READ|PROT_WRITE,MAP_ANONYMOUS|MAP_SHARED,-1,0);
    assert(h!=MAP_FAILED);
    madvise(h,2*sizeof(Region),MADV_NOHUGEPAGE);
    std::memset(h,0,2*sizeof(Region));
    TRY22(cudaHostRegister(h,2*sizeof(Region),cudaHostRegisterMapped|cudaHostRegisterPortable));
    Region *dev;TRY22(cudaHostGetDevicePointer((void**)&dev,h,0));
    H*x,*y;unsigned*bad,*seq;
    constexpr int RUNS=64,REPS=4;
    TRY22(cudaMalloc(&x,2*MAXWORD*RUNS*2));TRY22(cudaMalloc(&y,MAXWORD*RUNS*2));
    TRY22(cudaMalloc(&bad,4));TRY22(cudaMalloc(&seq,128*4));
    cudaStream_t st;TRY22(cudaStreamCreateWithFlags(&st,cudaStreamNonBlocking));
    U values=0;int simulations=0;
    for(int m=4;m<=8;m++)for(int style=1;style<=3;style++)for(int cpu:{8,16,32}){
        pause_check();
        int n=m*5120;cudaGraph_t g;cudaGraphExec_t exec;
        std::memset(h,0,2*sizeof(Region));TRY22(cudaMemset(seq,0,128*4));TRY22(cudaMemset(bad,0,4));
        TRY22(cudaStreamBeginCapture(st,cudaStreamCaptureModeThreadLocal));
        for(int k=0;k<RUNS;k++){
            service24::Q* in=(service24::Q*)(x+k*2*n);
            service24::Q* out=(service24::Q*)(y+k*n);
            int blocks=cpu==8?4:8;
            if(style==3)service24::show<3,true><<<blocks,256,0,st>>>(dev,in,out,seq,0,n/4,cpu,100,400);
            else service24::show<1,true><<<blocks,256,0,st>>>(dev,in,out,seq,0,n/4,cpu,120,0);
        }
        TRY22(cudaStreamEndCapture(st,&g));TRY22(cudaGraphInstantiate(&exec,g,0));TRY22(cudaGraphUpload(exec,st));
        TRY22(cudaStreamSynchronize(st));TRY22(cudaDeviceSynchronize());
        void*pool=threads24(h,2,cpu,n/4,style,0,RUNS*REPS,24);
        if(!pool)return 8;
        for(int r=0;r<REPS;r++){
            for(int j=0;j<RUNS;j++)
                testdata24<<<112,256,0,st>>>(x+2*n*j,n,j+7237u*r+324724u,r%3);
            TRY22(cudaGraphLaunch(exec,st));
            testresults24<<<384,256,0,st>>>(x,y,n,RUNS,bad);
            TRY22(cudaStreamSynchronize(st));
            unsigned mismatches;TRY22(cudaMemcpy(&mismatches,bad,sizeof(unsigned),cudaMemcpyDeviceToHost));
            if(mismatches||h->fault[0].v){std::fprintf(stderr,"mismatch row=%d style=%d threads=%d rep=%d count=%u fence=%llu\n",m,style,cpu,r,mismatches,h->fault[0].v);return 6;}
            values+=n*RUNS;
        }
        if(finish24(pool))return 9;
        TRY22(cudaGraphExecDestroy(exec));TRY22(cudaGraphDestroy(g));simulations++;
        if(cpu==32){printf("tested %d %d %d %llu\n",m,style,cpu,values);std::fflush(stdout);}
    }
    TRY22(cudaStreamDestroy(st));TRY22(cudaFree(x));TRY22(cudaFree(y));TRY22(cudaFree(seq));TRY22(cudaFree(bad));
    TRY22(cudaHostUnregister(h));munmap(h,2*sizeof(Region));
    printf("checked %d simulations %llu exact outputs\n",simulations,values);
}
