// Isolated SM89 sanitizer test for the exact binaries intended for the
// trial. Only synthetic pages. Exercise end masking, offsets, page
// faults in the table, noncompact strides, and output guard words.
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <cstdlib>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <algorithm>
#include <cassert>
using namespace std;
using U=uint32_t; using C=uint8_t;
#define CK(call) do{int err=int(call);if(err){fprintf(stderr,"CUDA %d at %d\n",err,__LINE__);exit(11);}}while(0)
using Fn=int(*)(const U*,const C*,const float*,const int*,const int*,const int*,const int*,float*,
       int,int,int,int,int,int,int,int,int,int,int,int,int,cudaStream_t);
template<class T>struct buf{
    vector<T> h;
    T*p;
    buf(size_t n,T v):h(n,v){CK(cudaMalloc(&p,n*sizeof(T)));}
    ~buf(){cudaFree(p);}
    void send(){CK(cudaMemcpy(p,h.data(),h.size()*sizeof(T),cudaMemcpyHostToDevice));}
    void read(){CK(cudaMemcpy(h.data(),p,h.size()*sizeof(T),cudaMemcpyDeviceToHost));}
};
long long check(Fn kernel,int which,int n,int sz,int extent,int turn,bool flat=false,int mode=7){
    int num=(extent+sz-1)/sz, width=which==1?16384:extent;
    int stride=68*sz+256,sc=2051,ws=36,so=width+19;
    buf<U> Q(n*2048,0x3f803f80u);
    buf<C> K(num*stride,0x22);
    buf<float> W(n*ws,1.f),Y(n*so+32,515.0f);
    int pitch=num+9;
    buf<int> page(pitch*n,0),end(n,0),cand(n*sc,-1),limit(n+1,0),start(n,0),cu(2,0);
    for(int i=0;i<num;i++){
        fill(K.h.begin()+i*stride+sz*64,K.h.begin()+i*stride+sz*68,(C)127);
        page.h[i]=i%7==2?-1:i%11==5?num+1:num-1-i;
    }
    for(int r=0;r<n;r++){
        for(int i=0;i<num;i++)page.h[r*pitch+i]=(flat&&r!=0&&((i+r+turn)%5==0))?-1:page.h[i];
        int top=(r+turn)%7;
        end.h[r]=top==0?0:top==1?2:top==2?17:top==3?sz-1:top==4?sz:top==5?extent-3:extent;
        int mc=0;
        for(int x=0;x<2048;x++){
            int k=x%17==0?INT32_MAX:x%5==2?-1:x%4==0?x:(7*x+turn)%(num*sz/8+5);
            cand.h[r*sc+x]=k;
            if(k>=0 && k<(end.h[r]+7)/8)mc=x+1;
        }
        limit.h[r]=mc*8;
        start.h[r]=(r%3?turn+10*r:turn);
    }
    cu.h[0]=turn;cu.h[1]=extent;
    K.send();Q.send();W.send();page.send();end.send();cand.send();start.send();cu.send();limit.send();Y.send();
    CK(kernel(Q.p,K.p,W.p,page.p,end.p,which==0?nullptr:which==1?cand.p:start.p,
       which==0?nullptr:which==1?limit.p:cu.p,Y.p+16,n,width,sz,num,num,stride,ws,so,
       which==1?sc:0,flat?pitch:0,64,which==2?32:256,mode,nullptr));
    CK(cudaDeviceSynchronize());
    Y.read();
    for(size_t j=0;j<Y.h.size();j++){
        float expected=515.f;
        if(j>=16&&j<Y.h.size()-16){
            int r=(j-16)/so,c=(j-16)%so;
            if(c<width){
                int64_t token=which==1?int64_t(cand.h[r*sc+c/8])*8+c%8:which==2?c-turn:c;
                bool ok=token>=0&&token<extent&&(which==1?token<end.h[r]:c<end.h[r])&&
                    (which!=2||c>=start.h[r]);
                if(ok)ok=unsigned(page.h[(flat?r*pitch:0)+token/sz])<unsigned(num);
                expected=ok?4096.f:-INFINITY;
            }
        }
        if(Y.h[j]!=expected){
            fprintf(stderr,"mismatch shape %d %d %d %d index %zu value %.5f versus %.5f\n",which,n,sz,turn,j,Y.h[j],expected);
            exit(22);
        }
    }
    return Y.h.size();
}
int main(){
    int n=0;CK(cudaGetDeviceCount(&n));assert(n==1);
    cudaDeviceProp props;CK(cudaGetDeviceProperties(&props,0));assert(props.major==8&&props.minor==9);
    void*a=dlopen("./libconvert261.so",RTLD_LOCAL|RTLD_NOW);
    void*b=dlopen("./libconvert261.so",RTLD_LOCAL|RTLD_NOW);
    assert(a&&b);
    Fn main25=(Fn)dlsym(a,"decode261");
    Fn pre25=(Fn)dlsym(b,"prompt261");
    Fn packed=(Fn)dlsym(a,"flat261");assert(main25&&pre25&&packed);
    long long total=0;int shapes=0;
    for(int mode:{0,1,2})for(int sz:{64,128})for(int turn:{0,1,6})
        for(int rows:{1,4,7,8}){
            total+=check(mode==2?pre25:main25,mode,mode==2?rows+4:rows,sz,4547+turn,turn,false,mode==2?4:7);
            if(mode!=2){total+=check(packed,mode,rows,sz,4547+turn,turn,true,7);shapes++;}
            shapes++;
        }
    void*c=dlopen("./libconvert261.so",RTLD_LOCAL|RTLD_NOW);
    assert(c);
    Fn cb=(Fn)dlsym(c,"blocks261");
    assert(cb);
    for(int sz:{64,128})for(int turn:{0,7})
        for(int rows:{12,32,133}){
            total+=check(cb,1,rows,sz,5211+turn,turn,false,1);
            shapes++;
        }
    dlclose(c);
    CK(cudaDeviceSynchronize());
    printf("guarded index262 shapes %d values %lld\n",shapes,total);
    dlclose(b);dlclose(a);return 0;
}
