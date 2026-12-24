    __shared__ float tmp[SPLITS][128];
    __shared__ unsigned short words[128];
    tmp[warp][lane]=acc.x;tmp[warp][lane+32]=acc.y;
    tmp[warp][lane+64]=acc.z;tmp[warp][lane+96]=acc.w;
    __syncthreads();
    if(t<128){
        int r=t/16;
        int off=tile*16+(t%16);
        int slot=(t%8)*4+(r>>1)+(r&1)*32+(t&8)*8;
        float sum=0.f;
        #pragma unroll
        for(int i=0;i<SPLITS;i++)sum=__fadd_rn(sum,tmp[i][slot]);
        unsigned short raw=__bfloat16_as_ushort(__float2bfloat16_rn(sum));
        if(r<m)output[r*n+off]=__ushort_as_bfloat16(raw);
        if constexpr(Delivery&1)words[t]=raw;
        else{
           unsigned lo=raw;
           unsigned hi=__shfl_down_sync(0xffffffffu,lo,1);
           unsigned u=lo|(hi<<16),v=__shfl_down_sync(0xffffffffu,u,2);
           if(r<m&&(t&3)==0){
              int pos=tile*4*m+(t>>2),rank=box.rank;
              U step=box.seq[0]+1;
              U tag=ticket22::stamp(unsigned((step-1)%127)+1);
              ticket22::write((U*)box.host[0].inputs[rank]+pos,(U*)box.host[1].inputs[rank]+pos,
                      U(u)|(U(v)<<32),tag,step);
           }
        }
    }
    if constexpr(Delivery&1){
        __syncthreads();
        if(t<4*m){
           int pos=tile*4*m+t,rank=box.rank;
           U step=box.seq[0]+1;
           U tag=ticket22::stamp(unsigned((step-1)%127)+1);
           U q=0;
           #pragma unroll
           for(int j=0;j<4;j++)q|=U(words[t*4+j])<<(16*j);
           ticket22::write((U*)box.host[0].inputs[rank]+pos,(U*)box.host[1].inputs[rank]+pos,q,tag,step);
        }
    }
}
__device__ __forceinline__ int natural(int q,int m){
    int tile=q/(4*m);
    return (tile<<2)+(q&3)+1280*((q-4*m*tile)>>2);
}
__global__ void finish(const U*__restrict__ local,U*__restrict__ y,int m,Mailbox b,
                WarmList table,ReadBook18 book){
    const int t=threadIdx.x,i=blockIdx.x,T=blockDim.x;
    if(i>=b.bands){
        history_read(table,i-b.bands,gridDim.x-b.bands,book);
        return;
    }
    Region* h=b.host;
    U step=b.seq[i]+1;
    int rank=b.rank;
    if(step>=(1ULL<<56)){if(!t)announce(h->fault+rank,step);asm volatile("trap;");}
    unsigned id=unsigned((step-1)%127)+1;
    U tag=ticket22::stamp(id);
    int stripe=320/b.bands;
    int pitch=4*m;
    int first=stripe*i*pitch,stop=first+stripe*pitch;
    int at=stripe/leg(8,b.ratio,8)*pitch;
    int lo=first+at*leg(rank,b.ratio,8),hi=first+at*leg(rank+1,b.ratio,8);
    Word*err=h->fault+rank;
    __syncthreads();
    if(!t){b.seq[i]=step;sweep22::delay(b.pace*i);}
    __syncthreads();
    for(int k=lo+t;k<hi;k+=T){
       U a[8];unsigned retry=0;
       #pragma unroll
       for(int j=0;j<8;j++){
          if(j==rank){a[j]=local[natural(k,m)];continue;}
          a[j]=sweep22::load((U*)h[0].inputs[j]+k);
          retry|=unsigned(!ticket22::fresh(a[j],id))<<j;
       }
       U start=clock64();
       while(retry){
          if(clock64()-start>1500000000ULL){announce(err,id);asm volatile("trap;");}
          __nanosleep(71);
          #pragma unroll
          for(int j=0;j<8;j++)if(retry&(1u<<j)){
             a[j]=sweep22::load((U*)h[0].inputs[j]+k);
             if(ticket22::fresh(a[j],id))retry&=~(1u<<j);
          }
       }
       #pragma unroll
       for(int j=0;j<8;j++)if(j!=rank)a[j]=ticket22::decoded(a[j],(U*)h[1].inputs[j]+k,step,err);
       U merged=ticket22::fsum<8>(a);y[natural(k,m)]=merged;
       ticket22::write((U*)h[0].output+k,(U*)h[1].output+k,merged,tag,step);
    }
    __syncthreads();
    if(!t)sweep22::delay(610);
    __syncthreads();
    for(int j=first+t;j<stop-hi+lo;j+=T){
        int k=j<lo?j:j+hi-lo;
        U value=ticket22::poll((U*)h[0].output+k,id,err);
        y[natural(k,m)]=ticket22::decoded(value,(U*)h[1].output+k,step,err);
    }
}
static int send(const void*x,const void*w,const void*ws,void*raw,int m,int delivery,Mailbox box,cudaStream_t s){
    if(m<4||m>8||!box.seq||!box.host||box.rank<0||box.rank>=8)return -11;
    if(box.bands<1||box.bands>16||(box.ratio!=1&&box.ratio!=2)||320%(box.bands*(box.ratio==1?8:10)))return -12;
    #define TO22(V) case V:projection<8,32,true,V,2><<<320,256,0,s>>>((const uint8_t*)x,nullptr,(const uint4*)w,(const uint16_t*)ws,(__nv_bfloat16*)raw,m,5120,box);break
    switch(delivery){TO22(0);TO22(1);TO22(2);TO22(3);default:return -13;}
    #undef TO22
    return int(cudaPeekAtLastError());
}
}

