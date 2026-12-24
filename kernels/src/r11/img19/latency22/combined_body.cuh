namespace combo22 {
struct Control {
  Region* host;
  unsigned* epoch;
  const int* enabled;
  direct22::View peers;
  unsigned* peerSequence;
  int peer_style,peer_tiles,peer_pace,peer_weight;
};
static_assert(sizeof(Control)==112);
template<int K,int Style>
__global__ __launch_bounds__(256,1) void batch(const Vec*x,const Vec*shared,Vec*y,Region*legacy,unsigned*sequence,int rank,int rows,
                         int nstripe,int weight,int pause,WarmList table,int mode,
                         const int*active,ReadBook18 history,Control test,int cover){
 // The trial with every row count slowed M5..8. Keep those on the
 // inherited full-precision path, including prefetch depth. A peer trial
 // still has one independent plan for every width.
 const int policy=*(test.enabled);
 const int flags=(rows!=4 && (policy&3)==1)?0:policy;
 const int route=flags&3;
 constexpr int tile=4;
 if(blockIdx.x>=cover){
   if(!active||!((*active)&(K==6?2:1)))return;
   const int current=blockIdx.x-cover;
   const int blocks=gridDim.x-cover;
   if constexpr(K==0){
     if(history.enabled&&*history.enabled&&((*active)&4)){
       if(flags&4){
         history.count=min(history.count,rows<=5?2:3);
         history.down=min(history.down,history.count);
       }else if(flags&8){
         history.count=min(history.count,1);
         history.down=0;
       }
       history_read(table,current,blocks,history);
       return;
     }
   }
   warm16(table,mode,current,blocks,((*active)&4)!=0);return;
 }
 if(!route){
   if(blockIdx.x<nstripe)
     joint::plain22<8,Style,K>(x,shared,y,legacy,sequence,rank,rows*640,nstripe,weight,pause);
   return;
 }
 if(route==1){
   if(blockIdx.x<tile){
    const int skew=3000/tile;
    const int ratio=tile<=4?2:1;
    ticket22::pass<8,0,K>((const U*)x,(U*)y,test.host,test.epoch,rank,rows*1280,
                  skew,1100,850,ratio,tile,(const U*)shared);
   }
   return;
 }
 if(route==2&&test.peerSequence&&blockIdx.x<test.peer_tiles){
     #define DIRECT22(S) case S: direct22::exchange<8,S,K>(x,y,test.peers,test.peerSequence,rank,rows*640,test.peer_pace,0,0,test.peer_weight,test.peer_tiles,shared);break
     switch(test.peer_style){DIRECT22(0);DIRECT22(1);DIRECT22(2);DIRECT22(3);}
     #undef DIRECT22
 }
}
template<int K>inline int fire(const Vec*x,const Vec*s,Vec*y,Region*h,unsigned*q,int r,
     int bytes,cudaStream_t st,Plan p,WarmList a,int mode,int blocks,const int*active,
     ReadBook18 history,Control test){
 int n=bytes/10240,t=n==4?4:0;
 const int cover=std::max(std::max(t,p.send),test.peer_tiles);
 #define RUN22(V) batch<K,V><<<cover+blocks,256,0,st>>>(x,s,y,h,q,r,n,p.send,p.tuning,p.recv,a,mode,active,history,test,cover)
 if(p.algorithm==44){RUN22(4);}else if(p.algorithm==41){RUN22(1);}else return -3;
 #undef RUN22
 return int(cudaPeekAtLastError());
}
}
extern "C" int measured22(const Vec*x,const Vec*s,Vec*y,Region*h,unsigned*q,int r,
       int bytes,cudaStream_t st,Plan p,int k,const WarmList*a,int mode,int blocks,const int*active,
       const ReadBook18* history,const combo22::Control* c){
 if(!x||!y||!h||!q||!c||!c->enabled||!c->host||!c->epoch||!active||!a)return -90;
 if(bytes<40960||bytes>81920||bytes%10240||p.nr!=8||p.nw||p.send<2||p.send>12||r<0||r>=8||
   p.tuning<1||p.tuning>2||p.threads!=256||p.recv<1||p.recv>9000||blocks>1024||blocks<0)return -91;
 if(blocks>0&&(mode<1||mode>7||!admissible(*a)))return -92;
 if(c->peerSequence){
    if(c->peer_tiles<1||c->peer_tiles>16||c->peer_weight<1||c->peer_weight>2||c->peer_style<0||c->peer_style>3)return -93;
    for(int j=0;j<8;j++)if(!c->peers.p[j])return -94;
 }
 if(k==6&&s)return combo22::fire<6>(x,s,y,h,q,r,bytes,st,p,*a,mode,blocks,active,ReadBook18{},*c);
 if(k==0&&!s){
   if(history&&!valid18(*history))return -95;
   return combo22::fire<0>(x,s,y,h,q,r,bytes,st,p,*a,mode,blocks,active,history?*history:ReadBook18{},*c);
 }
 return -96;
}
extern "C" int room22(){return sizeof(Region);}
extern "C" int window22(){return sizeof(combo22::Control);}

