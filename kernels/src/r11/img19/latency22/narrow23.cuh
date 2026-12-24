#pragma once
#include "combined.cuh"
// Only for the separately measured two and three row verification graphs.
// Every layout is constant over the lifetime of its own buffers and graph.
namespace narrow23 {
struct Plan23 { int policy,tiles,weight,pace,enter,exit,depth; };
template<int K>
__global__ void step(const Vec*x,const Vec*shared,Vec*y,Region*h,unsigned*seq,
           int rank,int m,WarmList table,int mode,const int*enable,ReadBook18 history,Plan23 a){
 int i=blockIdx.x;
 if(i>=a.tiles){
    if(!enable||!((*enable)&(K==6?2:1)))return;
    int pos=i-a.tiles,total=gridDim.x-a.tiles;
    if constexpr(K==0){
       if(a.depth&&history.enabled&&*history.enabled&&((*enable)&4)){
          history.count=min(history.count,a.depth);
          history.down=min(history.down,history.count);
          history_read(table,pos,total,history);
          return;
       }
    }
    if(!a.depth&&K==6){table.count=1;table.unused=0;}
    warm16(table,mode,pos,total,((*enable)&4)!=0);return;
 }
 if(!a.policy){
    joint::plain22<8,4,K>(x,shared,y,h,seq,rank,m*640,a.tiles,a.weight,a.pace);
 }else{
    ticket22::pass<8,0,K>((const U*)x,(U*)y,h,seq,rank,m*1280,a.pace,a.enter,a.exit,a.weight,a.tiles,(const U*)shared);
 }
}
}
extern "C" int narrow_step23(const Vec*x,const Vec*s,Vec*y,Region*h,unsigned*q,int rank,
      int bytes,cudaStream_t st,int k,const WarmList*tbl,int mode,int blocks,const int*flag,
      const ReadBook18*book,const narrow23::Plan23*recipe){
 if(!recipe||!x||!y||!h||!q||!tbl||!flag||rank<0||rank>=8||!(bytes==20480||bytes==30720||bytes==40960))return -201;
 auto rule=*recipe;
 if((rule.policy!=0&&rule.policy!=1)||rule.tiles<2||rule.tiles>8||rule.weight<1||rule.weight>2||
       rule.pace<0||rule.pace>8192||rule.enter<0||rule.enter>4000||rule.exit<0||rule.exit>4000||rule.depth<0||rule.depth>4)return -202;
 if(blocks<0||blocks>256||mode<1||mode>7||(blocks>0&&!admissible(*tbl))||(book&&!valid18(*book)))return -203;
 if(k==6&&s)narrow23::step<6><<<rule.tiles+blocks,256,0,st>>>(x,s,y,h,q,rank,bytes/10240,*tbl,mode,flag,ReadBook18{},rule);
 else if(!k&&!s)narrow23::step<0><<<rule.tiles+blocks,256,0,st>>>(x,s,y,h,q,rank,bytes/10240,*tbl,mode,flag,book?*book:ReadBook18{},rule);
 else return -204;
 return int(cudaPeekAtLastError());
}
extern "C" int nr_room23(){return sizeof(Region);}

