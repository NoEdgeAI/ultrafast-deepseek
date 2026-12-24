// Bounded activity timeline. Never collects values, tokens, memory addresses or stack traces.
// CUDA activity timestamps only. No performance-counter access is required.
#include <cuda_runtime.h>
#include <cupti.h>
#include <algorithm>
#include <atomic>
#include <mutex>
#include <vector>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cstdlib>
using u64=uint64_t;
namespace {
struct Entry{u64 t0,t1;uint32_t bytes,cat;};
std::vector<Entry> events;
std::mutex lock;
std::atomic<bool> active{false};
std::atomic<u64> lost{0};
bool hooked=false;
enum Key:unsigned {Mark=0,ToDevice,ToHost,Wire,MoE,MHC,K32,Attn,Index,Copy,Set,Other,Last};
const char* label[]={"id","h2d","d2h","link","moe","mhc","mx8","attn","index","copy","set","other"};
unsigned cat(const char* s){
 if(!s)return Other;
 if(strstr(s,"p102_wall_marker"))return Mark;
 if(strstr(s,"handshake")||strstr(s,"tiny_ag")||strstr(s,"5fence")||strstr(s,"exchange")||strstr(s,"ncclDevKernel")||strstr(s,"fused_ar")||strstr(s,"twoshot"))return Wire;
 if(strstr(s,"Marlin")||strstr(s,"marlin")||strstr(s,"moe_")||strstr(s,"_moe"))return MoE;
 if(strstr(s,"mhc_")||strstr(s,"prenorm_project"))return MHC;
 if(strstr(s,"indexer")||strstr(s,"index_")||strstr(s,"topk")||strstr(s,"ksort")||strstr(s,"p102_scores"))return Index;
 if(strstr(s,"mxfp8")||strstr(s,"mx89")||strstr(s,"project_k32")||strcmp(s,"project")==0)return K32;
 if(strstr(s,"prefill_kernel")||strstr(s,"mixed_sparse_")||strstr(s,"sparse_attn")||strstr(s,"attention"))return Attn;
 return Other;
}
void CUPTIAPI req(uint8_t**buf, size_t*size,size_t*limit){
 *size=2*1024*1024;*limit=0;*buf=(uint8_t*)malloc(*size);
 if(!*buf)*size=0;
}
void CUPTIAPI ready(CUcontext context,uint32_t stream,uint8_t*buf,size_t size,size_t valid){
 if(!active.load()||!buf||!valid){free(buf);return;}
 std::vector<Entry> tmp;
 tmp.reserve(valid/96);
 CUpti_Activity*item=nullptr;
 CUptiResult ret;
 while((ret=cuptiActivityGetNextRecord(buf,valid,&item))==CUPTI_SUCCESS){
   if(item->kind==CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL||item->kind==CUPTI_ACTIVITY_KIND_KERNEL){
     const auto*x=(CUpti_ActivityKernel9*)item;
     unsigned k=cat(x->name);
     tmp.push_back({x->start,x->end,k==Mark?unsigned(x->gridX-1):0U,k});
   }else if(item->kind==CUPTI_ACTIVITY_KIND_MEMCPY){
     const auto*x=(CUpti_ActivityMemcpy6*)item;
     unsigned k=x->copyKind==CUPTI_ACTIVITY_MEMCPY_KIND_HTOD?ToDevice:x->copyKind==CUPTI_ACTIVITY_MEMCPY_KIND_DTOH?ToHost:Copy;
     tmp.push_back({x->start,x->end,(uint32_t)x->bytes,k});
   }else if(item->kind==CUPTI_ACTIVITY_KIND_MEMSET){
     const auto*x=(CUpti_ActivityMemset4*)item;
     tmp.push_back({x->start,x->end,(uint32_t)x->bytes,Set});
   }
 }
 if(ret!=CUPTI_ERROR_MAX_LIMIT_REACHED){fprintf(stderr,"cupti activity read error=%d\n",(int)ret);lost++;}
 size_t n=0;
 if(cuptiActivityGetNumDroppedRecords(context,stream,&n)==CUPTI_SUCCESS)lost+=n;
 {
    std::lock_guard<std::mutex> guard(lock);
    if(events.size()+tmp.size()<=8000000)events.insert(events.end(),tmp.begin(),tmp.end());
    else lost+=tmp.size();
 }
 free(buf);
}
auto kinds={CUPTI_ACTIVITY_KIND_MEMCPY,CUPTI_ACTIVITY_KIND_MEMSET,CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL};
__global__ void p102_wall_marker(){asm volatile("" ::: "memory");}
struct Move{u64 at;int field,delta;};
void dump(FILE* f){
 std::sort(events.begin(),events.end(),[](auto&a,auto&b){return a.t0<b.t0;});
 std::vector<Entry> markers;
 for(auto e:events)if(e.cat==Mark)markers.push_back(e);
 fprintf(f,"{\"count\":%lu,\"markers\":%lu,\"lost\":%lu}\n",events.size(),markers.size(),lost.load());
 size_t j=0;
 std::vector<Move> actions;
 for(size_t i=0;i+1<markers.size();i++){
    auto m=markers[i],l=markers[i+1];
    u64 a=m.t0,b=l.t0;
    if(a>=b)continue;
    actions.clear();
    u64 dur[Last]={},h=0,d=0,hand=0,rows=0;
    while(j<events.size()&&events[j].t1<=a)j++;
    for(size_t k=j;k<events.size()&&events[k].t0<b;k++){
      auto&e=events[k];
      if(e.cat==Mark||e.t1<=a||e.t0>=e.t1)continue;
      u64 x=std::max(a,e.t0),y=std::min(b,e.t1);
      unsigned tag=e.cat;
      dur[tag]+=y-x;
      if(e.t0>=a){
        if(tag==ToDevice)h+=e.bytes;
        if(tag==ToHost)d+=e.bytes;
        if(tag==Wire)hand++;
        rows++;
      }
      int wire=tag<=Wire?0:1;
      actions.push_back({x,wire,1});
      actions.push_back({y,wire,-1});
    }
    std::sort(actions.begin(),actions.end(),[](auto&a,auto&b){return a.at<b.at;});
    u64 lengths[4]={},cur=a;
    int counts[2]={};
    for(auto q:actions){
        lengths[(counts[0]>0)+2*(counts[1]>0)]+=q.at-cur;
        counts[q.field]+=q.delta;
        cur=q.at;
    }
    lengths[0]+=b-cur;
    fprintf(f,"{\"id\":%u,\"next\":%u,\"ms\":%.6f,\"idle\":%.6f,\"wireOnly\":%.6f,\"computeOnly\":%.6f,\"overlap\":%.6f,\"H2D\":%lu,\"D2H\":%lu,\"syncs\":%lu,\"records\":%lu",
      m.bytes,l.bytes,(b-a)*1.e-6,lengths[0]*1.e-6,lengths[1]*1.e-6,lengths[2]*1.e-6,lengths[3]*1.e-6,h,d,hand,rows);
    for(int c=1;c<Last;c++)fprintf(f,",\"%s\":%.6f",label[c],dur[c]*1.e-6);
    fprintf(f,"}\n");
 }
}
}
extern "C" int time_on(){
 if(active.load())return -1;
 if(!hooked){
   auto r=cuptiActivityRegisterCallbacks(req,ready);
   if(r!=CUPTI_SUCCESS)return r;
   hooked=true;
 }
 events.clear();events.reserve(2000000);
 lost=0;
 for(auto k:kinds){
    auto err=cuptiActivityEnable(k);
    if(err!=CUPTI_SUCCESS){
       for(auto t:kinds){if(t==k)break;cuptiActivityDisable(t);}
       return (int)err;
    }
 }
 active=true;
 return 0;
}
extern "C" int time_mark(unsigned id,cudaStream_t stream){
 if(!active.load()||id>=1024)return -1;
 p102_wall_marker<<<id+1,1,0,stream>>>();
 return int(cudaPeekAtLastError());
}
extern "C" int time_off(const char* name){
 if(!active.load())return -1;
 int res=0;
 for(auto k:kinds){auto r=cuptiActivityDisable(k);if(r!=CUPTI_SUCCESS)res=r;}
 auto st=cuptiActivityFlushAll(1);
 if(st!=CUPTI_SUCCESS)res=st;
 active=false;
 std::lock_guard<std::mutex> guard(lock);
 FILE*f=fopen(name,"wx");
 if(!f)return -2;
 dump(f);fclose(f);
 std::vector<Entry>().swap(events);
 return res;
}
