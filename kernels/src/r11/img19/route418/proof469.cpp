#include "read469.h"
#include <algorithm>
#include <vector>
#include <set>
#include <cstdint>
#include <cassert>
#include <cstdio>
#include <array>
#include <limits>
#include <random>
using namespace opt469;
int main(){
    std::mt19937 gen(117469);
    std::uint64_t visited=0,tested=0,skipped=0;
    for(int blocks:{32,48})for(int id=1;id<=36;id++){
        const auto p=plan(id);
        assert(p.total>=8&&p.total<=16 && unsigned(p.method)<4);
        assert(p.up_end>=5&&p.up_end<=p.total&&p.down_end>=5&&p.down_end<=p.total);
        unsigned stride=p.method?32u:16u;
        std::set<int> scheduled[4];
        for(int late=0;late<=1;late++){
            for(int group=0;group<3;group++){
                auto q=get(p,late,group);
                assert(0<=q.start&&q.start<=q.end&&q.end<=p.total);
                int ix=group==2&&q.stride==25600?3:group;
                for(int n=q.start;n<q.end;n++)assert(scheduled[ix].insert(n).second);
                for(int k=0;k<q.span;k+=stride){
                    int pos=position(p,group,k);
                    assert(pos>=0&&pos+int(stride)<=q.stride&&pos%int(stride)==0);
                    if(group==0&&p.small)assert(pos%5120<4608);
                    if(group==1)assert(pos<737280);
                    ++tested;
                }
            }
        }
        for(int g=0;g<4;g++){
            for(int k=0;k<16;k++)assert(bool(scheduled[g].count(k))==(k>=(g>=2?0:5)&&k<p.total));
        }
        std::array<int,16> ids{};
        for(int r=0;r<12;r++){
            for(int i=0;i<16;i++)ids[i]=r==0?383:r==1?-1:r==2?0:r==3?384:r==4?std::numeric_limits<int>::min():int(gen()%602)-75;
            for(int late=0;late<=1;late++){
                std::array<int,3> groups=p.front?std::array<int,3>{2,0,1}:std::array<int,3>{0,1,2};
                unsigned step=blocks*256*stride;
                std::uint64_t expected=0,observed=0;
                for(int g:groups){
                    auto q=get(p,late,g);
                    for(int i=q.start;i<q.end;i++)
                        if(unsigned(ids[i])<384u)expected+=q.span/stride;
                }
                for(int t=0;t<blocks*256;t++){
                    int pos=t*stride;
                    for(int group:groups){
                        auto q=get(p,late,group);
                        for(int k=q.start;k<q.end;k++){
                            assert(k>=0&&k<16);
                            if(unsigned(ids[k])<384u){
                                while(pos<q.span){
                                    int off=position(p,group,pos);
                                    unsigned end=unsigned(ids[k])*unsigned(q.stride)+unsigned(off)+stride;
                                    assert(pos>=0&&off>=0&&end<=384u*unsigned(q.stride));
                                    pos+=step;observed++;
                                }
                            }else if(pos<q.span){
                                pos+=((q.span-pos+step-1)/step)*step;
                                skipped++;
                            }
                            pos-=q.span;assert(pos>=0&&unsigned(pos)<step);
                        }
                    }
                }
                assert(expected==observed);visited+=observed;
            }
        }
    }
    printf("%llu %llu %llu\n",(unsigned long long)tested,(unsigned long long)visited,(unsigned long long)skipped);
}
