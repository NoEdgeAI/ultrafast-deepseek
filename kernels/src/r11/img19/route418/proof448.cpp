#include "count448.h"
#include <cassert>
#include <cstdio>
#include <random>
#include <array>
#include <algorithm>
#include <numeric>
#include <cstdint>
using namespace row448;
int main(){
    std::mt19937 gen(412427);
    std::uint64_t cases=0,tasks=0,rows=0,states=0;
    for(int m=4;m<=8;m++){
        const unsigned all=set(m);
        assert(!(all&0xeeeeeeeeu));
        for(int row=0;row<m;row++){
            for(int j=0;j<6;j++)assert(indicator(6*row+j,m)==(1u<<(4*row)));
            for(int i=-4;i<0;i++)assert(!indicator(i,m));
            assert(!indicator(6*m,m));
        }
        assert(invalid(7u,1u,m) && invalid(2,0,m));
        // Exhaust every legal count vector and check every single bump.
        int power=1;
        for(int i=0;i<m;i++)power*=7;
        for(int i=0;i<power;i++){
            unsigned sum=0;int k=i;
            for(int r=0;r<m;r++){sum|=unsigned(k%7)<<(r*4);k/=7;}
            for(int r=0;r<m;r++){
                unsigned bit=1u<<(4*r),v=(sum>>(4*r))&15u;
                assert(invalid(sum+bit,bit,m)==(v==6u));
                assert(finished(sum+bit,bit)==(v==5u?bit:0u));
                states++;
            }
        }
        // A slot can complete multiple rows. Vary the arrival order per column.
        for(int n=6;n<=m*6;n++)for(int rep=0;rep<300;rep++){
            std::array<unsigned,48> flags{};
            std::array<int,48> slots{},order{};
            std::iota(slots.begin(),slots.end(),0);
            std::iota(order.begin(),order.end(),0);
            std::shuffle(slots.begin(),slots.begin()+n,gen);
            for(int i=0;i<6*m;i++){
                int s=slots[i%n];
                unsigned bit=indicator(i,m);
                assert(!(flags[s]&bit));
                flags[s]|=bit;
            }
            for(int col=0;col<40;col++){
                std::shuffle(order.begin(),order.begin()+n,gen);
                unsigned sum=0,done=0;int events=0;
                for(int i=0;i<n;i++){
                    unsigned change=flags[order[i]];
                    sum+=change;
                    assert(!invalid(sum,change,m));
                    unsigned ready=finished(sum,change);
                    assert(!(ready&done));
                    done|=ready;
                    if(ready)events++;
                    assert((sum==all*6)==(i==n-1));
                    assert((done==all)==(i==n-1));
                    ++tasks;
                }
                assert(events<=m && done==all);
                rows+=m;cases++;
            }
        }
    }
    std::printf("%llu %llu %llu %llu\n",(unsigned long long)states,(unsigned long long)cases,(unsigned long long)tasks,(unsigned long long)rows);
}
