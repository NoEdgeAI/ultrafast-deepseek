// Validate the exact ReLU mapping at every integer dot admitted by the prior
// 128 x [-127,127] product guard. Include exponent extremes and signed zeros.
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <algorithm>
static inline float fp(unsigned z){float q;std::memcpy(&q,&z,4);return q;}
static inline unsigned bits(float q){unsigned z;std::memcpy(&z,&q,4);return z;}
int main(){
    const int bound=128*127*127;
    long long checked=0;
    for(int d=-bound;d<=bound;d++){
        float classic=float(std::max(0,d));
        float y=std::max(0.f,std::min(1.f,fp(unsigned(d)+0x3f800000u)-1.f));
        assert(bits(y*8388608.f)==bits(classic));
        assert(bits(fp(0x4b000000u+unsigned(std::max(0,d)))-8388608.f)==bits(classic));
        for(int e:{-54,-53,-33,-19,-3,0,8,22,41,42,43,44}){
            unsigned mant=(unsigned(d)*1664525u+unsigned(e)*1013904223u)&0x7fffffu;
            float w=fp(unsigned(127+e)<<23|mant|(unsigned(d)&0x80000000u));
            float fresh=w*8388608.f,b=fp(0x3e800000u|mant);
            assert(bits(classic*w)==bits(y*fresh));
            assert(bits(std::fma(classic,w,b))==bits(std::fma(y,fresh,b)));
            checked+=2;
        }
        assert(bits(classic*-0.f)==bits(y*-0.f));
        checked+=3;
    }
    printf("integer range %d evaluations %lld\n",bound,checked);
}
