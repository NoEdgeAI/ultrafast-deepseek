#include "packet431.h"
#include <cassert>
#include <cstdio>
#include <random>
using U=form431::U;
U basic(U raw,U tag,bool&bad){
    U saved=tag;bad=false;
    for(int j=0;j<4;j++){
        unsigned v=(raw>>(j*16))&65535u, e=(v>>7)&255u;
        unsigned exp=e?e-96u:63u;bad|=e==159||exp>63u;
        saved|=U((v&127u)|((v&0x8000u)>>2)|((exp&63u)<<7))<<(14*j);
    }
    return saved;
}
int main(){
    std::mt19937_64 r(926157);
    long total=0,fast=0,even=0,escape=0,extra=0;
    for(unsigned generation: {1u,2u,3u,32u,126u,127u,128u,254u,255u,329u,4096u,4278190079u}) {
        unsigned id=(generation-1)%127+1;U tag=U(id)<<56;
        for(int place=0;place<4;place++) {
            for(U x=0;x<=65535;++x){
                U word=0;bool safe=true;
                for(int j=0;j<4;j++){
                    U z=(j==place?x:((96+r()%63)<<7|(r()&0x807f)));
                    unsigned e=(z>>7)&255u;
                    safe&=e>=96&&e<=158;
                    word|=z<<(j*16);
                }
                unsigned invalid=0;bool bad=false;
                U current=basic(word,tag,bad),a=form431::encode(word,tag,invalid);
                assert(safe==(invalid==0));
                if(safe){assert(current==a);++fast;}
                U sent=safe?a:current;
                if(bad){
                    sent=tag|(U(1)<<63)|(word&0x00ffffffffffffffull);
                    U side=(U(generation)<<8)|(word>>56);
                    assert((side>>8)==generation);
                    assert((side<<56|(sent&0x00ffffffffffffffull))==word);
                    ++escape;
                }else{
                    assert(word==form431::decode(sent));++even;
                }
                assert(((sent>>56)&127)==id);
                total++;
            }
        }
    }
    for(int i=0;i<5000000;i++){
        U word=r();U id=U(r()%127+1)<<56;
        bool fail;U conventional=basic(word,id,fail);
        unsigned invalid=0;U y=form431::encode(word,id,invalid);
        if(!invalid)assert(!fail && conventional==y);
        if(!fail)assert(form431::decode(conventional)==word);
        // Simultaneous reserved exponent codes anywhere in a 4-value word.
        U plain=(r()&0x807f807f807f807full);
        conventional=basic(plain,id,fail);
        assert(!fail && form431::decode(conventional)==plain);extra+=2;
    }
    printf("exhaustive %ld main %ld regular %ld escape %ld other %ld\n",total,fast,even,escape,extra);
}
