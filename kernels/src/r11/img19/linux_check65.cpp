// Generated buffers only, independent of any document, photo or service.
#include "png65.h"
#include <iostream>
#include <random>
extern "C" {
int compress2(unsigned char*,unsigned long*,const unsigned char*,unsigned long,int);
unsigned long compressBound(unsigned long);
}
using namespace keep65;
int main(){
    std::mt19937 rng(90183868u);
    I checks=0,skipped=0,cut=0;
    std::uint64_t bytes=0;
    for(I i=0;i<14000;i++){
        auto n=i<512?i:rng()%50000;
        Tape plain(n);
        const int alpha=1+(rng()%255);
        for(I j=0;j<n;j++)plain[j]=j>1000&&((i%5==0)||rng()%10==0)?plain[j-(1+rng()%920)]:B(rng()%alpha);
        unsigned long size=compressBound(n)+1024;
        Tape stream(size);
        require(compress2(stream.data(),&size,plain.data(),n,i%10)==0);
        stream.resize(size);
        bytes+=stream.size();
        Tape shifted;
        try{
            shifted=toTokens(Slice(stream));
        }catch(const Invalid&){skipped++;continue;}
        Tape orig=fromTokens(Slice(shifted),stream.size());
        require(orig==stream);checks++;
        // A truncated representation must not produce any output.
        auto piece=Slice(shifted);
        try{
            fromTokens(piece.take(rng()%shifted.size()),stream.size());
            return 5;
        }catch(const Invalid&){cut++;}
    }
    if(checks<13900||cut!=checks||checks+skipped!=14000)return 7;
    std::cout<<"{\"exact\":"<<checks<<",\"bytes\":"<<bytes<<",\"truncated\":"<<cut<<",\"skip\":"<<skipped<<"}\n";
}
