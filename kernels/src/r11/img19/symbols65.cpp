// Deterministic stdin/stdout filter for a bounded, authenticated packet.
// No files, network or per-request logs. Compare originals before emitting.
#include "png65.h"
#include <iostream>
#include <string>
#include <sys/resource.h>
#include <unistd.h>
#ifdef DECODE_ONLY_65
extern "C" {
unsigned long long ZSTD_getFrameContentSize(const void*,std::size_t);
std::size_t ZSTD_findFrameCompressedSize(const void*,std::size_t);
std::size_t ZSTD_decompress(void*,std::size_t,const void*,std::size_t);
}
#else
#include <zstd.h>
#endif
namespace keep65 {
Tape readAll(){
    Tape buf;
    char block[65536];
    while(std::cin.read(block,sizeof(block))||std::cin.gcount()){
        const auto n=std::cin.gcount();require(n>0&&buf.size()+n<=MaxWire);
        buf.insert(buf.end(),block,block+n);
    }
    require(std::cin.eof()&&buf.size()>40);return buf;
}
Tape expand(Slice packet){
    I original=packet.u32();require(original>=40&&original<=MaxWire);
    auto n=ZSTD_getFrameContentSize(packet.p,packet.n);
    require(n>=40&&n<=MaxRaw&&n<=I(original)*8u+65536u);
    require(ZSTD_findFrameCompressedSize(packet.p,packet.n)==packet.n);
    Tape canon(n);
    require(ZSTD_decompress(canon.data(),n,packet.p,packet.n)==n);
    I count=0;
    return transform<false>(Slice(canon),original,count);
}
#ifndef DECODE_ONLY_65
Tape compact(const Tape&data,int level){
    I hits=0,reverse=0;
    Tape symbols=transform<true>(Slice(data),std::min(MaxRaw,I(data.size())*8u+65536u),hits);
    // Exact byte comparison also checks the Adler, CRCs, headers and empty blocks.
    require(transform<false>(Slice(symbols),data.size(),reverse)==data&&hits==reverse);
    const size_t limit=std::min<size_t>(MaxWire-5,ZSTD_compressBound(symbols.size()));
    Tape packed;packed.reserve(limit+4);put32(packed,data.size());packed.resize(limit+4);
    auto size=ZSTD_compress(packed.data()+4,limit,symbols.data(),symbols.size(),level);
    require(!ZSTD_isError(size)&&size+12<data.size());
    packed.resize(size+4);
    return packed;
}
#endif
}
int main(int argc,char**argv){
    if(argc!=2)return 1;
    using namespace keep65;
    struct rlimit rc{0,0}; if(setrlimit(RLIMIT_CORE,&rc)!=0)return 2;
    try{
        std::ios::sync_with_stdio(false);
        const std::string action=argv[1];
        Tape output;
        auto input=readAll();
        if(action=="expand")output=expand(Slice(input));
#ifndef DECODE_ONLY_65
        else if(action=="pack")output=compact(input,6);
        else if(action=="quick")output=compact(input,2);
        else if(action=="deep")output=compact(input,10);
#endif
        else return 3;
        std::cout.write(reinterpret_cast<const char*>(output.data()),output.size());
        return std::cout.good()?0:4;
    }catch(const Invalid&){return 5;}catch(...){return 6;}
}
