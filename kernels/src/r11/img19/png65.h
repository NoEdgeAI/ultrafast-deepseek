// Only keep the original bytes of the envelope and compressed symbol
// identities. Not a renderer, PNG decoder or an image conversion.
#pragma once
#include "symbols65.h"
namespace keep65 {
inline bool png(Slice x){
    const B sig[]={137,80,78,71,13,10,26,10};
    return x.n>=8&&!std::memcmp(x.p,sig,8);
}
template<bool Read> void split65(Slice x,Tape&dst,Tape&side,I expected){
    require(png(x)&&expected<=MaxItem&&expected>=2048);
    x.take(8).write(dst);
    bool start=false,finish=false;
    Slice token(side);I chunks=0;
    while(x.n){
        require(++chunks<=8192&&!finish);
        const B*before=x.p;
        const I n=x.u32(),tag=x.u32();
        require(n<=expected&&(chunks!=1||(tag==0x49484452u&&n==13)));
        Slice(before,8).write(dst);
        if(tag==0x49444154u){
            start=true;
            if constexpr(Read)x.take(n).write(side);
            else token.take(n).write(dst);
        }else x.take(n).write(dst);
        x.take(4).write(dst);
        require(dst.size()<=expected);
        finish=tag==0x49454e44u&&n==0;
    }
    require(start&&finish);
    if constexpr(Read)require(dst.size()+side.size()==expected);
    else require(dst.size()==expected&&!token.n);
}
inline Tape decodePng(Slice rep,I remaining){
    I sz=rep.u32();I skeleton=rep.u32();require(sz<=remaining&&sz<=MaxItem&&skeleton>=20&&skeleton<sz);
    auto metadata=rep.take(skeleton);require(png(metadata));
    require(rep.n>0&&rep.n<=MaxCanonical);
    auto content=fromTokens(rep,sz-skeleton);
    Tape result;result.reserve(sz);
    split65<false>(metadata,result,content,sz);
    return result;
}
#ifndef DECODE_ONLY_65
inline Tape encodePng(Slice original){
    Tape skeleton,content;
    split65<true>(original,skeleton,content,original.n);
    auto body=toTokens(Slice(content));Tape rep;rep.reserve(skeleton.size()+body.size()+8u);
    put32(rep,original.n);put32(rep,skeleton.size());
    Slice(skeleton).write(rep);Slice(body).write(rep);
    return rep;
}
#endif
inline void segment(Tape&out,I k,Slice prefix,Slice data,I limit){
    require(k<=6&&data.n&&out.size()+5u+prefix.n+data.n<=limit);
    out.push_back(B(k));put32(out,prefix.n+data.n);
    prefix.write(out);data.write(out);
}
template<bool Pack> Tape transform(Slice data,I limit,I&count){
    require(data.n>=40&&data.n<=(Pack?MaxWire:MaxRaw)&&std::memcmp(data.p,"MM01",4)==0);
    require(limit>=40&&limit<=(Pack?MaxRaw:MaxWire));
    Tape res;res.reserve(std::min(data.n,limit));
    data.take(40).write(res);
    count=0;I pieces=0;I images=0;
    while(data.n){
        require(++pieces<=1100);
        I k=data.byte();I len=data.u32();
        require(k<=(Pack?5:6)&&len);
        Slice src=data.take(len);
        if(k==5||k==6){
            require(++images<=384&&len>15);
            I n=src.p[0];
            require(n>=14&&n<=32&&n+1<len);
            auto prefix=src.take(n+1);
            if constexpr(!Pack){
                if(k==6){
                    require(res.size()+5+prefix.n<limit);
                    Tape pic=decodePng(src,limit-I(res.size()+5+prefix.n));
                    segment(res,5,prefix,Slice(pic),limit);count++;continue;
                }
            }
#ifndef DECODE_ONLY_65
            if constexpr(Pack){
                if(src.n>=2048&&src.n<=MaxItem&&png(src)){
                    try{
                        Tape pic=encodePng(src);
                        if(res.size()+5+prefix.n+pic.size()+data.n<=limit){
                            segment(res,6,prefix,Slice(pic),limit);count++;continue;
                        }
                    }catch(const Invalid&){}
                }
            }
#endif
            segment(res,5,prefix,src,limit);
        }else segment(res,k,Slice(nullptr,0),src,limit);
    }
    require(count>0&&count<=384);
    if constexpr(!Pack)require(res.size()==limit);
    return res;
}
} // namespace keep65
