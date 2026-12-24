// A reversible symbol transform of the compressed IDAT byte stream.
// Preserve the exact dynamic tables and padding, do not expand LZ matches
// into an image. Only two tiny alphabets are in use per block.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>
namespace keep65 {
using I=std::uint32_t;
using B=std::uint8_t;
using Tape=std::vector<B>;
constexpr I Mi=1024u*1024u, MaxWire=96*Mi, MaxRaw=192*Mi, MaxItem=8*Mi, MaxCanonical=48*Mi;
struct Invalid{};
inline void require(bool b){if(!b)throw Invalid{};}
inline I mask(I n){return (1u<<n)-1;}
inline void put32(Tape&b,I v){for(int i=24;i>=0;i-=8)b.push_back(B(v>>i));}
struct Slice{
    const B*p; I n;
    Slice(const B*x,I count):p(x),n(count){}
    explicit Slice(const Tape&v):Slice(v.data(),I(v.size())){}
    Slice take(I len){
        require(len<=n);auto z=Slice(p,len);p+=len;n-=len;return z;
    }
    I byte(){require(n);--n;return *p++;}
    I u16(){I q=byte();return q|(byte()<<8);}
    I u32(){auto b=take(4).p;return (I(b[0])<<24)|(I(b[1])<<16)|(I(b[2])<<8)|b[3];}
    void write(Tape&t)const{if(n)t.insert(t.end(),p,p+n);}
};
struct Input{
    const B*p; I size,at=0;
    Input(const B*v,I bits):p(v),size(bits){require(bits<=8*MaxItem);}
    I peek()const{
        const I left=size-at,offset=at>>3,shift=at&7;
        require(left>0);
        I v=p[offset];
        if(left+shift>8)v|=I(p[offset+1])<<8;
        if(left+shift>16)v|=I(p[offset+2])<<16;
        return v>>shift;
    }
    I get(I k){if(!k)return 0;require(k<=16&&size-at>=k);I v=peek()&mask(k);at+=k;return v;}
    void copyTo(Tape&dst,I first,I bits)const{
        require(first<=size&&bits<=size-first);
        Input src=*this;src.at=first;
        while(bits){I k=std::min<I>(8,bits);dst.push_back(B(src.get(k)));bits-=k;}
    }
};
struct Output{
    Tape out; I pos=0,limit;
    explicit Output(I n):out(n+3,0),limit(8*n){require(n<=MaxItem);}
    void emit(I value,I bits){
        require(bits<=16&&bits<=limit-pos&&value<=mask(bits));
        I index=pos>>3,shift=pos&7,w=value<<shift;
        out[index]|=B(w);out[index+1]|=B(w>>8);out[index+2]|=B(w>>16);
        pos+=bits;
    }
    void copy(Slice src,I bits){
        require((bits+7)/8==src.n);
        while(bits){I n=std::min<I>(bits,8);emit(src.byte(),n);bits-=n;}
    }
};
struct Tree{
    // Entry = symbol << 4 | number of bits.
    std::array<std::uint16_t,1u<<15> fast;
    std::array<std::uint16_t,288> codes;
    std::array<B,288> lengths;
    I n=0,depth=0;
    template<bool Decode> void build(const B* lens,I count){
        require(count>0&&count<=288);
        n=count;depth=0;
        I widths[16]={},next[16]={};
        for(I j=0;j<n;++j){
            const I len=lens[j];require(len<=15);
            lengths[j]=B(len);if(len){++widths[len];depth=std::max(depth,len);}
        }
        // A valid block may use a single degenerate code or no distances.
        I value=0;
        for(I i=1;i<=depth;++i){
            value<<=1;next[i]=value;value+=widths[i];require(value<=1u<<i);
        }
        if constexpr(Decode)std::fill_n(fast.data(),1u<<depth,0);
        for(I j=0;j<n;++j){
            I len=lengths[j];if(!len)continue;
            I a=next[len]++,rev=0;
            for(I q=0;q<len;q++){rev=(rev<<1)|(a&1u);a>>=1;}
            codes[j]=std::uint16_t(rev);
            if constexpr(Decode)for(I q=rev;q<(1u<<depth);q+=1u<<len)fast[q]=std::uint16_t((j<<4)|len);
        }
    }
    I read(Input&x)const{
        const I word=fast[x.peek()&mask(depth)];
        const I width=word&15;
        require(width>0&&width<=x.size-x.at);x.at+=width;
        return word>>4;
    }
    void put(Output&x,I v)const{require(v<n&&lengths[v]);x.emit(codes[v],lengths[v]);}
};
struct Block {
    Tree lit,dist,header;
    bool last=false,stored=false;
    template<bool Decode> void open(Input&in){
        last=in.get(1)!=0;
        I type=in.get(2);
        stored=type==0; if(stored)return;
        require(type==1||type==2);
        B lens[320]={};
        if(type==1){
            for(I i=0;i<288;i++)lens[i]=i<144?8:i<256?9:i<280?7:8;
            std::fill(lens+288,lens+320,5);
            lit.build<Decode>(lens,288);dist.build<Decode>(lens+288,32);return;
        }
        I n1=257+in.get(5);I n2=1+in.get(5);I h=4+in.get(4);
        require(n1<=286&&n2<=32);
        constexpr I order[]={16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15};
        B code[19]={};
        for(I i=0;i<h;i++)code[order[i]]=B(in.get(3));
        header.build<true>(code,19);
        I k=0;
        while(k<n1+n2){
            const I tag=header.read(in);
            if(tag<=15){lens[k++]=B(tag);continue;}
            require(tag!=16||k>0);
            const B value=tag==16?lens[k-1]:0;
            const I add=tag==16?in.get(2)+3:tag==17?in.get(3)+3:in.get(7)+11;
            require(add<=n1+n2-k);std::fill_n(lens+k,add,value);k+=add;
        }
        require(lens[256]);lit.build<Decode>(lens,n1);dist.build<Decode>(lens+n1,n2);
    }
};
inline I lengthBits(I literal){return literal<265||literal==285?0:1+((literal-265)>>2);}
inline I distanceBits(I symbol){return symbol<4?0:(symbol>>1)-1;}
inline Tape fromTokens(Slice in,I target){
    require(7<=target&&target<=MaxItem);
    auto head=in.take(2);
    Output bits(target-6);Block block;
    I blocks=0;
    for(;;){
        require(++blocks<=8192);
        const I width=in.u16();
        require(width>=3&&width<6000);
        const auto encoded=in.take((width+7)/8);
        Input src(encoded.p,width);
        block.open<false>(src);
        if(block.stored){
            require(width<=10&&((bits.pos+width)&7u)==0);
            bits.copy(encoded,width);
            I len=in.u16(),check=in.u16();require(check==(len^65535u));
            bits.emit(len,16);bits.emit(check,16);
            bits.copy(in.take(len),8*len);
            if(block.last)break;
            continue;
        }
        require(src.at==width);bits.copy(encoded,width);
        for(;;){
            I digit=in.byte();
            if(digit<224){block.lit.put(bits,digit);continue;}
            if(digit==224){I q=in.byte();require(q>=224);block.lit.put(bits,q);continue;}
            if(digit==225){block.lit.put(bits,256);break;}
            require(digit<255);I sym=digit-226+257;
            block.lit.put(bits,sym);
            I n=lengthBits(sym);if(n)bits.emit(in.byte(),n);
            I distance=in.byte();require(distance<30);
            block.dist.put(bits,distance);
            I m=distanceBits(distance);if(m)bits.emit(m>8?in.u16():in.byte(),m);
        }
        if(block.last)break;
    }
    require(bits.limit-bits.pos<=7);
    bits.emit(in.byte(),bits.limit-bits.pos);
    require(in.n==4);
    Tape z;z.reserve(target);head.write(z);Slice(bits.out.data(),target-6).write(z);in.write(z);
    require(z.size()==target);return z;
}
#ifndef DECODE_ONLY_65
inline Tape toTokens(Slice data){
    require(7<=data.n&&data.n<=MaxItem);
    Tape z;
    const auto head=data.take(2);
    require((head.p[0]&15)==8&&!(head.p[1]&32)&&((head.p[0]*256+head.p[1])%31==0));
    head.write(z);
    Input src(data.p,(data.n-4)*8);
    Block block;
    I blocks=0;
    for(;;){
        require(++blocks<=8192);
        const I at=src.at;
        block.open<true>(src);
        if(block.stored)src.get((8u-(src.at&7u))&7u);
        const I width=src.at-at;require(width>=3&&width<6000);
        z.push_back(B(width));z.push_back(B(width>>8));
        src.copyTo(z,at,width);
        if(block.stored){
            I start=src.at;I len=src.get(16);I check=src.get(16);
            require(check==(len^65535u)&&len*8<=src.size-src.at);
            require(z.size()+4+len<=MaxCanonical);
            src.copyTo(z,start,32+len*8);
            src.at+=len*8;
            if(block.last)break;
            continue;
        }
        for(;;){
            require(z.size()+8<=MaxCanonical);
            I v=block.lit.read(src);
            require(v<=285);
            if(v<256){
                if(v>=224)z.push_back(224);
                z.push_back(B(v));continue;
            }
            if(v==256){z.push_back(225);break;}
            z.push_back(B(226+v-257));
            I n=lengthBits(v);
            if(n)z.push_back(B(src.get(n)));
            I d=block.dist.read(src);
            require(d<30);
            z.push_back(B(d));
            I m=distanceBits(d);
            if(m){
                I value=src.get(m);z.push_back(B(value));
                if(m>8)z.push_back(B(value>>8));
            }
        }
        if(block.last)break;
    }
    require(src.size-src.at<=7);
    z.push_back(B(src.get(src.size-src.at)));
    Slice(data.p+data.n-4,4).write(z);
    return z;
}
#endif
} // namespace keep65
