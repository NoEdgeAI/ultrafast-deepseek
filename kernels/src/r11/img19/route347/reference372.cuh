// Deliberately separate the numerical error of a codec from implementation
// errors. Each output is compared bit-for-bit to a scalar FP32 reconstruction.
#include <cmath>
#include <cassert>

static float frombf(uint16_t word) {
    uint32_t bits=uint32_t(word)<<16;
    float x;
    memcpy(&x,&bits,sizeof(x));
    return x;
}
static uint16_t tobf(float x) {
    uint32_t bits;
    memcpy(&bits,&x,4);
    return (bits+0x7fffu+((bits>>16)&1u))>>16;
}
static void project372(std::vector<float>& x,int width) {
    for(int p=0;p<length;p+=width) {
        float maximum=0;
        for(int i=0;i<width;i++)maximum=std::max(maximum,std::abs(x[p+i]));
        float scale=maximum/127.f;
        float inv=maximum>0 ? 127.f/maximum : 0.f;
        for(int i=0;i<width;i++) {
            int v=int(std::lrintf(x[p+i]*inv));
            assert(v>=-127 && v<=127);
            x[p+i]=float(v)*scale;
        }
    }
}

static void make_reference(Device* g, int seed,int mode) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.f,1.f);
    std::vector<float> input(length),tmp(length),clean(length);
    std::vector<uint16_t> words(length);
    std::vector<std::vector<float>> totals(3,std::vector<float>(length));
    for(int rank=0;rank<8;rank++) {
        for(int j=0;j<length;j++) {
            float v=normal(rng);
            if(mode==1 && j%419==rank) v*=24.f;
            if(mode==2) {
                if(rank%2==0)clean[j]=v;
                else v=-clean[j]+.01f*v;
            }
            if(mode==3 && ((j>>8)&7)==0) v=0.f;
            words[j]=tobf(v);
            input[j]=frombf(words[j]);
            totals[0][j]+=input[j];
        }
        for(int choice=1;choice<3;choice++) {
            tmp=input;
            project372(tmp,choice==1 ? 32 : 64);
            for(int j=0;j<length;j++)totals[choice][j]+=tmp[j];
        }
        CUDA(cudaSetDevice(rank));
        CUDA(cudaMemcpy(g[rank].input,words.data(),length*2,cudaMemcpyHostToDevice));
    }
    for(int choice=0;choice<3;choice++) {
        int width=choice==0 ? 0 : choice==1 ? 32 : 64;
        if(width)project372(totals[choice],width);
        int mismatches=0;
        double signal=0,noise=0,energy=0,dot=0,max_abs=0;
        for(int j=0;j<length;j++) {
            words[j]=tobf(totals[choice][j]);
            double y=frombf(words[j]);
            double a=frombf(tobf(totals[0][j]));
            double delta=y-a;
            signal+=a*a;
            energy+=y*y;
            noise+=delta*delta;
            dot+=a*y;
            mismatches+=y!=a;
            max_abs=std::max(max_abs,std::abs(delta));
        }
        fprintf(stderr,"error372 %d %d %d %d %.9g %.9g %.9g\n",
                mode,width,length,mismatches,std::sqrt(noise/signal),dot/std::sqrt(energy*signal),max_abs);
        for(int rank=0;rank<8;rank++) {
            CUDA(cudaSetDevice(rank));
            CUDA(cudaMemcpy(g[rank].values[choice],words.data(),length*2,cudaMemcpyHostToDevice));
        }
    }
}
