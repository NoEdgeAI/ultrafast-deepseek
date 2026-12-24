
static void stripe225(void*start,int row,int type){
 const char* p=std::getenv("P102_OUTPUT225");
 if(!p||std::strlen(p)!=8)std::exit(25);
 int shift=0;
 for(int k=0;k<32;k++){
    int index=k%8;
    int cpu=p[index]=='0'?18:112;
    if(cpu!=shift){pin(cpu);shift=cpu;}
    std::memset((unsigned char*)start+k*4096,0,4096);
 }
}
void run(int phase,int reps,int seed){
 int n=0;C22(cudaGetDeviceCount(&n));assert(n==8&&!std::getenv("P102_ISOLATED_PEER_CHECK"));
 int maxm=phase?8:4,nexpert=phase?96:20;
 bool ahead=phase>0;
 Api api;Card gpu[8]{};
 size_t extent=3*sizeof(Region);
 auto*area=(Region*)mmap(nullptr,extent,PROT_READ|PROT_WRITE,MAP_ANONYMOUS|MAP_SHARED,-1,0);
 assert(area!=MAP_FAILED);madvise(area,extent,MADV_NOHUGEPAGE);
 for(int r=0;r<8;r++){
    pin(socket222(r));
    for(int i=0;i<3;i++)memset(area[i].inputs[r],0,WIDTH);
 }
 pin(112);
 for(int i=0;i<3;i++){memset(area+i,0,offsetof(Region,inputs));stripe225(area[i].output,i,1);}
 pin(18);
 C22(cudaHostRegister(area,extent,cudaHostRegisterMapped|cudaHostRegisterPortable));
 for(int r=0;r<8;r++){
    poll_stop();C22(cudaSetDevice(r));auto&c=gpu[r];identify222(r);
    size_t free,total;C22(cudaMemGetInfo(&free,&total));
    if(free<(phase?(470ull<<20):(146ull<<20)))std::exit(8);
    C22(cudaStreamCreateWithFlags(&c.s,cudaStreamNonBlocking));
    C22(cudaHostGetDevicePointer((void**)&c.mapped,area,0));
    #define ALLOC22(p,n) C22(cudaMalloc(&c.p,(n)*sizeof(*c.p)))
    int words=maxm*D*ST;
    ALLOC22(x,maxm*6*K*ST);ALLOC22(shared,words);ALLOC22(base,words*6);ALLOC22(raw,words*6);
    ALLOC22(local,maxm*D);ALLOC22(output,words);ALLOC22(expected,words);
    ALLOC22(ids,ST*ROUTE);ALLOC22(locks,512);ALLOC22(flag,32);ALLOC22(bad,1);
    ALLOC22(w,nexpert*WIDTH_W);ALLOC22(sc,nexpert*WIDTH_S);ALLOC22(sc54,nexpert*WIDTH_S/2);ALLOC22(temp,SCRATCH);
    ALLOC22(events,64);ALLOC22(seq,128);ALLOC22(generation,64);ALLOC22(epoch,64);ALLOC22(clk,2);
    #undef ALLOC22
    if(ahead){C22(cudaMalloc(&c.bank,4*SPACE));C22(cudaMemset(c.bank,23+r,4*SPACE));}
    else c.bank=c.w;
    int flag[32]={1,7};
    C22(cudaMemcpy(c.flag,flag,sizeof(flag),cudaMemcpyHostToDevice));
    C22(cudaMemset(c.locks,0,2048));C22(cudaMemset(c.temp,0,SCRATCH*4));
    fill<<<1024,256,0,c.s>>>(c.x,c.shared,c.w,c.sc,nexpert,maxm,seed+r*3284350u);
    packsc54<<<96,256,0,c.s>>>(c.sc,c.sc54,nexpert*WIDTH_S);
    C22(cudaDeviceSynchronize());
    size_t post;C22(cudaMemGetInfo(&post,&total));
    fprintf(stderr,"context %d %zu %zu\n",r,free>>20,post>>20);
    if(post<(phase?(245ull<<20):(106ull<<20)))std::exit(8);
 }
 std::mt19937 rng(seed);std::vector<int> widths{4};
 if(phase)widths={4,5,6,8};
 std::shuffle(widths.begin(),widths.end(),rng);
 puts("world,rows,skew,rep,mode,path,tiles,weight,pace,warm,experts,max_us,mean_us,min_us,checks");
 for(int m:widths){
    poll_stop();
    std::vector<int> id(ST*ROUTE);schedule(id.data(),m,nexpert,seed+m);
    const int words=m*D*ST;
    std::vector<H> tmp(words*6),ref(words),side(words);std::vector<float> sum(words,0.f);
    for(int r=0;r<8;r++){
        auto&c=gpu[r];C22(cudaSetDevice(r));
        C22(cudaMemcpy(c.ids,id.data(),id.size()*4,cudaMemcpyHostToDevice));
        for(int i=0;i<ST;i++)down(api,c,c.base+6*m*D*i,i,m,r,0);
        C22(cudaStreamSynchronize(c.s));
        C22(cudaMemcpy(tmp.data(),c.base,words*12,cudaMemcpyDeviceToHost));
        C22(cudaMemcpy(side.data(),c.shared,words*2,cudaMemcpyDeviceToHost));
        int nonzero=0;
        for(int i=0;i<words;i++){
            float a=0;
            for(int k=0;k<6;k++)a+=value(tmp[(i/D*6+k)*D+i%D]);
            assert(std::isfinite(a));nonzero+=a!=0;
            sum[i]+=value(round16(value(round16(a))+value(side[i])));
        }
        assert(nonzero>words/2);
    }
    for(int i=0;i<words;i++)ref[i]=round16(sum[i]);
    for(int r=0;r<8;r++){C22(cudaSetDevice(r));C22(cudaMemcpy(gpu[r].expected,ref.data(),words*2,cudaMemcpyHostToDevice));}
    auto choices=options(phase,m);
    for(int skew:{0,1550,3500,6900}){
      std::shuffle(choices.begin(),choices.end(),rng);
      for(auto opt:choices){
        const char* filter=std::getenv("P102_LAYOUTS43");
        if(filter&&opt.slot){
            std::string x=std::string(",")+filter+",";
            if(x.find(std::string(",")+std::to_string(opt.slot)+",")==std::string::npos)continue;
        }
        poll_stop();memset(area,0,extent);
        for(int r=0;r<8;r++){
            C22(cudaSetDevice(r));auto&c=gpu[r];
            C22(cudaMemset(c.events,0,64*4));C22(cudaMemset(c.seq,0,128*4));C22(cudaMemset(c.generation,0,64*8));
            C22(cudaMemset(c.epoch,0,64*8));C22(cudaDeviceSynchronize());
            auto table=warm(c,m,ahead);
            int blocks=ahead?(m<=5?96:64):0;
            auto p=plan(m);
            C22(cudaStreamBeginCapture(c.s,cudaStreamCaptureModeThreadLocal));
            for(int i=0;i<ST;i++){
                if(i==WARM)time_at<<<1,1,0,c.s>>>(c.clk);
                if(skew)skew22<<<1,1,0,c.s>>>((i*5+3)%8==r?skew:0);
                auto x=c.raw+i*6*m*D;
                if(ahead)for(int z=0;z<table.count;z++)table.span[z].address=table.span[z].address+(i%4)*SPACE;
                Option item=opt;
                if(std::getenv("P102_ALTERNATE209")&&opt.slot&&i%3==1){
                  item.order=(item.order&~448)|(7<<6);item.gap=m<=5?650:0;
                }
                down(api,c,x,i,m,r,item.mode,&item,table,blocks);
                if(phase==1)demand147<<<128,256,0,c.s>>>(table);
                if(ahead)for(int z=0;z<table.count;z++)table.span[z].address=table.span[z].address-(i%4)*SPACE;
                if(i==WARM+N-1)time_at<<<1,1,0,c.s>>>(c.clk+1);
            }
            C22(cudaGetLastError());C22(cudaStreamEndCapture(c.s,&c.graph));
            C22(cudaGraphInstantiate(&c.launch,c.graph,0));
            C22(cudaGraphUpload(c.launch,c.s));C22(cudaStreamSynchronize(c.s));
        }
        const int warmcount=(rounds224++==0?400:62);
        for(int rep=-warmcount;rep<reps;rep++){
            if(rep==-warmcount+2||rep==-3||rep==reps-1)sample224(m,skew,rep);
            poll_stop();
            for(int r=0;r<8;r++){
                C22(cudaSetDevice(r));auto&c=gpu[r];
                C22(cudaMemsetAsync(c.bad,0,4,c.s));C22(cudaMemsetAsync(c.raw,0xff,12*words,c.s));C22(cudaMemsetAsync(c.output,0xff,2*words,c.s));
            }
            for(int r=0;r<8;r++){C22(cudaSetDevice(r));C22(cudaGraphLaunch(gpu[r].launch,gpu[r].s));}
            for(int r=0;r<8;r++){
                C22(cudaSetDevice(r));auto&c=gpu[r];
                verify<<<768,256,0,c.s>>>(c.raw,c.base,c.output,c.expected,words,c.bad);
            }
            double lo=1e8,hi=0,mean=0;
            for(int r=0;r<8;r++){
                C22(cudaSetDevice(r));auto&c=gpu[r];
                C22(cudaStreamSynchronize(c.s));U pair[2];unsigned bad;
                C22(cudaMemcpy(&bad,c.bad,4,cudaMemcpyDeviceToHost));C22(cudaMemcpy(pair,c.clk,16,cudaMemcpyDeviceToHost));
                U aseq[40],bseq[8];unsigned ar[40];
                C22(cudaMemcpy(aseq,c.generation,sizeof(aseq),cudaMemcpyDeviceToHost));
                C22(cudaMemcpy(bseq,c.epoch,sizeof(bseq),cudaMemcpyDeviceToHost));
                C22(cudaMemcpy(ar,c.events,sizeof(ar),cudaMemcpyDeviceToHost));
                for(int t=0;t<40;t++)if(aseq[t]!=U((rep+warmcount+1)*ST)||ar[t])bad++;
                for(int t=0;t<opt.bands;t++)if(bseq[t]!=aseq[0])bad++;
                if(bad||area[0].fault[r].v||area[1].fault[r].v||pair[1]<=pair[0]){
                    fprintf(stderr,"fault area 0=%llu area 1=%llu\n",area[0].fault[r].v,area[1].fault[r].v);
                    fprintf(stderr,"mismatch rank=%d rep=%d m=%d arm=%d errors=%u\n",r,rep,m,opt.slot,bad);std::exit(16);
                }
                double took=.001*(pair[1]-pair[0])/N;
                lo=std::min(lo,took);hi=std::max(hi,took);mean+=took/8;
            }
            if(rep>=0)printf("8,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%.6f,%.6f,%.6f,%d\n",m,skew,rep,opt.slot,opt.mode,opt.bands,opt.ratio,opt.gap,int(ahead),nexpert,hi,mean,lo,words*7*8);
        }
        for(int r=0;r<8;r++){
            auto&c=gpu[r];C22(cudaSetDevice(r));C22(cudaGraphExecDestroy(c.launch));C22(cudaGraphDestroy(c.graph));
        }
        fflush(stdout);
      }
    }
 }
 for(int r=0;r<8;r++){
    auto&c=gpu[r];C22(cudaSetDevice(r));C22(cudaStreamDestroy(c.s));
    if(ahead)C22(cudaFree(c.bank));
    std::vector<void*> pointers={c.x,c.shared,c.base,c.raw,c.local,c.output,c.expected,c.ids,c.locks,c.flag,
        c.w,c.sc,c.sc54,c.temp,c.bad,c.events,c.seq,c.generation,c.epoch,c.clk};
    for(auto p:pointers)C22(cudaFree(p));
 }
 C22(cudaHostUnregister(area));munmap(area,extent);
}

