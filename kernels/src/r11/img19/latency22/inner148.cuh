void run(int phase,int reps,int seed){
 int n=0;C22(cudaGetDeviceCount(&n));assert(n==8&&!std::getenv("P102_ISOLATED_PEER_CHECK"));
 int maxm=phase?8:4,nexpert=phase?192:20;
 bool ahead=phase>0;
 Api api;Card gpu[8]{};
 size_t extent=3*sizeof(Region);
 auto*area=(Region*)mmap(nullptr,extent,PROT_READ|PROT_WRITE,MAP_ANONYMOUS|MAP_SHARED,-1,0);
 assert(area!=MAP_FAILED);madvise(area,extent,MADV_NOHUGEPAGE);
 for(int r=0;r<8;r++){
    pin(r<2?18:112);
    for(int i=0;i<3;i++)memset(area[i].inputs[r],0,WIDTH);
 }
 for(int i=0;i<3;i++){memset(area+i,0,offsetof(Region,inputs));memset(area[i].output,0,WIDTH);}
 pin(18);
 C22(cudaHostRegister(area,extent,cudaHostRegisterMapped|cudaHostRegisterPortable));
 for(int r=0;r<8;r++){
    poll_stop();C22(cudaSetDevice(r));auto&c=gpu[r];
    size_t free,total;C22(cudaMemGetInfo(&free,&total));
    if(free<(phase?(540ull<<20):(146ull<<20)))std::exit(8);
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
    if(ahead){C22(cudaMalloc(&c.bank,7*SPACE));C22(cudaMemset(c.bank,23+r,7*SPACE));}
    else c.bank=c.w;
    int flag[32]={1,7};
    C22(cudaMemcpy(c.flag,flag,sizeof(flag),cudaMemcpyHostToDevice));
    C22(cudaMemset(c.locks,0,2048));C22(cudaMemset(c.temp,0,SCRATCH*4));
    fill<<<1024,256,0,c.s>>>(c.x,c.shared,c.w,c.sc,nexpert,maxm,seed+r*3284351u);
    packsc54<<<96,256,0,c.s>>>(c.sc,c.sc54,nexpert*WIDTH_S);
    C22(cudaDeviceSynchronize());
    size_t post;C22(cudaMemGetInfo(&post,&total));
    fprintf(stderr,"context %d %zu %zu\n",r,free>>20,post>>20);
    if(post<(phase?(245ull<<20):(106ull<<20)))std::exit(8);
 }
 std::mt19937 rng(seed);std::vector<int> widths{4};
 if(phase)widths={4,5,6,7};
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
                auto y=c.output+i*m*D;auto x=c.raw+i*6*m*D;auto s=c.shared+i*m*D;
                if(ahead)for(int z=0;z<table.count;z++)table.span[z].address=table.span[z].address+(i%7)*SPACE;
                bool use=opt.slot==1||(opt.slot==2&&i%2)||(opt.slot==3&&i%2==0)||(opt.slot==4&&(i==0||i==6||i==10));
                Option item=use?opt:Option{0,4,opt.bands,1,0,5,1,0,2,2,1,m==5?2:m==7?4:8,0};
                down(api,c,x,i,m,r,item.mode,&item,table,blocks);
                if(opt.mode==0||opt.mode==2){
                    C22(api.legacy((Vec*)x,(Vec*)s,(Vec*)y,c.mapped,c.seq,r,m*10240,c.s,p,6,&table,7,blocks,c.flag+1));
                }else if(opt.mode==1||opt.mode==3){
                    combo22::Control ctl{};
                    ctl.host=c.mapped+1;ctl.enabled=c.flag;ctl.epoch=(unsigned*)c.epoch;
                    C22(measured22((Vec*)x,(Vec*)s,(Vec*)y,c.mapped,c.seq,r,m*10240,c.s,p,6,&table,7,blocks,c.flag+1,nullptr,&ctl));
                }else{
                    if(use){
                        C22(api.take((U*)c.local,(U*)y,c.mapped+1,c.epoch,r,m,&table,c.flag+1,7,blocks,c.s));
                    }else if(ahead){
                        auto target=(m==4||m==6)?api.reverse:api.before;
                        C22(target((U*)c.local,(U*)y,c.mapped+1,c.epoch,r,m,&table,c.flag+1,7,blocks,c.s));
                    }else finish<<<opt.bands+blocks,256,0,c.s>>>((U*)c.local,(U*)y,c.mapped+1,c.epoch,r,m,opt.bands,opt.ratio,opt.gap,table,int(ahead));
                }
                if(phase==1)demand147<<<128,256,0,c.s>>>(table);
                if(ahead)for(int z=0;z<table.count;z++)table.span[z].address=table.span[z].address-(i%7)*SPACE;
                if(i==WARM+N-1)time_at<<<1,1,0,c.s>>>(c.clk+1);
            }
            C22(cudaGetLastError());C22(cudaStreamEndCapture(c.s,&c.graph));
            C22(cudaGraphInstantiate(&c.launch,c.graph,0));
            C22(cudaGraphUpload(c.launch,c.s));C22(cudaStreamSynchronize(c.s));
        }
        for(int rep=-2;rep<reps;rep++){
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
                for(int t=0;t<40;t++)if(aseq[t]!=U((rep+3)*ST)||ar[t])bad++;
                for(int t=0;t<opt.bands;t++)if(bseq[t]!=aseq[0])bad++;
                if(bad||area[0].fault[r].v||area[1].fault[r].v||pair[1]<=pair[0]){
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

