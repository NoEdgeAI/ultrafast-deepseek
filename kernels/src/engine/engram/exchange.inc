// Append to xfer.cu. This exchange uses the same dedicated gather buffer
// and stream ordering as host_gather. Zero padding is never read by a rank.
extern "C" int gather_by_rows(void* src,void* dst,void* dev,void* host,void* seq,int rank,int rows,int pitch,int stride,cudaStream_t stream) {
    if(rank<0||rank>=8||pitch!=6400||rows<1280||rows>4096||rows*pitch>stride)return -1;
    auto *h=(uint8_t*)host+HDR;
    int span=(rows+7)/8, first=rank*span, valid=min(span,rows-first);
    if(valid<1)return -1;
    TRY_LNK(cudaMemcpyAsync(h+rank*stride,src,rows*pitch,cudaMemcpyDeviceToHost,stream));
    fence<<<1,32,0,stream>>>((Flags*)dev,(unsigned*)seq,rank,0);
    TRY_LNK(cudaPeekAtLastError());
    for(int peer=0;peer<8;++peer) {
        TRY_LNK(cudaMemcpyAsync((char*)dst+peer*valid*pitch,
            h+peer*stride+first*pitch,valid*pitch,cudaMemcpyHostToDevice,stream));
    }
    fence<<<1,32,0,stream>>>((Flags*)dev,(unsigned*)seq,rank,1);
    return cudaPeekAtLastError();
}
