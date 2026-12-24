"""Startup only: relinquish unused allocator blocks before and after the
full-size Marlin repacking scratch allocation. Avoid changing device flags,
memory fractions, ABI, parameters or live graph storage."""
import torch,os
from vllm.logger import init_logger
log=init_logger('vllm.load_guard29')
_calls=0
def reclaim(device,after):
    global _calls
    if os.environ.get('P102_LOADER29')!='trim':return
    if not after:_calls+=1
    if torch.cuda.is_current_stream_capturing():return
    # Operate only in this process's CUDA caching allocator. Emptying live
    # storage or changing a tensor's ownership is never necessary.
    free,_=torch.cuda.mem_get_info(device)
    reserved=torch.cuda.memory_reserved(device)
    used=torch.cuda.memory_allocated(device)
    gap=max(0,reserved-used)
    if gap>=96*2**20 and free<3*2**30:
        with torch.cuda.device(device):
            torch.cuda.empty_cache()
        new,_=torch.cuda.mem_get_info(device)
        log.info('p102 load29 cached blocks layer=%d after=%d freeMiB=%d newMiB=%d inactiveMiB=%d',
            _calls,int(after),free>>20,new>>20,gap>>20)
    if after and _calls%10==0:
        z=torch.cuda.memory_stats(device)
        log.info('p102 load29 statistics count=%d retries=%d failures=%d max_used_MiB=%d',
            _calls,z.get('num_alloc_retries',-1),z.get('num_ooms',-1),z.get('allocated_bytes.all.peak',0)>>20)

