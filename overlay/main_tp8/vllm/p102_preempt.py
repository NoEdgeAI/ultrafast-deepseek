"""Drop a partial TP2 result *before* sampling and requeue at token zero."""
import hashlib,logging,os
from pathlib import Path
logger=logging.getLogger(__name__)
def maybe_restart(scheduler,output):
    if output.total_num_scheduled_tokens<64:return
    directory=os.getenv('P102_STAGE_DIR')
    if not directory:return
    marker=Path(directory)/'retry'
    try:key=marker.read_text().strip()
    except FileNotFoundError:return
    for req_id in output.num_scheduled_tokens:
        if hashlib.sha256(req_id.encode('utf-8')).hexdigest()!=key:continue
        # max_num_seqs=1, no KV connector. The stock reset invalidates
        # the prefix cache and discards every stale, in-flight output.
        assert not scheduler.defer_block_free and all(x.request_id==req_id for x in scheduler.running)
        scheduler.reset_prefix_cache(reset_running_requests=True)
        marker.unlink(missing_ok=True)
        logger.warning('p102: partial encoder state invalidated and input requeued on TP8')
        return
def aborted(scheduler,removed):
    if not removed or not os.getenv('P102_STAGE_DIR'):return
    # A request dropped between two chunks could have a recently allocated
    # prefix with a still-in-flight L14 page. It is no longer reusable.
    if any(x.num_prompt_tokens>=32768 and x.num_output_tokens==0 for x in removed)and not scheduler.running:
        if not scheduler.kv_cache_manager.reset_prefix_cache():
            logger.warning('p102 prefix invalidation on disconnect was deferred')
