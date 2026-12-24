"""Opt-in timing of large, owner-generated synthetic text replays only.
No event records, input identities or measurements for ordinary requests."""
from pathlib import Path
import hashlib,json,os,stat,time,re,logging
import torch
logger=logging.getLogger(__name__)
lab273=None
root273=(Path(os.environ.get('ULTRAFAST_RUNTIME_DIR', str(Path.home() / 'ultrafast-deepseek/runtime'))) / 'r11/img19/route80')
def safe273(p,folder=False):
    u=p.lstat()
    return bool(p.resolve()==p and u.st_uid==os.getuid() and not u.st_mode&0o077 and
         (stat.S_ISDIR(u.st_mode)if folder else stat.S_ISREG(u.st_mode) and u.st_nlink==1 and 0<u.st_size<4096))
def include273(meta,extra,prompt,pure):
    # Only rank zero reads one snapshot. Broadcast along with the pre-existing
    # TP2 admission decision so every rank agrees on all collective omissions.
    if not meta:return
    meta['text274']=bool(pure)
    meta['flow273']=0;meta['trace273']=None
    if not pure:return
    try:
        choose=root273/'prefill530.mode'
        if not safe273(choose):return
        flag=choose.read_text().strip()
        if flag in ('live1','live2','live3','live8','live9','live10','live11','live27','live59','live139','live155','live187'):meta['flow273']=int(flag[4:])
        if flag!='probe':
            if flag=='live187':
                from vllm.p102_selector316 import live316
                live316(meta,extra,prompt)
            return
        key=extra.get('p102_flow273')
        if type(key)is not str or not re.fullmatch('[0-9a-f]{32}',key):return
        f=root273/('run'+key)
        if not safe273(f,True)or not safe273(f/'grant'):return
        opts=json.loads((f/'grant').read_text())
        if not (type(opts) is dict and set(opts)=={'n','flow','clock','expires'}and
             type(opts['clock'])is bool and type(opts['n'])is int and opts['n']==prompt and
             32768<=prompt<=1048576 and type(opts['flow'])is int and opts['flow']in (4351675,8545979,12740283,16934587,681659,4875963,9070267,13264571,17458875,1205947,5400251,9594555,13788859,17983163,4417211,8611515,12805819,17000123,747195,4941499,9135803,13330107,17524411,1271483,5465787,9660091,13854395,18048699,4646587,8840891,13035195,17229499,976571,5170875,9365179,13559483,17753787,1500859,5695163,9889467,14083771,18278075,4712123,8906427,13100731,17295035,1042107,5236411,9430715,13625019,17819323,1566395,5760699,9955003,14149307,18343611,4197051,8391355,12585659,16779963,527035,4721339,8915643,13109947,17304251,1051323,5245627,9439931,13634235,17828539,67003,132539,198075,329147,394683,460219,83387,148923,214459,345531,411067,476603,91579,157115,222651,353723,419259,484795,124347,189883,255419,386491,452027,517563,67259,132795,198331,329403,394939,460475,83643,149179,214715,345787,411323,476859,91835,157371,222907,353979,419515,485051,124603,190139,255675,386747,452283,517819,67515,133051,198587,329659,395195,460731,83899,149435,214971,346043,411579,477115,92091,157627,223163,354235,419771,485307,124859,190395,255931,387003,452539,518075,71099,136635,202171,333243,398779,464315,87483,153019,218555,349627,415163,480699,95675,161211,226747,357819,423355,488891,128443,193979,259515,390587,456123,521659,71355,136891,202427,333499,399035,464571,87739,153275,218811,349883,415419,480955,95931,161467,227003,358075,423611,489147,128699,194235,259771,390843,456379,521915,71611,137147,202683,333755,399291,464827,87995,153531,219067,350139,415675,481211,96187,161723,227259,358331,423867,489403,128955,194491,260027,391099,456635,522171,0,1,2,3,6,7,8,9,10,11,16,19,27,59,91,123,128,139,155,187,219,251,443,699,955,1979,3003,5051,6075,7099,1723,2747,4795,5819,6843,1467,2491,4539,5563,6587,9659,17851,26043,42427,58811,9915,18107,26299,42683,59067,10171,18363,26555,42939,59323,13755,21947,30139,46523,62907,14011,22203,30395,46779,63163,14267,22459,30651,47035,63419) and
             type(opts['expires'])in (int,float)and 0<opts['expires']-time.time()<=900):return
        value=opts['flow']
        if value>255:
            if not meta.get('wide305')or not opts['clock']:return
            if prompt not in (1000427,524723,524748):return
            if value>=524288 and not meta.get("lane333"):return
            if value>=4194304 and not meta.get("ffn342"):return
            if value>=8192 and not meta.get('group315'):return
            from vllm.p102_selector316 import set316
            set316(meta,value)
        meta['flow273']=value&255
        if opts['clock']:meta['trace273']=str(f)
    except (OSError,ValueError,RuntimeError,TypeError,KeyError,UnicodeError):return
class Clock273:
    def __init__(self,folder,rank):
        self.path=Path(folder)/('time%02d.json'%rank)
        self.begin=time.perf_counter_ns()
        self.points=[]
        self.paused=False
        self.sequence=0
        self.group=0
        self.part=0
    def metadata(self,kind):
        if self.paused or self.sequence%8!=3:return
        self.part+=1
        if kind is None:name='start'
        else:
            cls=kind.__class__.__name__.lower()
            name=next((k for k in ('indexer','swa','sparse','compress','engram','mamba','kpool','attention')if k in cls),'other')
        if self.part<=90:self.mark('meta'+str(self.part)+'_'+name)
    def mark(self,name):
        if self.paused:return
        try:
            if name=='update':
                self.part=0;self.sequence+=1
            if len(self.points)>=30000:self.paused=True;return
            a=torch.cuda.Event(enable_timing=True)
            a.record()
            self.points.append((name,time.perf_counter_ns()-self.begin,a))
        except (ValueError,RuntimeError):
            self.paused=True
    def freeze(self):
        self.paused=True
    def write(self):
        try:
            # Called after Handoff.release has synchronized its own stream.
            if not self.points or not self.points[-1][2].query():return
            origin=self.points[0][2]
            rows=[[t,round(ns*1e-6,6),round(origin.elapsed_time(ev),6)]for t,ns,ev in self.points]
            with self.path.open('x')as f:
                os.fchmod(f.fileno(),0o600)
                json.dump(rows,f,allow_nan=False,separators=(',',':'))
        except (ValueError,OSError,RuntimeError):
            logger.warning('Timing unavailable for this synthetic trial')
        finally:self.points.clear()
def start273(folder,rank):
    global lab273
    if folder is None:return
    lab273=Clock273(folder,rank)
    lab273.mark('begin')
def end273():
    global lab273
    if lab273 is None:return
    t=lab273;lab273=None;t.write()

