"""Cap-before-site bootstrap for one dedicated prospective source child.

No action on import. Parent must validate the external immutable source contract.
Permanent bootstrap attempt precedes site/archive/RF imports; no retry/resume.
"""
from pathlib import Path
import time

BOOTSTRAP=r'''
import os,sys,resource,signal,time
cpu=int(sys.argv[1]);deadline=float(sys.argv[2]);root=sys.argv[3]
attempt=sys.argv[4];script=sys.argv[5];expected=sys.argv[6];parent=int(sys.argv[7]);args=sys.argv[8:]
assert cpu==1725 and 0<deadline-time.monotonic()<=3600
assert os.getcwd()==root and os.getppid()==parent
assert signal.getitimer(signal.ITIMER_REAL)==(0.0,0.0)
assert signal.getsignal(signal.SIGALRM)==signal.SIG_DFL
signal.pthread_sigmask(signal.SIG_UNBLOCK,{signal.SIGALRM})
signal.setitimer(signal.ITIMER_REAL,deadline-time.monotonic())
assert all(v==resource.RLIM_INFINITY or v>=cpu for v in resource.getrlimit(resource.RLIMIT_CPU))
resource.setrlimit(resource.RLIMIT_CPU,(cpu,cpu))
os.mkdir(attempt,0o700)
fd=os.open(attempt+'/BOOTSTRAP_STARTED',os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
os.write(fd,('pid=%s parent=%s deadline=%s cpu=%s\n'%(os.getpid(),parent,deadline,cpu)).encode())
os.fsync(fd);os.close(fd)
fd=os.open(attempt,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW);os.fsync(fd);os.close(fd)
import hashlib,json
assert hashlib.sha256(open(script,'rb').read()).hexdigest()==expected
# The parent pins the contract. Recheck every executable helper BEFORE site/RF
# imports; archive-backed data inputs are checked after the reader is active.
assert args.count('--binding')==1 and args.count('--binding-sha256')==1
binding=args[args.index('--binding')+1]; binding_sha=args[args.index('--binding-sha256')+1]
assert binding=='artifacts/connected-learning-live-v33/source-binding.json'
raw=open(root+'/'+binding,'rb').read(8*1024*1024+1)
assert len(raw)<=8*1024*1024 and hashlib.sha256(raw).hexdigest()==binding_sha
contract=json.loads(raw)
protocol_name='artifacts/random-TRAIN-recovery-protocol-v1/PLAN.json'
protocol_sha='7fcf8e749a0486c95eac19616bf341cdd68a049ab18ebeaefd36a86ba8711a41'
protocol_raw=open(root+'/'+protocol_name,'rb').read(8*1024*1024+1)
assert hashlib.sha256(protocol_raw).hexdigest()==protocol_sha
protocol=json.loads(protocol_raw)
assert contract['inputs'][protocol_name]==protocol_sha
for name,digest in protocol['reviewed_inputs'].items():
    assert contract['inputs'].get(name)==digest
for name,digest in contract['inputs'].items():
    if name.endswith('.py'):
        assert not name.startswith('/') and '..' not in name.split('/')
        assert hashlib.sha256(open(root+'/'+name,'rb').read()).hexdigest()==digest
def forbid(event,arguments):
    if event in ('subprocess.Popen','os.fork','os.forkpty','os.posix_spawn','os.spawn','os.exec','os.system'):
        raise RuntimeError('source worker descendants forbidden')
sys.addaudithook(forbid)
assert os.environ.get('RF_KNOTS_COMPACT_ROOT')==root
assert os.environ.get('RF_KNOTS_COMPACT_V31')=='1' and os.environ.get('RF_KNOTS_COMPACT_WRITE')=='1'
os.environ['RF_V33_SOURCE_DEADLINE']=str(deadline)
os.environ['RF_V33_SOURCE_PARENT']=str(parent)
os.environ['RF_V33_SOURCE_BOOTSTRAP']=attempt
sys.path[:0]=[root+'/.venv/lib/python3.12/site-packages',root+'/scripts/compact_runtime_v31a',
             root+'/src',root+'/scripts',root+'/../pgx-mcts-bench/src']
import site
site.main()
assert os.getppid()==parent and time.monotonic()<deadline
import runpy
sys.argv=[script,*args]
runpy.run_path(script,run_name='__main__')
'''


def command(root,first,script_sha,arguments,*,parent_pid,monotonic=time.monotonic):
    from v33_source_binding_v1 import FIRST,STREAM
    if (Path(root) != Path.cwd().resolve() or type(first) is not int
            or first < FIRST or (first-FIRST)%4 or type(parent_pid) is not int or parent_pid<=1
            or type(script_sha) is not str or len(script_sha)!=64
            or any(c not in '0123456789abcdef' for c in script_sha)):
        raise ValueError('exact dedicated source child request required')
    attempt=Path(root)/STREAM/f'bootstrap-{first:06d}'
    if attempt.exists() or attempt.is_symlink():
        raise ValueError('source bootstrap attempt already consumed; never retry')
    return ['-S','-c',BOOTSTRAP,'1725',str(monotonic()+3600),str(root),str(attempt),
            str(Path(root)/'scripts/collect_connected_learning_v33_source_v1.py'),
            script_sha,str(parent_pid),*map(str,arguments)]
