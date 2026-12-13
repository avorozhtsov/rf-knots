from pathlib import Path
import sys,json,collections,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parent))
from burau import alexander_polynomial
import numpy as np
D=Path('artifacts/lane-attention-v1')
raw=np.memmap(D/'train.bin','i1','r').reshape(-1,86)
f=np.fromfile(D/'fingerprints.u32','<u4').reshape(-1,2)
assert len(f)==len(raw)==1228800
def code(w,n):
    p=1000000007
    poly=alexander_polynomial(tuple(w),n)
    def val(t):return sum(c*pow(t,e,p) for e,c in poly.items())%p
    return val(91937)*val(pow(91937,-1,p))%p
rng=np.random.default_rng(20261213197)
for i in rng.choice(len(raw),400,replace=False):
    n,L=map(int,raw[i,:2])
    for j,k in enumerate([5,38]):
        assert code(raw[i,k:k+L].tolist(),n)==f[i,j]
goals={int(x) for x in f.flatten()}
stats=collections.Counter()
pairs=collections.Counter()
for t in json.loads((D/'tasks.json').read_bytes()):
    c=tuple(code(t[k],t['n']) for k in 'ab')
    pairs[c]+=1
    stats[sum(v not in goals for v in c)]+=1
print("Test pairs by number of unseen endpoint fingerprints",stats)
freq=collections.Counter(map(int,f.flatten()))
print('Starts',len(np.unique(f[:,0])),'goals',len(np.unique(f[:,1])),'total',len(goals))
print('10 most common',freq.most_common(10))
print('top ten share',sum(c for _,c in freq.most_common(10))/f.size)
print('nontrivial top ten share',sum(c for v,c in freq.most_common(11) if v!=1)/(f.size-freq[1]))
print('Ordered pairs',len(np.unique(f,axis=0)))
