"""Four-strand, length-eleven specialisation of the raster and strand graph encoder."""
import functools
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from width import Wide as Base

def raster():
    # All cyclic three-column crops, height four. Reserved digit 3 is blank.
    t = torch.zeros(343, 4, 4, 3)
    t[:, 1] = t[:, 3] = 1
    for i in range(343):
        for j, r in enumerate((49,7,1)):
            g = i // r % 7 - 3
            if g:
                u = abs(g)-1
                t[i,0,u+1,j] = t[i,2,u,j] = 1
                t[i,1,u,j] = int(g>0)
                t[i,1,u+1,j] = int(g<0)
    return t

powers = 3 ** np.arange(11, dtype=np.int32)

@functools.lru_cache(maxsize=1)
def graphs():
    # The unsigned generators determine the four directed neighbours at each site.
    w = np.arange(3**11,dtype=np.int32)[:,None] // powers % 3
    out = np.empty((*w.shape,4),np.uint8)
    row = np.arange(len(w))
    for k, seq in enumerate((range(11),range(10,-1,-1))):
        prev = np.zeros((len(w),4),np.uint8)
        for j in list(seq)*2:
            for side in [0,1]:
                edge = w[:,j]+side
                out[:,j,2*k+side] = prev[row,edge]
                prev[row,edge] = j
    return out

def prepare(words):
    w = words.numpy().reshape(-1,11)
    # Only padding words have zero letters. Use a valid dummy for those.
    a = np.where(w == 0, 1, w)
    nbr = graphs()[(np.abs(a)-1) @ powers]
    u = a.astype(np.int32)+3
    tri = np.roll(u,-1,1) + 7*u + 49*np.roll(u,1,1)
    return torch.from_numpy(np.concatenate((tri[:,:,None],nbr),axis=2).reshape(*words.shape,5))

class Block(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.h = nn.Conv2d(c,c,(1,3),padding=(0,1),bias=False)
        self.v = nn.Conv2d(c,c,(3,1),padding=(1,0),bias=False)
        self.mix = nn.Conv2d(2*c,c,1)
        self.norm = nn.GroupNorm(4,c)

    def forward(self,x):
        return F.gelu(x+self.norm(self.mix(torch.cat([self.h(x),self.v(x)],1))))

class Wide(Base):
    def __init__(self,d=256):
        super().__init__(d)
        del self.local
        c = 16
        self.register_buffer('tiles',raster())
        self.conv = nn.Sequential(nn.Conv2d(4,c,1),*[Block(c) for _ in range(4)])
        self.project = nn.Linear(4*c,c)
        self.message = nn.Sequential(nn.Linear(5*c,32),nn.GELU(),nn.Linear(32,c))
        self.ln = nn.LayerNorm(c)
        self.readout = nn.Linear(c,96)

        self.key = nn.Linear(c, 8, bias=False)
        self.compare = nn.Sequential(nn.Linear(32,32), nn.GELU(), nn.Linear(32,96))
        self.shift = nn.Linear(96,d,bias=False)
        self.register_buffer("orbit", torch.eye(11)[(torch.arange(11)[:,None]+torch.arange(11))%11].reshape(121,11))

    def aligned(self, tokens):
        # Current and successors in their own cyclic frames.
        q = torch.cat((tokens[:,:1], tokens[:,5:]),1)
        targets = tokens[:,1:5]
        n,m,L,c = q.shape
        qk = self.key(q).flatten(2)
        keys = (self.orbit @ self.key(targets)).reshape(n,4*L,-1)
        att = (torch.bmm(qk,keys.transpose(1,2)) / (8*L)**0.5).softmax(-1)
        bank = (self.orbit @ targets).reshape(n,4*L,L*c)
        ref = torch.bmm(att,bank).reshape(n,m,L,c)
        return self.shift(self.compare(torch.cat([q*ref,(q-ref).abs()],-1)).mean(2))

    def sites(self,inputs):
        f = inputs.reshape(-1,11,5)
        table = self.project(self.conv(self.tiles)[:,:,:,1].flatten(1))
        x = F.embedding(f[:,:,0].contiguous(),table)
        adj = (f[:,:,1:,None] == torch.arange(11,device=f.device,dtype=torch.int32)).float().reshape(-1,44,11)
        for _ in range(2):
            z = self.ln(x)
            y = torch.bmm(adj,z).reshape(-1,11,64)
            x = x + self.message(torch.cat([z,y],dim=-1))
        return x.reshape(*inputs.shape[:-2],11,16)

    def contextual(self, state, price, valid):
        e = self.code(F.gelu(self.readout(state)).mean(2))
        shift = self.aligned(self.ln(state))
        return self.score(e[:,0]+shift[:,0],e[:,1:5],e[:,5:]+shift[:,1:],price,valid)

    def dense(self,inputs,price,valid):
        return self.contextual(self.sites(inputs),price,valid)

    def forward(self,words,price,valid):
        return self.dense(prepare(words),price,valid)

def batch(x,q,t):
    n = t[:,0]
    j = q[:,5].long()
    bits = 1 << torch.arange(22)
    valid = bits[None,:] < (1 << n[:,None])
    best = t[:,1:3].gather(1,j[:,None]).long()
    hit = (bits[None,:] & best) != 0
    assert hit.any(1).all() and (valid & ~hit).any(1).all() and not (hit & ~valid).any()
    width = int(n.max())
    return prepare(x[:,:5+width]),j,valid[:,:width].contiguous(),hit[:,:width].contiguous(),n.float()
