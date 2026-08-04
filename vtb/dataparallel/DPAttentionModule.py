import torch
from dataclasses import dataclass
import pdb
from . import TensorParallelism as TP, Group
from .cp.CPAttnBlock import CPEnterBlock, CPExitBlock
from .cp import RingAttentionV1
from vtb.t import Transformer

@dataclass
class Config:
    embeddingDim  = 64
    numHeads      = 8
    useBias       = False

class DPMultiHeadAttention(torch.nn.Module):

    def __init__(self, tpGroup, cpGroup, config, srcAttn):

        super().__init__()
        assert config.embeddingDim % config.numHeads == 0
        self.tpGroup = tpGroup
        self.cpGroup = cpGroup
        
        # The same parameters are shared between the ranks in the CP group.

        tpSize = len(tpGroup)
        assert config.embeddingDim % tpSize == 0
        assert config.numHeads % tpSize == 0
        useBias = config.useBias

        embeddingDim = config.embeddingDim // tpSize
        numHeads = config.numHeads // tpSize

        srcWq, srcWk, srcWv, src_cproj = None, None, None, None
        if srcAttn:
            srcWq, srcWk, srcWv = srcAttn.wq, srcAttn.wk, srcAttn.wv
            src_cproj = srcAttn.c_proj

        D = config.embeddingDim
        headDim = config.embeddingDim // numHeads // len(self.tpGroup)
        self.mhaBase = Transformer.MultiHeadAttentionBase(numHeads, headDim, bias = useBias)

        if len(self.tpGroup) > 1:
            self.wq = TP.ColumnParallelLinearModule(D, D, useBias, tpGroup, srcWq)
            self.wk = TP.ColumnParallelLinearModule(D, D, useBias, tpGroup, srcWk)
            self.wv = TP.ColumnParallelLinearModule(D, D, useBias, tpGroup, srcWv)
            self.c_proj = TP.RowParallelLinearModule(D, D, useBias, tpGroup, src_cproj)
        else:
            self.wq = torch.nn.Linear(D, D, bias = useBias)
            self.wk = torch.nn.Linear(D, D, bias = useBias)
            self.wv = torch.nn.Linear(D, D, bias = useBias)
            self.c_proj = torch.nn.Linear(D, D, bias = useBias)
        
            if srcAttn:
                
                self.wq.load_state_dict(srcWq.state_dict())
                self.wk.load_state_dict(srcWk.state_dict())
                self.wv.load_state_dict(srcWv.state_dict())
                self.c_proj.load_state_dict(src_cproj.state_dict())

        self.numHeads = numHeads
        self.embeddingDim = embeddingDim

    def reduceGrads(self, avg):
        Group.reduceGrads(self, self.cpGroup, avg = avg)

    def forward(self, x, mask = True):

        if len(self.cpGroup) > 1:

            q, k, v = self.wq(x), self.wk(x), self.wv(x)
            B, Tp, D = q.shape
            g = RingAttentionV1.RingAttention.apply(q, k, v, self.cpGroup, self.numHeads, mask)
            g = g.transpose(1, 2).contiguous().view(B, Tp, D)
            g = self.c_proj(g)    # Row Parallelism with all_reduce
            auxResult = None 
            return g, auxResult        
            
        else:

            q, k, v = self.wq(x), self.wk(x), self.wv(x)
            auxResult = None  
            contextVec = self.mhaBase(q, k, v, mask)
            contextVec = self.c_proj(contextVec)
            return contextVec, auxResult

def makeDPAttn(tpGroup, cpGroup, config, srcMHA):
    if cpGroup.valid() and (len(cpGroup) > 1 or len(tpGroup) > 1):
        return DPMultiHeadAttention(tpGroup, cpGroup, config, srcMHA)
    else:
        attn = Transformer.MultiHeadAttention(config.numHeads, config.embeddingDim // config.numHeads, dropOutRate = None)
        if srcMHA:
            attn.load_state_dict(srcMHA.state_dict())
        return attn
