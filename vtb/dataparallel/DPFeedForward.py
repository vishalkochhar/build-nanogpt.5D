import torch
from . import TensorParallelism as TP
import pdb
from vtb.t.FeedForward import NullResult as NullResult, FeedForwardA

class DPFeedForward(torch.nn.Module):

    def __init__(self, tpGroup, dim, expansionFac = 4, useBias = False, srcModule = None):

        super().__init__()
        dim2 = int(expansionFac * dim)

        self.tpGroup = tpGroup
        self.layer1 = TP.ColumnParallelLinearModule(dim, dim2, useBias = useBias, tpGroup = self.tpGroup, srcModule = self._srcLayer1(srcModule))
        self.activation = torch.nn.GELU()
        self.c_proj = TP.RowParallelLinearModule(dim2, dim, useBias = useBias, tpGroup = self.tpGroup, srcModule = self._src_c_proj(srcModule))

    def forward(self, x):

        x = self.layer1(x)
        x = self.activation(x)
        x = self.c_proj(x)
        return x, NullResult(x.device)
         
    def isMoE(self):
        return False
    
    def _srcLayer1(self, srcModule):
        return srcModule.layer1 if srcModule else None

    def _src_c_proj(self, srcModule):
        return srcModule.c_proj if srcModule else None
    
def makeDPFeedForward(tpGroup, dim, expansionFac = 4, useBias = False, srcModule = None):

    if tpGroup.valid():
        return DPFeedForward(tpGroup, dim, expansionFac = expansionFac, useBias = useBias, srcModule = srcModule)
    else:
        return FeedForwardA(dim, expansionFac = expansionFac, bias = useBias, srcModule = srcModule)
    