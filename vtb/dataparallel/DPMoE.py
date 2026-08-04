import torch
from vtb.t.FeedForward import FeedForwardA
import pdb
from vtb.t.MoE import MoEResult as MoEResult, MoE
from vtb.dataparallel import Group

"""
    A simple approach in which each rank a) allocates output
    space for B*T tokens;  b) The slots in the output
    tensor corresponding to ignored tokens --- tokens not 
    handled by the experts in this rank -- are 0 (and thus 
    waste memory). Then, finally, output tensors of all
    the ranks in the EP group are all-reduced.
"""

class MoEBlockEnterFunc(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, group):
        ctx.group = group
        return x
    
    @staticmethod
    def backward(ctx, grad):

        gradOut = grad.clone()
        torch.distributed.all_reduce(gradOut, op = torch.distributed.ReduceOp.SUM, group = ctx.group)
        return gradOut, None

class MoEBlockExitFunc(torch.autograd.Function):

    @staticmethod
    def forward(ctx, moeOutput, group):
        torch.distributed.all_reduce(moeOutput, op=torch.distributed.ReduceOp.SUM, group = group)
        return moeOutput
    
    @staticmethod
    def backward(ctx, grad):

        return grad, None


def toEPConfig(config, epGroup):

    config.epGroup = epGroup

    # Simplicfication: Only the first rank gets the shared experts. 
    # They are supposed to be small in numbers anyway.
    config.nLocalSharedExperts = config.nSharedExperts
    if epGroup.myPos() != 0:  
        config.nLocalSharedExperts = 0

    config.expertIndices = Group.assignedModuleIndices(epGroup, config.nExperts)
    config.nLocalExperts = len(config.expertIndices)


class DPMoE(torch.nn.Module):

    def __init__(self, config, srcMoE = None):

        super().__init__()

        self.config = config
        self.topK = config.topK
        sharedExpansionFac = config.sharedExpansionFac or config.expansionFac
        sharedExperts = [FeedForwardA(config.embeddingDim, sharedExpansionFac) for _ in range(config.nLocalSharedExperts)]
        experts = [FeedForwardA(config.embeddingDim, config.expansionFac) for _ in range(config.nLocalExperts)]
        
        self.sharedExperts = torch.nn.ModuleList(sharedExperts)
        self.experts = torch.nn.ModuleList(experts)
        self.router = torch.nn.Linear(config.embeddingDim, config.nExperts, bias = False)

        if srcMoE is not None:
            
            # Copy state from srcMoe to this object

            if config.epGroup.myPos() == 0:
                for a, b in zip(self.sharedExperts, srcMoE.sharedExperts):
                    a.load_state_dict(b.state_dict())

            for idx, expert in zip(config.expertIndices, self.experts):
                expert.load_state_dict(srcMoE.experts[idx].state_dict())

            self.router.load_state_dict(srcMoE.router.state_dict())


    def isMoE(self):

        return True

    def forward(self, x):
    
        x = MoEBlockEnterFunc.apply(x, self.config.epGroup.ptGroup())
        B, T, D = x.shape
        routerLogits = self.router(x)
        routerLogits = routerLogits.view(B*T, self.config.nExperts)
        routerProbabilities = torch.softmax(routerLogits, dim = -1)

        topKExpertWeights, topKExpertIndices = torch.topk(routerProbabilities, k = self.topK, dim = -1)
        topKExpertWeights = topKExpertWeights / topKExpertWeights.sum(dim = -1, keepdim = True)
        x = x.view(B * T, -1)
        output = torch.zeros_like(x)

        for expert in self.sharedExperts:
            y, _ = expert(x)
            output += y

        assert len(self.config.expertIndices) == len(self.experts)
        for idx, expert in zip(self.config.expertIndices, self.experts):

            rows, cols = torch.where(topKExpertIndices == idx)
            if len(rows) == 0:
                continue
            xb = x.index_select(0, rows)               # (N, D)
            y, _ = expert(xb)                          
            weights = topKExpertWeights[rows, cols]    # (N,)
            weights = weights.view(-1, 1)
            y = y * weights
            output.index_add_(0, rows, y)

        moeResult = self._calcAuxiliaryLoss(routerProbabilities, topKExpertIndices)
        output = MoEBlockExitFunc.apply(output, self.config.epGroup.ptGroup())
        return output.view(B, T, D), moeResult
    
    def _calcAuxiliaryLoss(self, routerProbabilities, topKExpertIndices):

        assert len(routerProbabilities.shape) == 2
        BT, nExperts = routerProbabilities.shape 
        BTk = BT * self.topK

        P = routerProbabilities.mean(dim = 0)
        F = self._calcExpertLoads(topKExpertIndices) / BTk     # (nExperts,)
        loss = nExperts * (P * F).sum()
        return MoEResult(loss, P.detach(), F.detach())
    
    def _calcExpertLoads(self, topKExpertIndices):

        nExperts = self.config.nExperts
        expertMask = torch.nn.functional.one_hot(topKExpertIndices.view(-1), nExperts).float().sum(dim = 0)
        return expertMask
    
def makeDPMoE(config, epGroup, srcModule = None):

    if epGroup.valid():
        toEPConfig(config, epGroup)
        return DPMoE(config, srcModule)
    
    else:
        moe = MoE(config)
        if srcModule:
            moe.load_state_dict(srcModule.state_dict())
        return moe
