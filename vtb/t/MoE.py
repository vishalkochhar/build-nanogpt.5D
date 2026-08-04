import torch
from dataclasses import dataclass
from .FeedForward import FeedForwardA
import pdb

def strTensor(tensor, name):
    s = f"{name} = ["
    for elem in tensor:
        s += f"{elem.item():.02f}, "
    s += "], "
    return s

@dataclass
class MoEConfig:

    embeddingDim:          int = 64    
    nSharedExperts :       int = 0
    nExperts:              int = 4
    topK:                  int = 2
    
    sharedExpansionFac:    float = None
    expansionFac:          float = 0.25

class MoEResult:

    def __init__(self, loss, P, F):

        self.loss = loss
        self.P = P.detach()
        self.F = F.detach()
        self.iterations = 1

    def add(self, result2):

        self.loss  += result2.loss
        self.P     += result2.P
        self.F     += result2.F
        self.iterations += 1

    def isMoE(self):
        return True
    
    def detach(self):
        return MoEResult(self.loss.detach(), self.P, self.F)

    def stats(self, layerIdx):

        loss = self.loss / self.iterations
        P = self.P / self.iterations
        F = self.F / self.iterations

        s =  f"        [Layer {layerIdx}] Aux_Loss = {loss.item() : .03f}"
        s += " | " + strTensor(P, "[P]")
        s += " | " + strTensor(F, "[F]")
        return s


class MoE(torch.nn.Module):

    def __init__(self, config):

        super().__init__()

        self.topK = config.topK
        sharedExpansionFac = config.sharedExpansionFac or config.expansionFac
        sharedExperts = [FeedForwardA(config.embeddingDim, sharedExpansionFac) for _ in range(config.nSharedExperts)]
        experts = [FeedForwardA(config.embeddingDim, config.expansionFac) for _ in range(config.nExperts)]
        
        self.sharedExperts = torch.nn.ModuleList(sharedExperts)
        self.experts = torch.nn.ModuleList(experts)
        self.router = torch.nn.Linear(config.embeddingDim, config.nExperts, bias = False)
        self.nExperts = len(self.experts)

    def isMoE(self):

        return True

    def forward(self, x):
    
        B, T, D = x.shape
        routerLogits = self.router(x)
        routerLogits = routerLogits.view(B*T, self.nExperts)
        routerProbabilities = torch.softmax(routerLogits, dim = -1)

        topKExpertWeights, topKExpertIndices = torch.topk(routerProbabilities, k = self.topK, dim = -1)
        topKExpertWeights = topKExpertWeights / topKExpertWeights.sum(dim = -1, keepdim = True)
        x = x.view(B * T, -1)
        output = torch.zeros_like(x)

        for idx, expert in enumerate(self.experts):
            rows, cols = torch.where(topKExpertIndices == idx)
            if len(rows) == 0:
                continue
            xb = x.index_select(0, rows)               # (N, D)
            y, _ = expert(xb)                          
            weights = topKExpertWeights[rows, cols]    
            weights = weights.view(-1, 1)
            y = y * weights
            output.index_add_(0, rows, y)

        for expert in self.sharedExperts:
            y, _ = expert(x)
            output += y

        moeResult = self._calcAuxiliaryLoss(routerProbabilities, topKExpertIndices)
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

        nExperts = self.nExperts
        expertMask = torch.nn.functional.one_hot(topKExpertIndices.view(-1), nExperts).float().sum(dim = 0)
        return expertMask


# Register MOEStats as a hook handler with torch.nn.Module
class MoEStatsHookFunc:

    def __init__(self, transformer):

        self.hookHandles = transformer.registerAuxResultsHookFn(self)
        self.moeLayersIndices = transformer.moeLayerIndices()
        self.currentAuxResults = []
        self.auxResultsSum = None

    def clear(self):
        for h in self.hookHandles:
            h.remove()
        self.hookHandles = []
        self.currentAuxResults = []

    def _updateAuxResultsSum(self):

        if self.auxResultsSum is None:
            self.auxResultsSum = self.currentAuxResults
        else:
            for r1, r2 in zip(self.auxResultsSum, self.currentAuxResults):
                r1.add(r2)

    def __call__(self, _module, _moduleIn, moduleOut):

        _x, auxResult = moduleOut
        self.currentAuxResults.append(auxResult.detach())

        if len(self.currentAuxResults) % len(self.moeLayersIndices) == 0:
            self._updateAuxResultsSum()
            self.currentAuxResults = []

    def printStats(self, file):
        if self.auxResultsSum is None:
            return

        for idx, result in enumerate(self.auxResultsSum):
            s = result.stats(self.moeLayersIndices[idx])
            print(s, file = file)
        


        
