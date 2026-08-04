import torch
import pdb
from vtb.dataparallel import DPGPT
from vtb.t import Transformer
from vtb.t import InitWeights
from vtb.dataparallel.cp.CPUtil import zigZagPartition

class InputModule(torch.nn.Module):

    def __init__(self, vocabSize, embeddingDim, maxSeqLen, groups):
        
        super().__init__()
        self.emb = torch.nn.Embedding(vocabSize, embeddingDim)
        self.posEmb = torch.nn.Embedding(maxSeqLen, embeddingDim)
        self.cpGroup = groups["cp"]

    def forward(self, x):

        T = x.shape[1]

        cpSize = len(self.cpGroup)
        if cpSize > 1:

            # x = (B, T); Partition x along the T dimension
            zigZagPositions = torch.arange(self.cpGroup.myPos(), T, cpSize, device = x.device)
            x = zigZagPartition(x, self.cpGroup.myPos(), cpSize)
            x = self.emb(x)  + self.posEmb(zigZagPositions)

        else:
            
            positions = torch.arange(T, device = x.device)
            x = self.emb(x)  + self.posEmb(positions)

        return x

class OutputModule(torch.nn.Module):

    def __init__(self, embeddingDim, vocabSize):

        super().__init__()
        self.layerNorm = torch.nn.LayerNorm(embeddingDim)
                
        # Unlike Transformer c_proj, the projection below doesn't project
        # to the residual stream. So, its initWeight will not be like c_proj
        # of transformers.
        self.proj = torch.nn.Linear(embeddingDim, vocabSize)

    def forward(self, x):

        # x, (B, T, D) is the output from the transformer module
        x = self.proj(self.layerNorm(x))
        return x
    
class Model(torch.nn.Module):

    def __init__(self, groups, vocabSize, nAttentionModules, 
                 nHeads, headDim, maxSeqLen, 
                 dropoutSchedule = Transformer.DropoutSchedule(), 
                 ffMaker = None, initWeights = True):
        
        super().__init__()
        embeddingDim = nHeads * headDim
        inputModule = InputModule(vocabSize, embeddingDim, maxSeqLen, groups)
        outputModule = OutputModule(embeddingDim, vocabSize)
        self.cpGroup = groups["cp"]

        self.ppGPT = DPGPT.makeDPGPTWithPP(groups, inputModule, outputModule,
                        nAttentionModules, nHeads, headDim, ffMaker = ffMaker, 
                        dropoutSchedule = dropoutSchedule)
        if initWeights:
            InitWeights.initModuleWeights(self, nAttentionModules)

    def forward(self, x, targetIds, mask, outputProcessor):
        assert len(x.shape) == 2   # (B, T)
        cpSize = len(self.cpGroup)
        if cpSize > 1 and targetIds is not None:
            targetIds = zigZagPartition(targetIds, self.cpGroup.myPos(), cpSize)
        self.ppGPT(x, targetIds, mask, outputProcessor)

    def transformerModule(self):
        
        if isinstance(self.ppGPT.model, torch.nn.parallel.DistributedDataParallel):
            return self.ppGPT.model.module.transformerModule
        else:
            return self.ppGPT.model.transformerModule

