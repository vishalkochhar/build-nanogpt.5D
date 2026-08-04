import torch
from vtb.t.Transformer import DropoutSchedule
from . import PipelineParallelism as PP
from . import DPTransformer
from vtb.t import GPT, Transformer
import pdb
from torch.nn.parallel import DistributedDataParallel as DDP
import os

class DPGPT(torch.nn.Module):

    def __init__(self, inputModule, outputModule, transformerModule):

        super().__init__()
        self.inputModule = inputModule
        self.outputModule = outputModule
        self.transformerModule = transformerModule

    def forward(self, x, mask = True):

        x = self.inputModule(x)
        x, meanAuxLoss = self.transformerModule(x, mask)
        x = self.outputModule(x)
        return x, meanAuxLoss


def makeDPGPT_(groups, inputModule, outputModule, nAttentionModules, 
            numHeads, headDim, ffMaker, 
            dropoutSchedule = DropoutSchedule(), 
            srcTransformer = None):

    dpTransformer = DPTransformer.DPTransformer(groups, nAttentionModules, 
                numHeads, headDim, ffMaker, dropoutSchedule, 
                srcTransformer =  srcTransformer)

    pipelineGroup = groups["pp"]
    dpGroup = groups["dp"]
    if len(pipelineGroup) > 1:

        isLast = pipelineGroup.myPos() == len(pipelineGroup) - 1
        isFirst = pipelineGroup.myPos() == 0

        if not isFirst:
            inputModule = torch.nn.Identity()
        if not isLast:
            outputModule = torch.nn.Identity()

    gpt = DPGPT(inputModule, outputModule, dpTransformer)

    # Encountered complications with DDP when using PP. 
    # So, use PyTorch's DDP only if there is no PP.
    if len(pipelineGroup) == 1 and len(dpGroup) > 1:
        
        if torch.cuda.is_available():
            localRank = int(os.environ.get("LOCAL_RANK"))
            gpt = gpt.cuda(localRank)
            gpt = DDP(gpt, device_ids=[localRank], find_unused_parameters=False, process_group = dpGroup.ptGroup())
        else:
            gpt = DDP(gpt, find_unused_parameters=False, process_group = dpGroup.ptGroup())

    pp = PP.pipeline(gpt, groups)   # gpt is wrapped inside of PP_* module
    return pp
        
def makeDPGPTWithPP(groups, inputModule, outputModule, nAttentionModules, 
            numHeads, headDim, ffMaker, 
            dropoutSchedule = DropoutSchedule(), 
            srcTransformer = None):
    
    isDistributed = groups["tp"].valid()
    if isDistributed:

        return makeDPGPT_(groups, inputModule, outputModule, nAttentionModules, 
            numHeads, headDim, ffMaker, 
            dropoutSchedule, srcTransformer = srcTransformer)

    else:

        transformer = Transformer.Transformer(nAttentionModules, 
            numHeads, headDim, dropoutSchedule = dropoutSchedule, ffMaker = ffMaker, 
            srcTransformer = srcTransformer)
        gpt = GPT.GPT(inputModule, outputModule, transformer)
        return PP.pipeline(gpt, groups)
