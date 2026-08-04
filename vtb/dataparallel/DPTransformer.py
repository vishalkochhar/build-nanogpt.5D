import torch
from . import DPAttentionModule
from vtb.t.ShortcutModules import PreLayerNormModule
from vtb.t.Transformer import DropoutSchedule, Transformer
import pdb
from . import Group

class DPTransformer(torch.nn.Module):

    def __init__(self, groups, nAttentionModules, 
                 numHeads, headDim, ffMaker, 
                 dropoutSchedule = DropoutSchedule(), 
                 bias = False,
                 srcTransformer = None):
                 

        super().__init__()

        self.groups = groups

        fullDim = headDim * numHeads
        attnConfig = DPAttentionModule.Config()
        attnConfig.embeddingDim = fullDim
        attnConfig.numHeads = numHeads
        attnConfig.useBias = bias

        tpGroup, cpGroup, ppGroup = groups["tp"], groups["cp"], groups["pp"]
        self.attnBlockIndices = Group.assignedModuleIndices(ppGroup, nAttentionModules)

        attnModules = torch.nn.ModuleList()
        ffs = torch.nn.ModuleList()

        for idx in self.attnBlockIndices:

            srcAttnBlock = None if srcTransformer is None else srcTransformer.attnBlock(idx)
            srcAttnBlockModule = srcAttnBlock.module if srcAttnBlock else None
            attnModule = DPAttentionModule.DPMultiHeadAttention(tpGroup, cpGroup, attnConfig, srcAttnBlockModule)
            attnModules.append(self._preLayerNormModule(attnModule, fullDim, dropoutSchedule.attnBlockDropoutRate, srcAttnBlock))

            srcFFBlock = None if srcTransformer is None else srcTransformer.ffBlock(idx)
            ff = ffMaker(layerIdx = idx, srcModule = srcFFBlock.module if srcFFBlock else None)
            ffs.append(self._preLayerNormModule(ff, fullDim, dropoutSchedule.ffBlockDropoutRate, srcFFBlock))

        self.attentionModules = attnModules
        self.feedForwardModules = ffs


    def forward(self, x, mask = None):

        auxResults = []
        for attn, ff in zip(self.attentionModules, self.feedForwardModules):

            x, _ = attn(x, mask)
            x, auxResult = ff(x)
            auxResults.append(auxResult)

        return x, self._meanAuxLoss(auxResults)
    
    def reduceGrads(self, avg):

        # Recall that the sequence is split in CP. So we need to sync gradients
        # across the CP group.

        cpGroup = self.groups["cp"]
        if len(cpGroup) > 1:
            for attnShortcut in self.attentionModules:
                Group.reduceGrads(attnShortcut.module, cpGroup, avg = avg)
                Group.reduceGrads(attnShortcut.layerNorm, cpGroup, avg = avg)

            for ffShortcut in self.feedForwardModules:
                Group.reduceGrads(ffShortcut.module, cpGroup, avg = avg)
                Group.reduceGrads(ffShortcut.layerNorm, cpGroup, avg = avg)

    def _meanAuxLoss(self, auxResults):

        loss = 0
        for auxResult in auxResults:
            loss += auxResult.loss
        return loss / len(auxResults)
    
    def _preLayerNormModule(self, module, fullDim, dropoutRate, srcPreLayerBlock):

        lnModule =  PreLayerNormModule(module, fullDim, dropoutRate)
        if srcPreLayerBlock is not None:
            lnModule.layerNorm.load_state_dict(srcPreLayerBlock.layerNorm.state_dict())

        return lnModule
    
    def numModules(self):

        return len(self.feedForwardModules)   
     
    def moeLayerIndices(self):
        layers = []
        for idx, ff in enumerate(self.feedForwardModules):
            if ff.module.isMoE():
                layers.append(idx)

        return layers

    def registerAuxResultsHookFn(self, hookFunc):

        hookHandles = []
        for ff in self.feedForwardModules:
            if ff.module.isMoE():
                h = ff.module.register_forward_hook(hookFunc)
                hookHandles.append(h)
        return hookHandles
    
def makeDPTransformer(groups, nAttentionModules, 
                 numHeads, headDim, ffMaker, 
                 dropoutSchedule = DropoutSchedule(), 
                 bias = False,
                 srcTransformer = None):
                 
    
    isDistributed = groups["tp"].valid() and (len(groups["tp"]) > 1 or len(groups["cp"]) > 1 or len(groups["pp"]) > 1)
    if isDistributed:
        return DPTransformer(groups, nAttentionModules, numHeads, headDim, ffMaker = ffMaker,
                            dropoutSchedule = dropoutSchedule,
                            bias = bias,
                            srcTransformer = srcTransformer)
    else:
        return Transformer(nAttentionModules, numHeads, headDim, 
                           dropoutSchedule = dropoutSchedule, 
                           ffMaker = ffMaker, 
                           bias = bias,
                           srcTransformer = srcTransformer)
    
