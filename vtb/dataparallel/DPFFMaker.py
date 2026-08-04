import torch
from vtb.dataparallel import DPFeedForward, DPMoE
from vtb.t.FFMaker import formatMoELayers

class DPFFMaker:

    def __init__(self, groups, embeddingDim, linearExpansionFac, moeLayers, moeConfig, bias = False):

        self.embeddingDim = embeddingDim
        self.linearExpansionFac = linearExpansionFac
        self.moeConfig = moeConfig
        self.groups = groups
        self.moeLayers = formatMoELayers(moeLayers)
        self.bias = bias

    def __call__(self, layerIdx, srcModule = None):

        if layerIdx in self.moeLayers:
            return DPMoE.makeDPMoE(config = self.moeConfig, epGroup = self.groups["ep"])
        else:
            return DPFeedForward.DPFeedForward(tpGroup = self.groups["tp"], dim = self.embeddingDim, expansionFac = self.linearExpansionFac, useBias = self.bias)
        
        
