import torch
from .FeedForward import FeedForwardA
from . import MoE
import pdb


def formatMoELayers(moeLayers):
    if moeLayers is None or (type(moeLayers) == str and moeLayers == "") or (type(moeLayers) == list and moeLayers == []):
        return []
    elif type(moeLayers) == str and moeLayers == "*":
        return range(0, 1000_000_000)
    elif type(moeLayers) == list:
        return moeLayers
    else:
        s = f"FFMaker Warning: incorrect format for moeLayers: '{moeLayers}'"
        print(s)
        raise RuntimeError(s)

class FFMaker:

    def __init__(self, embeddingDim, linearExpansionFac, moeLayers, moeConfig, bias = False):

        self.embeddingDim = embeddingDim
        self.linearExpansionFac = linearExpansionFac
        self.moeConfig = moeConfig
        self.moeLayers = formatMoELayers(moeLayers)
        self.bias = bias


    def __call__(self, layerIdx, srcModule = None):

        if layerIdx in self.moeLayers:
            return MoE.MoE(self.moeConfig)
        else:
            return FeedForwardA(dim = self.embeddingDim, expansionFac = self.linearExpansionFac, srcModule = srcModule, bias = self.bias)
        
