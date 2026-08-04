import torch
from . import Transformer
import pdb
import numpy as np

class InputModule(torch.nn.Module):

    def __init__(self, vocabDim, embeddingDim, maxTokens, embeddingWeight = 1):
        
        super().__init__()
        self.emb = torch.nn.Embedding(vocabDim, embeddingDim)
        self.posEmb = torch.nn.Embedding(maxTokens, embeddingDim)
        self.embeddingWeight = embeddingWeight

    def forward(self, x):

        T = x.shape[1]
        positions = torch.arange(T).to(x.device)
        x = self.emb(x) * np.sqrt(self.emb.embedding_dim) * self.embeddingWeight + self.posEmb(positions)  # (B, T) + (T) -> (B, T, D) + (T, D)
        return x

class OutputModule(torch.nn.Module):

    def __init__(self, dim):

        super().__init__()
        self.layerNorm = torch.nn.LayerNorm(dim)
                
        # Unlike Transformer c_proj, the projection below doesn't project
        # to the residual stream. So, its initWeight will not be like c_proj
        # of transformers.
        self.proj = torch.nn.Linear(dim, dim)

    def forward(self, x):

        # x is the output from the transformer module
        x = self.proj(self.layerNorm(x))
        return x

class GPT(torch.nn.Module):

    def __init__(self, inputModule, outputModule, transformerModule):

        super().__init__()
        self.inputModule = inputModule
        self.outputModule = outputModule
        self.transformerModule = transformerModule

    def forward(self, x, mask):

        x = self.inputModule(x)
        x, meanAuxLoss = self.transformerModule(x, mask)
        x = self.outputModule(x)
        return x, meanAuxLoss
    