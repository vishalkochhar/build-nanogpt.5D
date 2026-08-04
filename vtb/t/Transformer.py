import torch
import pdb
from .ShortcutModules import PreLayerNormModule

def createUpperTriangularMask(size):
    
    mask = torch.triu(torch.ones(size, size), diagonal = 1).bool()
    return mask

class DropoutSchedule:

    def __init__(self, attnScoresDropoutRate = None, attnBlockDropoutRate = None, ffBlockDropoutRate = None):

        self.attnScoresDropoutRate = attnScoresDropoutRate
        self.attnBlockDropoutRate = attnBlockDropoutRate
        self.ffBlockDropoutRate = ffBlockDropoutRate

class MultiHeadAttentionBase(torch.nn.Module):

    def __init__(self, nHeads, headDim, dropOutRate = None, bias = False):

        super().__init__()
        self.nHeads = nHeads
        self.headDim = headDim

        if dropOutRate is not None:
            self.dropOut = torch.nn.Dropout(dropOutRate)
        else:
            self.dropOut = torch.nn.Identity()

    def _calcContextVec(self, q, k, v, mask):
        assert q.shape == k.shape == v.shape
        B, T, D = q.shape

        # mask = None means no mask is applied; 
        # mask = True means apply causal mask;
        # Otherwise apply the supplied mask.

        if mask is not None:
            if type(mask) == bool:
                mask = createUpperTriangularMask(T).to(q.device)
            assert mask.shape[-1] == mask.shape[-2]    # (T, T)

        headDim = self.headDim
        assert D / self.nHeads == headDim
        assert mask is None or T <= mask.shape[1]

        q = q.view(B, T, self.nHeads, headDim).transpose(1, 2)    # (B, T, n, D) -> (B, n, T, D)
        k = k.view(B, T, self.nHeads, headDim).transpose(1, 2)
        v = v.view(B, T, self.nHeads, headDim).transpose(1, 2)

        attn = q @ k.transpose(2, 3)    # (B, n, T, T)
        attn *= headDim ** -0.5

        if mask is not None:

            assert mask.ndim >=2 and mask.ndim <= 4  # (T, T), (B, T, T), (B, nHeads, T, T)

            if mask.ndim == 2:
                mask = mask.unsqueeze(dim = 0).unsqueeze(dim = 0).expand(B, self.nHeads, -1, -1)
            elif mask.ndim == 3:  # (B, T, T)
                mask = mask.unsqueeze(dim = 1).expand(B, self.nHeads, -1, -1)

            mask = mask[:, :, 0:T, 0:T]
            attn.masked_fill_(mask, -torch.inf)

        attn = torch.softmax(attn, dim = -1)

        # Softmax on a row corresponding to pad tokens will be a softmax on zeros, and 
        # will produce nans. So, overwrite again with zeros.
        attn = torch.nan_to_num(attn, nan=0.0)
        attn = self.dropOut(attn)
        contextVec = attn @ v    # (B, n, T, D)
        contextVec = contextVec.transpose(1, 2).contiguous().view(B, T, -1)
        return contextVec
    
    def forward(self, q, k, v, mask):

        contextVec = self._calcContextVec(q, k, v, mask)
        return contextVec
    
class MultiHeadAttention(torch.nn.Module):

    def __init__(self, nHeads, headDim, dropOutRate = None, bias = False):

        super().__init__()
        self.base = MultiHeadAttentionBase(nHeads, headDim, dropOutRate, bias)
        fullDim = nHeads * headDim
        self.wq = torch.nn.Linear(fullDim, fullDim, bias = bias)
        self.wk = torch.nn.Linear(fullDim, fullDim, bias = bias)
        self.wv = torch.nn.Linear(fullDim, fullDim, bias = bias)
        self.c_proj = torch.nn.Linear(fullDim, fullDim, bias = bias)

    def forward(self, x, mask = True):

        q, k, v = self.wq(x), self.wk(x), self.wv(x)

        # Since both the attention and FF/MoE blocks pass through ShortcutModules.PrelayerNorm, 
        # they should have the same return signature
        auxResult = None  
        contextVec = self.base(q, k, v, mask)
        contextVec = self.c_proj(contextVec)
        return contextVec, auxResult
    
class Transformer(torch.nn.Module):

    def __init__(self, nAttentionModules, nHeads, headDim, 
                 AttentionModuleType = MultiHeadAttention, 
                 ShortcutModuleType = PreLayerNormModule, 
                 dropoutSchedule = DropoutSchedule(),
                 ffMaker = None,
                 bias = False,
                 srcTransformer = None):

        super().__init__()
        
        self.attentionModules = torch.nn.ModuleList()
        self.feedForwardModules = torch.nn.ModuleList()
        fullDim = nHeads * headDim

        for k in range(nAttentionModules):

            attnModule = AttentionModuleType(nHeads, headDim, dropoutSchedule.attnScoresDropoutRate, bias = bias)
            attnShortcutModule = ShortcutModuleType(attnModule, fullDim, dropoutSchedule.attnBlockDropoutRate)
            self.attentionModules.append(attnShortcutModule)

            feedForwardModule = ffMaker(layerIdx = k)
            ffShortcutModule = ShortcutModuleType(feedForwardModule, fullDim, dropoutSchedule.ffBlockDropoutRate)
            self.feedForwardModules.append(ffShortcutModule)

            if srcTransformer:

                attnShortcutModule.load_state_dict(srcTransformer.attnBlock(k).state_dict())
                ffShortcutModule.load_state_dict(srcTransformer.ffBlock(k).state_dict())


    def forward(self, x, mask = True):

        auxResults = []
        for attn, ff in zip(self.attentionModules, self.feedForwardModules):

            x, _ = attn(x, mask)
            x, auxResult = ff(x)
            auxResults.append(auxResult)

        return x, self._meanAuxLoss(auxResults)
        
    def attnBlock(self, idx):
        return self.attentionModules[idx]

    def attnModule(self, idx):
        return self.attnBlock(idx).module

    def ffBlock(self, idx):
        return self.feedForwardModules[idx]

    def ffModule(self, idx):
        return self.ffBlock(idx).module
        
    def numModules(self):

        return len(self.feedForwardModules)
    
    def moeLayerIndices(self):
        layers = []
        for idx, ff in enumerate(self.feedForwardModules):
            if ff.module.isMoE():
                layers.append(idx)

        return layers
    
    def _meanAuxLoss(self, auxResults):

        loss = 0
        for auxResult in auxResults:
            loss += auxResult.loss
        return loss / len(auxResults)
    
    def registerAuxResultsHookFn(self, hookFunc):

        hookHandles = []
        for ff in self.feedForwardModules:
            if ff.module.isMoE():
                h = ff.module.register_forward_hook(hookFunc)
                hookHandles.append(h)
        return hookHandles
    
    def _getSrcAttnModule(self, srcTransformer, idx):
        if srcTransformer:
            return srcTransformer.attnModule(idx)
        else:
            return None

    def _getSrcFFModule(self, srcTransformer, idx):
        if srcTransformer:
            return srcTransformer.ffModule(idx)
        else:
            return None
