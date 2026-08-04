import torch
import pdb

class TPEnterBlock(torch.autograd.Function):

    # Enter the TP block through ColumnParallelism

    @staticmethod
    def forward(ctx, x, tpGroup):
        ctx.tpGroup = tpGroup
        return x
    
    @staticmethod
    def backward(ctx, grad):
        gradOut = grad.clone()
        torch.distributed.all_reduce(gradOut, op=torch.distributed.ReduceOp.SUM, group = ctx.tpGroup.ptGroup())
        return gradOut, None

class TPExitBlock(torch.autograd.Function):

    #------------------------------------------------------
    # Exit the TP block from Row Parallelism.
    # No SP in this version. Do all_reduce.
    #------------------------------------------------------

    @staticmethod
    def forward(ctx, x, tpGroup):

        x_copy = x.clone()
        torch.distributed.all_reduce(x_copy, op = torch.distributed.ReduceOp.SUM, group = tpGroup.ptGroup())
        return x_copy
    
    @staticmethod
    def backward(ctx, grad):
        return grad, None

class ColumnParallelLinearModule(torch.nn.Module):

    def __init__(self, inDim, outDim, useBias, tpGroup, srcModule = None):

        super().__init__()
        numPartitions = len(tpGroup)
        assert outDim % numPartitions == 0
        outDimPerModule = outDim // numPartitions
        
        self.module = torch.nn.Linear(inDim, outDimPerModule, bias = useBias)
        self.tpGroup = tpGroup

        if srcModule is not None:
            self._copyWeights(tpGroup.myPos(), outDimPerModule, srcModule)


    def forward(self, x):

        if len(self.tpGroup) > 1:
            x = TPEnterBlock.apply(x, self.tpGroup)
        x = self.module(x)
        return x
    
    def _copyWeights(self, myPosInGroup, outDimPerModule, srcModule):

        startIdx = myPosInGroup * outDimPerModule
        endIdx = startIdx + outDimPerModule
        mySlice = slice(startIdx, endIdx)
        self.module.weight.data = srcModule.weight[mySlice, :]
        assert torch.allclose(self.module.weight, srcModule.weight[mySlice, :])

        if self.module.bias is not None:
            self.module.bias.data = srcModule.bias[mySlice]
            assert torch.allclose(self.module.bias, srcModule.bias[mySlice])

class RowParallelLinearModule(torch.nn.Module):

    def __init__(self, inDim, outDim, useBias, tpGroup, srcModule = None):

        super().__init__()
        numPartitions = len(tpGroup)
        assert inDim % numPartitions == 0
        inDimPerModule = inDim // numPartitions
        
        # useBias: We want to add bias vector only once. So, we will make it live on one GPU
        myPos = tpGroup.myPos()
        useBias = useBias and myPos == 0
        self.module = torch.nn.Linear(inDimPerModule, outDim, bias = useBias)
        self.tpGroup = tpGroup

        if srcModule is not None:
            self._copyWeights(myPos, inDimPerModule, srcModule)

    def forward(self, x):

        x = self.module(x)
        if len(self.tpGroup) > 1:
            x = TPExitBlock.apply(x, self.tpGroup)
        return x
    
    def _copyWeights(self, myPosInGroup, inDimPerModule, srcModule):

        startIdx = myPosInGroup * inDimPerModule
        endIdx = startIdx + inDimPerModule
        mySlice = slice(startIdx, endIdx)
        self.module.weight.data = srcModule.weight[:, mySlice]
        assert torch.allclose(self.module.weight, srcModule.weight[:, mySlice])

        if self.module.bias is not None and self.tpGroup.myPos() == 0:
            self.module.bias = srcModule.bias
            assert torch.allclose(self.module.bias, srcModule.bias)
