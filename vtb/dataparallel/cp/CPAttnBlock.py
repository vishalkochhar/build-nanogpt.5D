import torch
from . import CPUtil as cp
import pdb
from vtb.dataparallel import Group

class CPEnterBlock(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, cpGroup):

        ctx.cpGroup = cpGroup
        if len(cpGroup) == 1 or not ctx.cpGroup.valid():
            return x
        
        myPos = cpGroup.myPos()
        x = cp.zigZagPartition(x, myPos, len(cpGroup))
        return x

    @staticmethod
    def backward(ctx, grad):

        if len(ctx.cpGroup) == 1 or not ctx.cpGroup.valid():
            return grad, None

        # grad.shape: (B, T//N, D)
        B, T_N, D = grad.shape
        nGPUs = len(ctx.cpGroup)
        allGrads = [torch.empty_like(grad) for _ in range(nGPUs)]
        torch.distributed.all_gather(allGrads, grad, group = ctx.cpGroup.ptGroup())
        outGrad = torch.empty(B, T_N * nGPUs, D, device = grad.device)
        for i in range(nGPUs):
            cp.zigZagScatter(outGrad, allGrads[i], i, nGPUs)

        return outGrad, None

class CPExitBlock(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, cpGroup):

        ctx.cpGroup = cpGroup
        if len(cpGroup) == 1 or not ctx.cpGroup.valid():
            return x

        B, T_N, D = x.shape
        nGPUs = len(cpGroup)
        xList = [torch.empty_like(x) for _ in range(nGPUs)]
        torch.distributed.all_gather(xList, x, group = cpGroup.ptGroup())
        fullX = torch.empty(B, T_N * nGPUs, D).to(x.device)
        for i in range(nGPUs):
            cp.zigZagScatter(fullX, xList[i], i, nGPUs)
        return fullX

    @staticmethod
    def backward(ctx, grad):

        if len(ctx.cpGroup) == 1 or not ctx.cpGroup.valid():
            return grad, None

        outGrad = cp.zigZagPartition(grad, ctx.cpGroup.myPos(), len(ctx.cpGroup))
        return outGrad, None 


class CPLossAllReduceFunc(torch.autograd.Function):

    @staticmethod
    def forward(ctx, loss, cpGroup):
        ctx.cpGroup = cpGroup
        if len(cpGroup) == 1 or not ctx.cpGroup.valid():
            return loss
        torch.distributed.all_reduce(loss, torch.distributed.ReduceOp.AVG, group = cpGroup.ptGroup())
        return loss
    
    @staticmethod
    def backward(ctx, outGrad):

        # In forward(), we said L = (L1 + L2 + ... + LN) / N
        
        return outGrad /len(ctx.cpGroup), None