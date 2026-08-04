import torch
from collections import deque
import pdb
import time
import torch.distributed as dist
from vtb.dataparallel.cp.CPAttnBlock import CPLossAllReduceFunc

# 1F1B strategy

class ExitPPBlock(torch.autograd.Function):

    @staticmethod
    def forward(ctx, mx, auxLoss):

        ctx.xShape = mx.shape
        mx = torch.cat([mx.view(-1), auxLoss.unsqueeze(0)])  # Flatten and combine
        return mx
    
    @staticmethod
    def backward(ctx, grad):
        
        outGrads = grad.clone()
        dLdX = outGrads[0:-1].view(ctx.xShape)
        dLdAux = outGrads[-1]
        return dLdX, dLdAux


# Entering into a new PP block
class EnterPPBlock(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, mxShape):

        # Received a flattened tensor from the previous rank. Retrieve
        # from it a microbatch mx, and auxLoss. 

        mx, auxLoss = x[0:-1].reshape(mxShape), x[-1]
        return mx, auxLoss
    
    @staticmethod
    def backward(_ctx, dLdx, dLdAuxLoss):
        
        # Two input grads, because there were two outputs in forward.

        grad = torch.cat([dLdx.view(-1), dLdAuxLoss.unsqueeze(0)])
        return grad, None
    
def maskChunks(mask, worldSize):

    # mask = None means no mask is applied; 
    # mask = True means apply causal mask;
    # Otherwise apply the supplied mask.

    totalChunks = 2 * worldSize
    if mask is None:
        return [None] * totalChunks
    elif type(mask) == bool:
        return [True] * totalChunks
    elif mask.ndim == 2 or mask.shape[0] == 1:  # (T, T), (1, ..., T, T)
        return [mask] * totalChunks
    else:  # (B != 1, ..., T, T)
        assert mask.shape[0] % totalChunks == 0
        mChunks = torch.chunk(mask, totalChunks, dim = 0)    
        return mChunks
    
def checkOutputProcessorAttribs(outputProcessor):

    requiredAttribs = ["embeddingDim"]
    for attrib in requiredAttribs:
        if not hasattr(outputProcessor, attrib):
            raise Exception(f"OutputProcessor passed to PipelineParallelism must have members {requiredAttribs}")

class PP_Front(torch.nn.Module):

    def __init__(self, model, groups):

        super().__init__()
        self.model = model
        self.groups = groups
        self.ppGroup = groups["pp"]
        self.nGPUs = len(self.ppGroup)
        self.nextRank = self.ppGroup.rankOf(self.ppGroup.myPos() + 1) if self.nGPUs > 1 else 0
        self.processedMicroBatches = deque()

    def _broadcastInputShape(self, B, T, device):

        shape = torch.tensor([B, T], dtype = torch.long, device = device)
        dist.broadcast(shape, src = self.ppGroup.myRank(), group = self.ppGroup.ptGroup())        

    def forward(self, x, y, mask, outputProcessor):

        if self.nGPUs == 1:
            x, auxLoss = self.model(x, mask)

            loss = outputProcessor(x, y, auxLoss)
            if loss is not None and loss.grad_fn:  # No grad_fn during eval

                # With CP and PP, I have chopped the input both along the batch and T dimensions.
                loss = CPLossAllReduceFunc.apply(loss, self.groups["cp"])  
                loss.backward()
            return

        checkOutputProcessorAttribs(outputProcessor)
        B, T = x.shape[0], x.shape[1]
        assert B % (2 * self.nGPUs) == 0
        self._broadcastInputShape(B, T, x.device)

        self.mbSize = B // (2 * self.nGPUs)

        xChunks = torch.chunk(x, 2 * self.nGPUs, dim = 0)
        mChunks = maskChunks(mask, self.nGPUs)

        self._warmupPhase(xChunks, mChunks)
        self._steadyPhase(xChunks, mChunks)
        self._cooldownPhase()
    
    def _training(self):

        return self.model.training
    
    def _saveSendInfo(self, my, hSend):

        my_ = my if self._training() else None
        self.processedMicroBatches.append((my_ , hSend))

    def _warmupPhase(self, xChunks, mChunks):

        group = self.ppGroup.ptGroup()
        for i in range(self.nGPUs - 1 - self.ppGroup.myPos()):

            mx = xChunks[i]
            my, auxLoss = self.model(mx, mChunks[i])
            my = ExitPPBlock.apply(my, auxLoss)

            sendOp = dist.P2POp(dist.isend, my, peer = self.nextRank, group = group)
            reqs = dist.batch_isend_irecv([sendOp])
            self._saveSendInfo(my, reqs[0])

    def _steadyPhase(self, xChunks, mChunks):

        # 1F1B phase
        group = self.ppGroup.ptGroup()

        for i in range(self.nGPUs - 1 - self.ppGroup.myPos(), self.nGPUs * 2):
            
            mx = xChunks[i]
            my, auxLoss = self.model(mx, mChunks[i])
            my = ExitPPBlock.apply(my, auxLoss)
            sendOp = dist.P2POp(dist.isend, my, peer = self.nextRank, group = group)
            p2pOps = [sendOp]
            
            if self._training():
                grad = torch.empty_like(self.processedMicroBatches[0][0])
                recvOp = dist.P2POp(dist.irecv, grad, peer = self.nextRank, group = group)
                p2pOps.append(recvOp)

            reqs = dist.batch_isend_irecv(p2pOps)
            self._saveSendInfo(my, reqs[0] if len(reqs) == 2 else None) # NCCL can potentially combine the two requests into one. In that case, we should wait only once below.

            firstMy, firstSendHandle = self.processedMicroBatches.popleft()
            if firstSendHandle: 
                firstSendHandle.wait()
            
            if self._training():
                reqs[1].wait() if len(reqs) == 2 else reqs[0].wait()   # Wait for the gradient recv to finish
                firstMy.backward(grad)    # Pass through the ExitBlock                                 

    def _cooldownPhase(self):

        while len(self.processedMicroBatches):
            if self._training():
                grad = torch.empty_like(self.processedMicroBatches[0][0])
                recvOp = dist.P2POp(dist.irecv, grad, peer = self.nextRank, group = self.ppGroup.ptGroup())
                reqs = dist.batch_isend_irecv([recvOp])
                hRecv = reqs[0]
            
            my, hSend = self.processedMicroBatches.popleft()
            if hSend:
                hSend.wait() 
            
            if self._training():
                hRecv.wait()
                my.backward(grad)        
        
class PP_MiddleLayers(torch.nn.Module):

    def __init__(self, model, groups):

        super().__init__()

        self.model = model
        self.groups = groups
        self.ppGroup = groups["pp"]
        self.nGPUs = len(self.ppGroup)
        
        assert self.nGPUs > 1
        assert self.ppGroup.myPos() > 0
        
        self.nextRank = self.ppGroup.rankOf(self.ppGroup.myPos() + 1)
        self.prevRank = self.ppGroup.rankOf(self.ppGroup.myPos() - 1)
        self.processedMicroBatches = deque()

    def _training(self):

        return self.model.training
    
    def _device(self):

        return next(iter(self.model.parameters())).device

    def _broadcastInputShape(self, device):

        shape = torch.empty(2, dtype = torch.long, device = device)  # (B, T)
        dist.broadcast(shape, src = self.ppGroup.rankOf(0), group = self.ppGroup.ptGroup())        
        return shape

    def forward(self, _x_unused, _targetIds_unused, mask, outputProcessor):

        # Recall that for the last rank and middle ranks, 
        # their input comes from previous ranks.

        checkOutputProcessorAttribs(outputProcessor)
        B, self.T = self._broadcastInputShape(self._device())

        self.D = outputProcessor.embeddingDim
        assert B % (2 * self.nGPUs) == 0
        self.mbSize = B // (2 * self.nGPUs)
        self.dtype = dtype = torch.float32; self.device = self._device()

        self.sendGradHandles = []

        mChunks = maskChunks(mask, self.nGPUs)
        self._warmupPhase(mChunks)
        self._steadyPhase(mChunks)
        self._cooldownPhase()

        for h in self.sendGradHandles:
            h.wait()

    def _oneForward(self, mask):

        size = self.mbSize * self.T * self.D + 1   # +1 for auxLoss
        recvd_mx = torch.empty(size, dtype = self.dtype, device = self.device)
        group = self.ppGroup.ptGroup()

        recvOp = dist.P2POp(dist.irecv, recvd_mx, peer = self.prevRank, group = group)
        reqs = dist.batch_isend_irecv([recvOp])
        reqs[0].wait()

        recvd_mx.requires_grad = self._training()
        mx, prevAuxLoss = EnterPPBlock.apply(recvd_mx, torch.Size([self.mbSize, self.T, self.D]))
        my, auxLoss = self.model(mx, mask)
        auxLoss = auxLoss + prevAuxLoss
        my = ExitPPBlock.apply(my, auxLoss)

        sendOp  = dist.P2POp(dist.isend, my, peer = self.nextRank, group = group)
        if self._training(): self.processedMicroBatches.append((recvd_mx, my))
        reqs = dist.batch_isend_irecv([sendOp])
        self.sendGradHandles.append(reqs[0])

    def _oneBackward(self):

        grad = torch.empty_like(self.processedMicroBatches[0][1])

        group = self.ppGroup.ptGroup()
        recvOp = dist.P2POp(dist.irecv, grad, peer = self.nextRank, group = group)
        reqs = dist.batch_isend_irecv([recvOp])
        reqs[0].wait()
        recvd_mx, my = self.processedMicroBatches.popleft()
        my.backward(grad)   # Pass through ExitBlock

        sendOp = dist.P2POp(dist.isend, recvd_mx.grad, peer = self.prevRank, group = group)
        reqs = dist.batch_isend_irecv([sendOp])
        self.sendGradHandles.append(reqs[0])

    def _warmupPhase(self, mChunks):

        for i in range(self.nGPUs - 1 - self.ppGroup.myPos()):
            self._oneForward(mChunks[i])

    def _steadyPhase(self, mChunks):

        # 1F1B phase

        for i in range(self.nGPUs - 1 - self.ppGroup.myPos(), self.nGPUs * 2):
            
            self._oneForward(mChunks[i])
            if self._training(): self._oneBackward()

    def _cooldownPhase(self):
        
        if self._training():
            while len(self.processedMicroBatches):
                self._oneBackward()

class PP_Back(torch.nn.Module):

    def __init__(self, model, groups):

        super().__init__()
        self.model = model
        self.groups = groups
        self.ppGroup = groups["pp"]

    def _training(self):

        return self.model.training
    
    def _device(self):

        return next(iter(self.model.parameters())).device
    
    def _broadcastInputShape(self, device):

        shape = torch.empty(2, dtype = torch.long, device = device)  # (B, T)
        dist.broadcast(shape, src = self.ppGroup.rankOf(0), group = self.ppGroup.ptGroup())        
        return shape

    def forward(self, _x_unused, targetIds, mask, outputProcessor):

        # 1F1B
        # Recall that for the last rank and middle ranks, 
        # their input comes from previous ranks.

        nGPUs = len(self.ppGroup)
        assert nGPUs > 1
        prevRank = self.ppGroup.rankOf(self.ppGroup.myPos() - 1)
        mChunks = maskChunks(mask, nGPUs)
        group = self.ppGroup.ptGroup()
        ppSize = len(self.ppGroup)

        B, T = self._broadcastInputShape(self._device())

        checkOutputProcessorAttribs(outputProcessor)
        D = outputProcessor.embeddingDim
        assert B % (2 * nGPUs) == 0
        mbSize = B // (2 * nGPUs)
        size =  mbSize * T * D + 1   # + 1 for auxLoss
        microBatches = [torch.empty(size, dtype = torch.float32, device = self._device()) for _ in range(2 * nGPUs)]

        recvd_mx = microBatches[0]
        recvOp = dist.P2POp(dist.irecv, recvd_mx, peer = prevRank, group = group)
        reqs = dist.batch_isend_irecv([recvOp])
        reqs[0].wait()

        hSends = []
        for i in range(1, 2 * nGPUs + 1):
            
            recvd_mx.requires_grad = self._training()
            mx, prevAuxLoss = EnterPPBlock.apply(recvd_mx, torch.Size([mbSize, T, D]))

            my, auxLoss = self.model(mx, mChunks[i - 1])
            auxLoss = auxLoss + prevAuxLoss
            auxLoss /= len(self.ppGroup)
            if targetIds is None:
                mTargetIds = None    
            else:
                mTargetIds = targetIds[(i-1) * mbSize: (i-1) * mbSize + mbSize, :]  # (mbSize, T)

            loss = outputProcessor(my, mTargetIds, auxLoss)
            if loss is not None and loss.grad_fn:  # No grad_fn during eval

                # With CP and PP, I have chopped the input both along the batch and T dimensions.
                loss = loss / (ppSize * 2)               # loss is the average over a micro-batch. 
                loss = CPLossAllReduceFunc.apply(loss, self.groups["cp"])  
                loss.backward()

            # Batch isend of grad and recv of next micro-batch
            p2pOps = []
            next_mx = None
            recvIdx, sendIdx = -1, -1

            # Recv next microbatch
            if i < 2 * nGPUs:
                next_mx = microBatches[i]
                recvOp = dist.P2POp(dist.irecv, next_mx, peer = prevRank, group = group)
                p2pOps = [recvOp]
                recvIdx = 0

            # Send back grad obtained from backprop
            if self._training():

                sendOp = dist.P2POp(dist.isend, recvd_mx.grad, peer = prevRank, group = group)
                p2pOps.append(sendOp)
                sendIdx = len(p2pOps) - 1

            if p2pOps:  # It can be empty in inference mode (no grad to send back) + last iteration (nothing to receive from the previous batch) 
                reqs = dist.batch_isend_irecv(p2pOps)

            if recvIdx != -1:
                reqs[recvIdx].wait()
            
            # NCCL can combine both the req handles into one
            if sendIdx != -1 and sendIdx < len(reqs):
                hSends.append(reqs[sendIdx])
            
            recvd_mx = next_mx

        for h in hSends:
            h.wait()


def pipeline(module, groups):

    ppGroup = groups["pp"]
    myPos = ppGroup.myPos()

    pp = None
    if myPos == 0:
        pp = PP_Front
    elif myPos == len(ppGroup) - 1:
        pp = PP_Back
    else:
        pp = PP_MiddleLayers
    
    return pp(module, groups)