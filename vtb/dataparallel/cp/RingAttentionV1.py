import torch
from . import OnlineSoftmax
from . import CPUtil as cp
import pdb
import torch.distributed as dist

LARGE_NEG = -torch.inf

def _zigZagIndexes(gpuPos, nGPUs, T, device):
    return cp.generateZigZag_SubseqIndexes(gpuPos, nGPUs, T).to(device)

def _getMaskPartition(mask, qIndexes, kIndexes, B, numHeads):

    # mask = None means no mask is applied; 
    # mask = torch.tensor(True) means apply causal mask;
    # Otherwise apply the supplied mask.

    if mask is None:
        return None
    elif mask.ndim == 0:  # torch.tensor(True)
        mask = cp.generateCausalMatrix(qIndexes, kIndexes)
        mask = mask.unsqueeze(dim = 0).unsqueeze(dim = 0).expand(B, numHeads, -1, -1)
        return mask
    else:
        assert mask.ndim >=2 and mask.ndim <= 4  # (T, T), (B, T, T), (B, nHeads, T, T)
        if mask.ndim == 2:
            mask = mask.unsqueeze(dim = 0).unsqueeze(dim = 0).expand(B, numHeads, -1, -1)
        elif mask.ndim == 3:  # (B, T, T)
            mask = mask.unsqueeze(dim = 1).expand(B, numHeads, -1, -1)
        ij = torch.meshgrid(qIndexes, kIndexes, indexing = 'ij')
        return mask[:, :, ij[0], ij[1]]

def _calcAttention(Q, K, scaleFac, mask, sofmax_Max, softmax_logSumExpMinusMax, qPartitionIndex, kPartitionIndex, nGPUs):

    S = Q @ K.transpose(-1, -2) * scaleFac     # (B, nHeads, T//NGpus, T//NGpus)
    Tp = Q.shape[-2]     # (B, nHeads, Tp = T//nGPUs, D)
    T = Tp * nGPUs
    B, numHeads = Q.shape[0], Q.shape[1]

    qIndexes = _zigZagIndexes(qPartitionIndex, nGPUs, T, Q.device)
    kIndexes = _zigZagIndexes(kPartitionIndex, nGPUs, T, Q.device)
    mask = _getMaskPartition(mask, qIndexes, kIndexes, B, numHeads)
    if mask is not None:
        S.masked_fill_(mask, LARGE_NEG)

    logSoftMax = S - sofmax_Max - softmax_logSumExpMinusMax
    A = torch.exp(logSoftMax)  # (B, nHeads, T // NGpus, T // NGpus)
    torch.nan_to_num_(A, 0.0)
    return A

class RingAttention(torch.autograd.Function):
 
    #---------------------------------------------------------------
    # Gemini provides good info on gradients in attention blocks.
    #---------------------------------------------------------------

    @staticmethod
    def forward(ctx, Q, K, V, cpGroup, numHeads, mask, _dist = torch.distributed):

        B, Tp, D = Q.shape  # Tp for T' = T // CP

        Q = Q.view(B, Tp, numHeads, -1).transpose(1, 2).contiguous()
        K = K.view(B, Tp, numHeads, -1).transpose(1, 2).contiguous()
        V = V.view(B, Tp, numHeads, -1).transpose(1, 2).contiguous()
        numHeads = Q.shape[1]

        # mask = None means no mask is applied; 
        # mask = True means apply causal mask;
        # Otherwise apply the supplied mask.
        
        if mask is not None and type(mask) == bool:  # Causal Mask
            mask = torch.tensor(True)
            
        saveForBackward  = [Q, K, V, mask]
        ctx.cpGroup = cpGroup

        nGPUs = len(cpGroup)
        T = Tp * nGPUs
        zigZagIndexes = lambda gpuPos : cp.generateZigZag_SubseqIndexes(gpuPos, nGPUs, T).to(Q.device)
        qIndexes = zigZagIndexes(cpGroup.myPos()).to(Q.device)
        
        accumulator = OnlineSoftmax.TransformerOutputAccumulator()
        onlineSoftmax = OnlineSoftmax.OnlineSoftmax(Q, [accumulator])

        curPos = cpGroup.myPos()
        prevRank = cpGroup.rankOf((curPos - 1) % nGPUs)
        nextRank = cpGroup.rankOf((curPos + 1) % nGPUs)

        # The two buffers in which I will maintain state
        buff_1 = torch.cat([K, V], dim = -1);  buff_2 = torch.empty_like(buff_1)
        buffers = [buff_1, buff_2]
        handles = []
        
        for i in range(nGPUs):

            sendIdx, recvIdx = i % 2, (i + 1) % 2            
            
            if i != nGPUs - 1:

                sendOp = dist.P2POp(dist.isend, buffers[sendIdx], peer = nextRank, group = cpGroup.ptGroup())
                recvOp = dist.P2POp(dist.irecv, buffers[recvIdx], peer = prevRank, group = cpGroup.ptGroup())
                handles = dist.batch_isend_irecv([sendOp, recvOp])       
            
            # Work with K, V that I sent (except for the very last iteration), and not the one I received.
            K, V = torch.chunk(buffers[sendIdx], 2, dim = -1)
            kIndexes = zigZagIndexes((curPos - i) % nGPUs)

            accumulator.setCurrent(V); onlineSoftmax.update(K, mask = _getMaskPartition(mask, qIndexes, kIndexes, B, numHeads))
            
            for h in handles:
                h.wait()
            handles = []

        saveForBackward += [accumulator.output, onlineSoftmax.lastLogSumExp_MinusM, onlineSoftmax.lastMax]
        ctx.save_for_backward(*saveForBackward)
        return accumulator.output
    
    @staticmethod
    def backward(ctx, dLdg):
        
        ctx_Q, ctx_K, ctx_V, ctx_mask, ctx_g, ctx_softmax_logSumExpMinusMax, ctx_softmax_Max = ctx.saved_tensors
        assert len(dLdg.shape) == 4       
        batch, nHeads, Tp, D = dLdg.shape 
        cpGroup = ctx.cpGroup
        nGPUs = len(cpGroup)
        T = Tp * nGPUs
        sf = D ** -0.5

        zigZagIndexes = lambda gpuPos : cp.generateZigZag_SubseqIndexes(gpuPos, nGPUs, T).to(ctx_Q.device)
        curPos = cpGroup.myPos()
        prevRank = cpGroup.rankOf((curPos - 1) % nGPUs)
        nextRank = cpGroup.rankOf((curPos + 1) % nGPUs)
        kIndexes = zigZagIndexes(cpGroup.myPos()).to(ctx_Q.device)
        B_bar = (dLdg * ctx_g).sum(dim = -1, keepdim = True)

        # The two buffers in which I will maintain state
        flattened_buf_1 = torch.nn.utils.parameters_to_vector([ctx_Q, dLdg.contiguous(), 
                                ctx_softmax_logSumExpMinusMax, ctx_softmax_Max, ctx_K, ctx_V, B_bar])
        flattened_buf_2 = torch.empty_like(flattened_buf_1)
        buffers = [flattened_buf_1, flattened_buf_2]
        handles = []

        _Q = torch.empty_like(ctx_Q)
        _K = torch.empty_like(ctx_K)
        _V = torch.empty_like(ctx_V)
        _dLdg = torch.empty_like(dLdg)
        _softmax_logSumExpMinusMax = torch.empty_like(ctx_softmax_logSumExpMinusMax)
        _softmax_Max = torch.empty_like(ctx_softmax_Max)
        _B_bar = torch.empty_like(B_bar)
        
        dLdV = 0
        dLdK = 0
        dLdQ = 0

        for i in range(nGPUs):

            sendIdx, recvIdx = i % 2, (i + 1) % 2            
            
            if i != nGPUs - 1:

                sendOp = dist.P2POp(dist.isend, buffers[sendIdx], peer = nextRank, group = cpGroup.ptGroup())
                recvOp = dist.P2POp(dist.irecv, buffers[recvIdx], peer = prevRank, group = cpGroup.ptGroup())
                handles = dist.batch_isend_irecv([sendOp, recvOp])
            
            # Work with the tensors that I sent, and not the one I received. 
            # Wasted overhead in the first iteration, though. Something to 
            # revisit later.
            torch.nn.utils.vector_to_parameters(buffers[sendIdx], [_Q, _dLdg, _softmax_logSumExpMinusMax, _softmax_Max, _K, _V, _B_bar])

            #----------------------------------------------------------------------
            # 1. Calculate dLdV  = A^T @ dLdg
            #----------------------------------------------------------------------
            
            prevPos = (curPos - i) % nGPUs
            A = _calcAttention(_Q, ctx_K, sf, ctx_mask, _softmax_Max, _softmax_logSumExpMinusMax, 
                            qPartitionIndex = prevPos,  kPartitionIndex = curPos, nGPUs = nGPUs)
            dLdV += A.transpose(-1, -2) @ _dLdg 

            #----------------------------------------------------------------------
            # 2. Calculate dLdK = (dLdS)^T Q / /sqrt(headDim)
            #    dLdS = A(B - B_bar), where B = dLdA = (dLdg) (V^T)
            #----------------------------------------------------------------------

            # Recall: A_partition for this rank is further chunked into nGPUs. In
            # each iteration, we calculate one chunk of the partition.
            
            A_chunk = A      
            B_chunk = _dLdg @ ctx_V.transpose(-1, -2)
            dLdS_chunk = A_chunk * (B_chunk - _B_bar)
            dLdK += dLdS_chunk.transpose(-1, -2) @ _Q 

            #----------------------------------------------------------------------
            # 3. Calculate dLdQ = (dLdS) K  / sqrt(headDim)
            #    dLdS = A(B - B_bar), where B = dLdA = (dLdg) (V^T)
            #----------------------------------------------------------------------
            A_chunk = _calcAttention(ctx_Q, _K, sf, ctx_mask, ctx_softmax_Max, 
                                     ctx_softmax_logSumExpMinusMax, 
                                     qPartitionIndex = curPos, 
                                     kPartitionIndex = prevPos, 
                                     nGPUs = nGPUs)
            
            B_chunk = dLdg @ _V.transpose(-1, -2)
            dLdS_chunk = A_chunk * (B_chunk - B_bar)
            dLdQ += dLdS_chunk @ _K

            #---------------

            for h in handles:
                h.wait()
            handles = []

        dLdQ *= sf
        dLdK *= sf
        
        dLdV = dLdV.transpose(1, 2).contiguous().view(batch, Tp, -1)
        dLdQ = dLdQ.transpose(1, 2).contiguous().view(batch, Tp, -1)
        dLdK = dLdK.transpose(1, 2).contiguous().view(batch, Tp, -1)

        return dLdQ, dLdK, dLdV, None, None, None    

