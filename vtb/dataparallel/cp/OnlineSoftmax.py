import torch
import pdb

LARGE_NEG = -torch.inf

def logSumExpAttentionScores(A):

    B, nHeads, T, T2 = A.shape
    M, indexes = torch.max(A, dim = -1, keepdim = True)    # (B, nHeads, T, 1)
    expVMinusM = torch.exp(A - M)
    logSumExp_VMinusM = torch.log(torch.sum(expVMinusM, dim = -1, keepdim = True))

    torch.nan_to_num_(logSumExp_VMinusM, LARGE_NEG)
    torch.nan_to_num_(logSumExp_VMinusM, LARGE_NEG)

    return logSumExp_VMinusM, logSumExp_VMinusM + M, M

def softmaxAttentionScores(A):

    logSumExp_VMinusM, _, M = logSumExpAttentionScores(A)
    sm = torch.exp(A - M - logSumExp_VMinusM)
    return sm, M

class OnlineSoftmax:

    def __init__(self, Q, accumulators):

        self.init = False
        self.Q = Q
        self.findG = False
        self.accumulators = accumulators

    def update(self, K, mask = None):

        Q = self.Q
        dimPerHead = Q.shape[-1]

        attnScores = Q @ K.transpose(-1, -2)
        attnScores = attnScores * (dimPerHead ** -0.5)

        if mask is not None:
            attnScores.masked_fill_(mask, LARGE_NEG)

        curLogSumExp_MinusM, curLogSumExp, curMax = logSumExpAttentionScores(attnScores)        
        assert not curMax.max().isnan()

        #--------------------------------------------------------------------------------
        # 1) A row R in the raw attention socres with causal info may have some or all 
        # elements = -inf (all elements = -inf when we have a fully padded row).
        # 
        # 2) If the current chunk Y of attention scores contains all -inf 
        #       => exp(Y) = 0 
        #       => Log(sum[exp(Y)]) = Log(0) = nan. 
        #
        # Handle it by replacing: 
        #
        #       a) nans in logSumExp by -inf.
        #       b) nans in softmax scores by 0.
        #-------------------------------------------------------------------------------

        if not self.init:

            self.init = True
            softmax = self._softmax(attnScores, curLogSumExp_MinusM, curMax)
            self.lastLogSumExp_MinusM = curLogSumExp_MinusM
            self.lastLogSumExp = curLogSumExp
            self.lastMax = curMax

            for accumulator in self.accumulators:
                accumulator.update(None, None, softmax)

        else:

            newMax = torch.maximum(curMax, self.lastMax)  # (B, nHeads, T, 1)
            updatedLastLogSumExp_MinusNewMax = self.lastLogSumExp_MinusM + self.lastMax - newMax
            updatedCurLogSumExp_MinusNewMax = curLogSumExp_MinusM + curMax - newMax

            newLogSumExp_MinusNewMax = torch.log(torch.exp(updatedLastLogSumExp_MinusNewMax) + torch.exp(updatedCurLogSumExp_MinusNewMax))
            torch.nan_to_num_(newLogSumExp_MinusNewMax, LARGE_NEG)
            newLogSumExp = newLogSumExp_MinusNewMax + newMax

            softmax = self._softmax(attnScores, newLogSumExp_MinusNewMax, newMax)
            assert softmax.min() != LARGE_NEG

            for accumulator in self.accumulators:
                accumulator.update(self.lastLogSumExp, newLogSumExp, softmax)

            self.lastLogSumExp_MinusM = newLogSumExp_MinusNewMax
            self.lastLogSumExp = newLogSumExp
            self.lastMax = newMax

    def _softmax(self, attnScores, logSumExp_MinusM , M):
        res = torch.exp(attnScores - M - logSumExp_MinusM)
        torch.nan_to_num_(res, 0.0)
        return res

class TransformerOutputAccumulator:

    def __init__(self):
        self.output = None

    def setCurrent(self, V):
        self.V = V

    def update(self, lastLogSumExp, newLogSumExp, softmax):

        if self.output is None:
            self.output = softmax @ self.V

        else:
            
            self.output = self.output * torch.exp(lastLogSumExp) / torch.exp(newLogSumExp)
            torch.nan_to_num_(self.output, 0)
            self.output += softmax @ self.V

# Tests
if __name__ == "__main__":

    import CPUtil as cp

    def logSumExpTest():
        B = 50
        nHeads = 8
        T = 256
        a = torch.randn(B, nHeads, T//2, T)
        a2 = a.clone()
        _, lse, M = logSumExpAttentionScores(a)
        
        assert torch.allclose(a, a2) 
        expectedLSE = torch.logsumexp(a, dim = -1)
        equal = torch.allclose(lse.squeeze(), expectedLSE)
        assert equal

    def softmaxTest():
        B = 50
        nHeads = 8
        T = 256
        a = torch.randn(B, nHeads, T, T)
        a2 = a.clone()
        sm, M = softmaxAttentionScores(a)
        
        assert torch.allclose(a, a2)  
        expectedSoftmax = torch.softmax(a, dim = -1)
        equal = torch.allclose(sm.squeeze(), expectedSoftmax)
        assert equal

    def onlinSoftmaxTest():

        B = 32
        T = 64
        D = 128
        nHeads = 8
        nGPUs = 32

        # 1. Establish baseline
        Q = torch.randn(B, T, D); K = torch.randn(B, T, D); V = torch.randn(B, T, D)
        Q = Q.view(B, T, nHeads, -1).transpose(1, 2).contiguous() 
        K = K.view(B, T, nHeads, -1).transpose(1, 2).contiguous() 
        V = V.view(B, T, nHeads, -1).transpose(1, 2).contiguous() 

        dimPerHead = Q.shape[-1]
        attn = Q @ K.transpose(-1, -2)
        attn *= dimPerHead ** -0.5
        attn = torch.softmax(attn, dim = -1)
        expectedContextVectors = attn @ V

        # 2. Use Online Softmax
        qChunks = torch.chunk(Q, nGPUs, dim = 2)
        kChunks = torch.chunk(K, nGPUs, dim = 2)
        vChunks = torch.chunk(V, nGPUs, dim = 2)

        # For each of nGPus, invoke onlineSoftmax, and store that GPUs output context
        # vectors of shape (B, nHeads, T, D') into the list outputValueVectors,
        # which I can later concatenate.

        outputValueVectors = []  
        for i in range(nGPUs):
            accumulator = TransformerOutputAccumulator()
            onlineSoftmax = OnlineSoftmax(qChunks[i], [accumulator])
            for j in range(nGPUs):
                accumulator.setCurrent(vChunks[j])
                onlineSoftmax.update(kChunks[j])
            outputValueVectors.append(accumulator.output)

        contextVectors = torch.cat(outputValueVectors, dim = 2)  # along the T dimension
        equal = torch.allclose(contextVectors, expectedContextVectors, atol=1e-4)
        print(f"OnlineSoftmax result: {equal}")
        assert equal

    def onlineSoftmaxTest2():

        import CPUtil as cp

        B = 32
        T = 16
        D = 32
        nHeads = 8
        nGPUs = 2

        # Test the case in which the full row is invalid (contains -inf).
        # Do this by setting mask = True.
        QPartition = torch.randn(B, T, D); KPartition = torch.randn(B, T, D)
        VPartition = torch.randn(B, T, D)

        # mask = True means that we want to ignore that position in 
        #   attention scores => set correspondng attentions score to
        #   -inf.  => If the full row has -inf, then it will produce
        #   nans
        mask = torch.full((T, T), True, dtype=torch.bool)

        QPartition = QPartition.view(B, T, nHeads, -1).transpose(1, 2).contiguous()
        KPartition = KPartition.view(B, T, nHeads, -1).transpose(1, 2).contiguous()
        VPartition = VPartition.view(B, T, nHeads, -1).transpose(1, 2).contiguous()
        accumulator = TransformerOutputAccumulator()
        onlineSoftmax = OnlineSoftmax(QPartition, [accumulator])
        for i in range(nGPUs):
            accumulator.setCurrent(VPartition)
            onlineSoftmax.update(KPartition, mask)

        expectedG = torch.zeros_like(VPartition)
        equal = torch.allclose(accumulator.output, expectedG, atol=1e-4)
        print(f"onlineSoftmaxTest2 result: {equal}")
        assert equal  


    logSumExpTest()
    softmaxTest()
    onlinSoftmaxTest()
    onlineSoftmaxTest2()
    print("Done.")
