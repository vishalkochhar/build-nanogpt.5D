import torch
import pdb
import torch.distributed as dist

class EvalOutputProcessor:

    def __init__(self, B, config, generator, seqLen, paddedSeqLen):

        # 1. Recall for 1F1B pipeline, we have microbatches = 2 * len(pp)
        # 2. seqLen = length of the current sequence before padding.

        ppSize = len(config["groups"]["pp"])
        self.numMicroSteps = 1 if ppSize == 1 else 2 * ppSize
        self.mbCount = 0   # Microbatch count; for 1F1B in PP
        self.output = None
        self.generator = generator
        self.ppGroup = config["groups"]["pp"]
        self.cpGroup = config["groups"]["cp"]
        self.device = config["device"]
        self.B = B
        self.paddedSeqLen = paddedSeqLen

        self.seqLen = seqLen
        self.tokensPerCPMember = paddedSeqLen // len(self.cpGroup)

        # Members required by PipelineParallelism module (self.embeddingDim)
        self.embeddingDim = config["embeddingDim"]

    def broadcastNewTokenIds(self, newTokenIds):

        B = self.B
        self.newTokenIds = newTokenIds   # (B, 1)
        if len(self.cpGroup) > 1:

            # Propagate to the members of the CP group; We are at the last pos of the PP group
            srcRank = self.rankOfCPMemberContaningLastToken()
            if self.cpGroup.myPos() != self.posOfCPMemberContaningLastToken():
                self.newTokenIds = torch.empty((B, 1), dtype = torch.long, device = self.device)
            dist.broadcast(self.newTokenIds, src = srcRank, group = self.cpGroup.ptGroup())

        if len(self.ppGroup) > 1:
            
            # Propagate from the last member of the PP group (this rank) 
            # to the other members of the pp group.
            srcRank = self.ppGroup.myRank()
            assert self.ppGroup.rankOf(len(self.ppGroup) - 1) == srcRank
            dist.broadcast(self.newTokenIds, src = srcRank, group = self.ppGroup.ptGroup())

    def recvNextTokenIds(self, B):

        # Match torch.distributed.broadcast calls in other members of pp groups.

        lastPPPos = self.ppGroup.myPos() == len(self.ppGroup) - 1
        if len(self.ppGroup) > 1 and not lastPPPos:
            self.newTokenIds = torch.empty((B, 1), dtype = torch.long, device = self.device)
            srcRank = self.ppGroup.rankOf(len(self.ppGroup) - 1)
            dist.broadcast(self.newTokenIds, src = srcRank, group = self.ppGroup.ptGroup())            

    def posOfCPMemberContaningLastToken(self):

        # If we are in the middle of a CP group and the sequence is padded
        # to satisfy the constraint that each CP member has the same sub-sequence
        # size = (T//len(CP)), then we would need to locate the CP member
        # where the last token resides.

        return (self.seqLen - 1) // self.tokensPerCPMember

    def rankOfCPMemberContaningLastToken(self):
        pos = self.posOfCPMemberContaningLastToken()
        return self.cpGroup.rankOf(pos)

    def __call__(self, logits, y, _auxLoss):

        # logits.shape = (mB, T // len(CP), V = vocabSize)
        self.mbCount += 1    # mbCount: microbatches in PP
        x = torch.softmax(logits, dim = -1)  # (mB, T // len(CP), V)

        if self.output is None:
            self.output = x
        else:
            self.output = torch.cat([self.output, x], dim = 0)

        if self.mbCount == self.numMicroSteps:

            K = 50   
            probs = self.output   # (B, T // len(CP), V)

            newTokenIds = None
            if self.cpGroup.myPos() == self.posOfCPMemberContaningLastToken():

                lastTokenIdx = self.seqLen - self.cpGroup.myPos() * self.tokensPerCPMember - 1
                probs = probs[:, lastTokenIdx, :]    # (B, V)
                topkProbs, topkIndices = torch.topk(probs, K, dim = -1)           # (B, K)
                ix = torch.multinomial(topkProbs, 1, generator = self.generator)  # (B, 1)
                newTokenIds = torch.gather(topkIndices, -1, ix)                   # (B, 1)

            # Recall, "this->__call__" only happens on the last member of the PP group.
            self.broadcastNewTokenIds(newTokenIds)
        
        return None


def extraForPadBoundary(currentLen, padBoundary):
    r = padBoundary - currentLen  # 4 - 29 = -25 % 4; 4 * -7 = -28 -> 3
    return r % padBoundary

def padTokensForCP(config, tokens):

    # tokens: (B, T)

    seqLen = tokens.shape[1]
    cpLen = len(config["groups"]["cp"])
    padLen = extraForPadBoundary(tokens.shape[1], cpLen)
    tokenizer = config['tokenizer']
    endOfText = tokenizer.n_vocab - 1

    # pad: (left, right, top, bottom)
    tokens = torch.nn.functional.pad(tokens, (0, padLen, 0, 0), mode = 'constant', value = endOfText)

    # Create mask: False for padded values (which we will flip in the end)
    mask = [1] * seqLen + [0] * padLen
    mask = torch.tensor(mask).to(tokens.device)
    mask = mask.unsqueeze(dim = 1) * mask.unsqueeze(dim = 0)   # (T, 1) @ (1, T) = (T, T)
    mask = mask.bool()

    newLen = seqLen + padLen
    causalMask = torch.tril(torch.ones(newLen, newLen, dtype=torch.long)).to(tokens.device).bool()
    mask = mask & causalMask
    mask.logical_not_()   # So that True signifies ignored position in a sequence

    return tokens, mask, seqLen, padLen

def replaceInvalidTokens(tokenizer, tokens):

    replacement = tokenizer.encode('?')[0]
    tokens = [t if t < tokenizer.n_vocab else replacement for t in tokens]
    return tokens

def generateSamples(config):
    
    #---------------------------------------------------------------
    # Two issues:
    #  
    #  1) Since I am using pipeline parallelism, 1F1B, we must
    #     ensure that the batch size is divisible by 2*world_size;
    #
    #  2) For context parallelism: since I use all the tokens from
    #     beginning to end, I must ensure that I pad the tokens to a
    #     pad_boundary of size equal to context group length.
    #---------------------------------------------------------------

    groups = config["groups"]

    # Pad the batch dimension for pipeline parallelism to 2*nGPUs
    numCompletions = 4
    padLen = extraForPadBoundary(numCompletions, 2 * len(groups["pp"])) 
    numCompletions += padLen
    B = numCompletions

    device = config["device"]
    tokenizer = config['tokenizer']
    prompt = "Hello, I am a language model,"
    tokens = tokenizer.encode(prompt)
    tokens = torch.tensor(tokens, dtype = torch.long)  # (T, )
    tokens = tokens.unsqueeze(0)   # (1, T)
    tokens = tokens.repeat(B, 1)  # (B, T)
    tokens = tokens.to(device)    

    generator = torch.Generator(device = device)
    generator.manual_seed(437 + groups["dp"].myPos())
    model = config["model"]
    model.eval()
    maxLen = 32

    K = 50
    while tokens.shape[1] < maxLen:

        paddedTokens, mask, seqLen, padLen = padTokensForCP(config, tokens)
        evalOutputProcessor = EvalOutputProcessor(B, config, generator, tokens.shape[1], paddedTokens.shape[1])            
        model(paddedTokens, None, mask, evalOutputProcessor)

        evalOutputProcessor.recvNextTokenIds(B)   # Match torch.distributed.broadcast calls in other members of cp/pp groups.
        tokens = torch.cat([tokens, evalOutputProcessor.newTokenIds], dim = -1)

    if config["canPrint"]:

        logFileName = config["logFileName"]
        with open(logFileName, "a") as logFile:

            s = "==========================================\n"
            s += f"Generated samples [rank {groups['dp'].myRank()}]\n"
            for idx in range(B):
                toks = replaceInvalidTokens(tokenizer, tokens[idx].tolist())
                s += f"[{str(idx)}]: " + tokenizer.decode(toks) + "\n"
            s += "==========================================\n\n"
            print(s)
            logFile.write(s)
