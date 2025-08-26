import torch
import torch.nn as nn
from torch.nn import functional as F


n_embd = 384
head_size = 6
block_size = 256
dropout = 0.2


class Head(nn.Module):
    #One Head

    def __init__(self,head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size,bias=False)
        self.query= nn.Linear(n_embd,head_size,bias=False)
        self.value= nn.Linear(n_embd,head_size,bias=False)
        self.register_buffer('trill', torch.tril(torch.ones(block_size,block_size))) #triangular numbering matrix for masked attention only
        self.dropout = nn.Dropout(dropout)

    def forward(self,x):
        B,T,C = x.shape
        k = self.key(x)
        q = self.query(x)

        #Attention score
        weight = q @ k.transpose(-2,-1) * C**-.05
        weight = weight.masked_fill(self.trill[:T, :T] ==0, float('-inf'))
        weight = F.softmax(weight, dim=-1) # B,T,T
        weight = self.dropout(weight)


        #Weighted aggregration
        value = self.value(x)
        out = weight @ value # (B,T,T) @ (B,T,C) --> (B,T,C)
        return out

class MultiHeadAttention(nn.Module):
    #Multiple heads of self attention

    def __init__(self, num_heads,head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(n_embd,n_embd) # for the sake of residual blocks
        self.dropout = nn.Dropout(dropout)


    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1) #concat head1,head2,..headn
        out = self.proj(out)
        out = self.dropout(out)
        return out
    
class FeedForward(nn.Module):
    def __init__(self,n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd,4 * n_embd), # 4x interms of channel sizes
            nn.ReLU(),
            nn.Linear(4  * n_embd,n_embd), # Projection layer goes back to residual pathway
            nn.Dropout(dropout)
        )
    def forward(self,x):
        return self.net(x)
"""class LayerNorm(nn.Module):
    def __init__(self, dims, eps=1e-5, momentum=0.1):
        super().__init__()  # Call parent class constructor
        self.eps = eps
        self.momentum = momentum
        self.training = True
        # Convert to nn.Parameter to properly register these as model parameters
        self.gamma = nn.Parameter(torch.ones(dims))
        self.beta = nn.Parameter(torch.zeros(dims))

    def forward(self, x):  # Changed from __call__ to forward
        xmean = x.mean(1, keepdims=True)
        xvar = x.var(1, keepdims=True)
        xhat = (x-xmean) / torch.sqrt(xvar + self.eps)
        return self.gamma * xhat + self.beta"""

    
class Block(nn.Module):
    # Transformer Block: Communication followed by computation

    def __init__(self,n_embd,n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.multi_head = MultiHeadAttention(n_head,head_size)
        self.feed_forward = FeedForward(n_embd)
        self.layernorm = nn.LayerNorm(n_embd)
        self.dropout = nn.Dropout

    
    def forward(self,x):
        x = x + self.multi_head(self.layernorm(x))  # x + comes because -----> resblocks
        x =  x + self.feed_forward(self.layernorm(x))  # Add and Norm applys here 
        return x




