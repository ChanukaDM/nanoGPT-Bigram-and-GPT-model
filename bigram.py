import torch
import torch.nn as nn
from torch.nn import functional as F
from utils import Head, MultiHeadAttention, FeedForward, Block
#from v2 import LayerNorm



batch_size = 64
block_size = 256  # maximum context length
epochs = 4000
eval_interval = 500
lr = 3e-4
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print("Device Available?:", torch.cuda.is_available())
eval_iters = 200
n_embds = 384
n_head = 6
n_block_layers = 6
dropout = 0.3




with open('input.txt', 'r',encoding='utf-8') as f:
    text = f.read()

#Get the unique characters
chars = sorted(list(set(text)))
vocab_size = len(chars)
print(f"Vocabulary Size: {vocab_size}")

#Tokenization
stoi = {ch: i for i,ch in enumerate(chars)}
itos = {i:ch  for i,ch in enumerate(chars)}

encode = lambda s: [stoi[c] for c in s] #String to Ints
decode = lambda l: ''.join([itos[i] for i in l]) # ints to Strings back


data = torch.tensor(encode(text), dtype=torch.long) #Encode the dataset
print(f"Number fo Tokens: {data.shape}")

#train and val
n = int(0.9*len(data))
train = data[:n]
val = data[n:]

#block_size = 8 
x_train = train[:block_size]
y_train = train[1: block_size+1]  # +1 is the prediction out of 8 previous prediction

#Prepare one batch of data
for t in range(block_size):
    context = x_train[: t+1]
    target = y_train[t]
    #print(f"when input is {context} the target: {target})

#Batch Dimensions
torch.manual_seed(1337)
#batch_size = 4 # Number of independent sequences feed per training iter
#block_size = 8  # (4,8)  4rows,8colums like stucture

def get_batch(split):
    #Generate Minibatches of data x and target y
    data = train if split =='train' else val
    ix  = torch.randint(len(data) - block_size, (batch_size,)) # 4 by something
    xb = torch.stack([data[i: i+block_size] for i in ix])
    yb = torch.stack([data[i+1: i+block_size+1] for i in ix])
    xb,yb = xb.to(device), yb.to(device)
    return xb,yb

@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()

    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X,Y = get_batch(split)
            logits,loss = model(X,Y)
            losses[k] = loss.item()
        out[split] = loss.mean()
    model.train()
    return out




#Whole batch of (4,8) x 4 
xb,yb = get_batch('train')
for b in range(batch_size):  # 4 batches --- 1 single batch so that we can feed this as a mini batch
    for t in range(block_size): # For example 8 block
        context = xb[b, : t+1]
        target = yb[b,t]
        #print(f"When input is {context.tolist()} the target: {target}")



"""
B = Batch Size -> How many sentences (or training Examples) process at a onece like mini batches   in this case 4
T = Time(Sequence Length/tokes) -> How many words (or tokens) are in each sentences  in this case 8
C = Channels (Embedding dimension) -> How many numbers represent each word ( the size of the embedding vector)

"""



#Simple Bigram Model (predict next word only by using the previous word)
class BigramModel(nn.Module):

    def __init__(self):
        super().__init__()
        # each token directly reads off the logits for the next token from a lookup table
        self.token_embedding_table = nn.Embedding(vocab_size, n_embds)  #65,32
        self.positional_encoder = nn.Embedding(block_size,n_embds)
        """self.blocks = nn.Sequential(
            Block(n_embds,n_head=4),
            Block(n_embds,n_head=4),
            Block(n_embds,n_head=4),
            LayerNorm(n_embds)
        )"""
        self.block = nn.Sequential(*[Block(n_embds,n_head=n_head) for _ in range(n_block_layers)])
        self.layernorm = nn.LayerNorm(n_embds)
        self.lm_head = nn.Linear(n_embds,vocab_size)
        self.dropout = nn.Dropout()
        #self.sa_head = Head(n_embds)  # single head attention
        #self.multi_heads = MultiHeadAttention(4,n_embds//4) # 4 heads of 8 dimensional self-attention
        #self.feed_forward = FeedForward(n_embds)



    def forward(self, idx, targets=None):

        B, T = idx.shape

        # idx and targets are both (B,T) tensor of integers
        #logits = self.token_embedding_table(idx) # (B,T,C) # (4,8,65) if batch size = 4
        token_embeddings = self.token_embedding_table(idx) #(B,T,C) (4,8,65)
        positional_embeddings = self.positional_encoder(torch.arange(T,device=device)) # T,C
        x = token_embeddings + positional_embeddings
        x = self.block(x)
        x = self.layernorm(x)
        #x = self.sa_head(x) # one head of self attention
        #x = self.multi_heads(x)
        #x = self.feed_forward
        logits = self.lm_head(x) # (B,T,C) ---> (B,T,Vocab_size)
        

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape   #4,8,65
            logits = logits.view(B*T, C)  # 32,65
            targets = targets.view(B*T) # 32 y's
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens):
        # idx is (B, T) array of indices in the current context
        for _ in range(max_new_tokens):
            #To crop idx to the last block_size tokens
            idx_crop = idx [:, -block_size:]
            # get the predictions
            logits, loss = self(idx_crop)
            # focus only on the last time step
            logits = logits[:, -1, :] # becomes (B, C)
            # apply softmax to get probabilities with temperature scaling
            logits = logits / 1.0  # Add temperature parameter to control randomness
            probs = F.softmax(logits, dim=-1) # (B, C)
            # Add small epsilon to prevent numerical instability
            probs = probs + 1e-8
            probs = probs / probs.sum(dim=-1, keepdim=True)  # Renormalize
            # sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1) # (B, 1)
            # append sampled index to the running sequence
            idx = torch.cat((idx, idx_next), dim=1) # (B, T+1)
        return idx
    
#initialize the model
print("------------------------------", end= '\n\n')
print("Initializing the Bigram Model.............")


model = BigramModel().to(device)
logits, loss = model(xb,yb)

#Training
optimizer = torch.optim.AdamW(model.parameters(), lr)

"""for i in range (epochs):

    #Data batches
    xb, yb = get_batch("train")

    #Evaluate the running loss
    logits, loss = model(xb,yb)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    #print(loss.item())







#Generated stuffs from the device
context = torch.zeros((1,1), dtype=torch.long,device=device)
print(decode(model.generate(idx=context, max_new_tokens=200)[0].tolist()))"""


for iter in range(epochs):

    #every time evaluate loss on train and val as sets
    if iter % eval_interval == 0:
        losses = estimate_loss()
        print(f"Epochs {iter}/{epochs}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

    # sample a batch of data
    xb, yb = get_batch('train')

    # evaluate the loss
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()



torch.save(model.state_dict(),'\checkpoints\Bigram_with_MHA.pt')

"""
model = BigramModel().to(device)
logits, loss = model(xb,yb)
model.load_state_dict(torch.load('Bigram_with_MHA.pt'))"""

#Generate content outputs
context = torch.zeros((1,1), dtype = torch.long,device = device)
#output = decode(model.generate(context, max_new_tokens=10000)[0].tolist())

#Save to a Different file
open('ouput.txt', 'w').write(decode(model.generate(context, max_new_tokens=10000)[0].tolist()))








