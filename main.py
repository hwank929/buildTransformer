import torch 
import torch.nn as nn
import math
from torch.utils.data import DataLoader
from torch import linalg as la
from transformers import AutoTokenizer
from datasets import load_from_disk

def load_data():
    # Ensure this path matches where your preprocess.py saved the data
    dataset = load_from_disk("./data/tokenized_multi30k")
    return dataset["train"], dataset["validation"], dataset["test"]



class InputEmbedding(nn.Module):
    def __init__(self, d_model, vocab_size):
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.embedding = nn.Embedding(self.vocab_size, d_model)
        
    def forward(self, x):
        # x shape: (Batch, Seq_Len) -> (Batch, Seq_Len, d_model)
        # Multiply by sqrt(d_model) to scale gradients
        return self.embedding(x) * math.sqrt(self.d_model)

class RotaryPositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len
        
        # Create the rotation matrix
        # Theta_i = 10000^(-2(i-1)/d)
        # We compute this for pairs of dimensions.
        dim = d_model // 2 # Since we rotate pairs, we need half the dimensions
        inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 1).float() / dim))
        self.register_buffer("inv_freq", inv_freq)
        
    def forward(self, x, seq_len=None):
        # x shape: (Batch, Num_Heads, Seq_Len, Head_Dim)
        # We need to generate cos and sin tables for the current sequence length
        if seq_len is None:
            seq_len = x.shape[2]
            
        t = torch.arange(seq_len, device=x.device).type_as(self.inv_freq)
        freqs = torch.einsum("i,j->ij", t, self.inv_freq)
        # Concatenate to match the dimension of x (Head_Dim) which is d_model/num_heads
        # But wait, RoPE is applied to Head_Dim.
        # The inv_freq should be based on Head_Dim, not d_model!
        emb = torch.cat((freqs, freqs), dim=-1)
        
        # Reshape to broadcast: (1, 1, Seq_Len, Head_Dim)
        return emb.unsqueeze(0).unsqueeze(0)

def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)

def apply_rope(x, cos, sin):
    # x: (Batch, Num_Heads, Seq_Len, Head_Dim)
    # cos, sin: (1, 1, Seq_Len, Head_Dim)
    return (x * cos) + (rotate_half(x) * sin)

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        self.d_model = d_model 
        self.num_heads = num_heads
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.head_dim = d_model // num_heads # dimension of each head
        
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        """
         2. The Linear Projection (self.out_proj)
  This is a matrix multiplication: $W_O \times \text{Concatenated Vector}$.


   * Mathematically: Every single output neuron (1 to 512) is a weighted sum of
     ALL 512 input neurons.
   * Conceptually: "Take 30% of Head 1's syntax, 50% of Head 2's position, and
     20% of Head 8's semantics to create this new feature."

  Without `out_proj`:
  The model is like 8 experts shouting their opinions into separate microphones.


  With `out_proj`:
  The model is like a moderator who listens to all 8 experts, synthesizes their
  points, and presents a unified conclusion.
        """
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)
        
        # RoPE initialization based on Head Dimension
        self.rope = RotaryPositionalEmbedding(self.head_dim)
    
    def forward(self, q, k, v, mask=None, rotary=True):
        batch_size = q.size(0)
        q_seq_len = q.size(1)
        k_seq_len = k.size(1)
        # Linear projections
        # Shape: (Batch, Seq_Len, d_model) -> (Batch, Seq_Len, Num_Heads, Head_Dim) -> (Batch, Num_Heads, Seq_Len, Head_Dim)
        Q = self.q_proj(q).view(batch_size, q_seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(k).view(batch_size, k_seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(v).view(batch_size, k_seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Apply RoPE only when self-attention (Q=K=V) and rotary is True. For cross-attention, we typically don't apply RoPE.
        # We get the angles for the current sequence length
        if rotary:
            freqs = self.rope(Q, q_seq_len)
            cos = freqs.cos()
            sin = freqs.sin()
            
            Q = apply_rope(Q, cos, sin)
            K = apply_rope(K, cos, sin)
        
        # Scaled dot-product attention
        # (Batch, Num_Heads, Seq_Len, Seq_Len)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        
        # mask has shape (Batch, 1, 1, Seq_Len) for encoder or (Batch, 1, Seq_Len, Seq_Len) for decoder
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))
            
        attn_weights = torch.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # (Batch, Num_Heads, Seq_Len, Head_Dim)
        output = torch.matmul(attn_weights, V)
        
        # Concatenate heads: this is stacking blocks side by side, so we need to transpose and reshape.
        # ex.[0-63]: From Head1 (syntatic information), [64-127]: From Head2 (semantic information) and so on.
        # the model learns to combine these different types of information in the output projection layer.
        # if we directly fed this into the next layer without mixing after concatenating, the next layer would treat each head's output as separate features rather than combining them, which would limit the model's ability to learn complex interactions between heads.
        # (Batch, Seq_Len, Num_Heads, Head_Dim) -> (Batch, Seq_Len, d_model)
        output = output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model) 
        
        return self.out_proj(output) 

class RMSNORM(nn.Module):
    def __init__(self, d_model, eps=1e-8):
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(self.d_model))
        
    def forward(self, x):
        # x shape: (Batch, Seq_Len, d_model)
        ms = x.pow(2).mean(dim=-1, keepdim=True) # (Batch, Seq_Len, 1) MeanSquareNorm 
        return x / torch.sqrt((ms + self.eps)) * self.weight
    

class FeedForward(nn.Module):
    def __init__(self, d_model,d_ff, dropout=0.1):
        super().__init__()
        self.linear = nn.Linear(d_model, d_ff)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.out_proj = nn.Linear(d_ff, d_model)
    
    def forward(self,x):
        return self.dropout(self.out_proj(self.dropout(self.activation(self.linear(x)))))

# class ResidualConnection(nn.Module):
#     def __init__(self, d_model, dropout=0.1):
#         super().__init__()
#         self.norm = RMSNORM(d_model)
#         self.dropout = nn.Dropout(dropout)
#     def forward(self, x, sublayer):
#         """
#         Args:
#             x: Input tensor
#             sublayer: A function/layer (e.g., Attention or FeedForward) to apply
#         """
#         # We use Pre-Norm architecture (common with RMSNorm/RoPE)
#         # This creates a "direct path" for the gradient in the residual stream.
#         normalized_x = self.norm(x)
#         return x + self.dropout(sublayer(normalized_x))    
class EncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.norm1 = RMSNORM(d_model)
        self.norm2 = RMSNORM(d_model)
        self.mha = MultiHeadAttention(d_model, num_heads, dropout)
        self.ffn = FeedForward(d_model, d_ff, dropout)
    def forward(self, x, mask=None):
        # Multi-Head Attention with Residual Connection
        norm_x = self.norm1(x)
        x = x + self.mha(norm_x, norm_x, norm_x, mask)
        # Feed Forward Network with Residual Connection
        norm_x = self.norm2(x)
        x = x + self.ffn(norm_x)
        return x
    
# 4 layers of the encoder
class Encoder(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, num_layers, vocab_size, dropout=0.1):
        super().__init__()
        self.d_model = d_model 
        self.num_heads = num_heads
        self.d_ff = d_ff
        self.num_layers = num_layers
        self.dropout = nn.Dropout(dropout)
        self.vocab_size = vocab_size
    
        self.input_embedding = InputEmbedding(self.d_model, self.vocab_size)
        self.layers = nn.ModuleList([EncoderLayer(d_model, num_heads, d_ff, dropout) 
                                     for _ in range(num_layers)])
        self.norm_final = RMSNORM(d_model)
    
    # x is raw text input (Batch, Seq_Len)
    def forward(self, x, mask=None):
        x = self.input_embedding(x) # (Batch, Seq_Len, d_model)
        x = self.dropout(x)
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm_final(x) # (Batch, Seq_Len, d_model)
    
class DecoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.norm1 = RMSNORM(d_model)
        self.norm2 = RMSNORM(d_model)
        self.norm3 = RMSNORM(d_model)
        self.masked_mha = MultiHeadAttention(d_model, num_heads, dropout)
        self.cross_mha = MultiHeadAttention(d_model, num_heads, dropout)
        self.ffn = FeedForward(d_model, d_ff, dropout)

    # memory_mask = padding mask for encoder output which is needed as the attention and FFN in encoder know the padding_token and accounted for it,Decoder doesn't know
    # so when doing cross-attention(encoder-decoder attention), it is needed to set padding token (which is marked as 0 for padding token and others 1 in memory_mas)
    # to be -inf so that when doing softmax, it wouldn't attend to padding tokens and destory the meaning of the sentence.
    # tgt_mask = causal mask for decoder input
    def forward(self, x, enc_output, tgt_mask=None, memory_mask=None):
        # Masked Self-Attention with Residual Connection
        norm_x = self.norm1(x)
        x = x + self.masked_mha(norm_x, norm_x, norm_x, tgt_mask, rotary=True) # RoPE applied in masked self-attention
        # Cross-Attention with Residual Connection
        norm_x = self.norm2(x)
        x = x + self.cross_mha(norm_x, enc_output, enc_output, memory_mask, rotary=False) # No RoPE in cross-attention
        # Feed Forward Network with Residual Connection
        norm_x = self.norm3(x)
        x = x + self.ffn(norm_x)
        return x

class Decoder(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, num_layers, vocab_size, dropout=0.1):
        super().__init__()
        self.d_model = d_model 
        self.num_heads = num_heads
        self.d_ff = d_ff 
        self.num_layers = num_layers
        self.vocab_size = vocab_size
        self.dropout = nn.Dropout(dropout)
        self.input_embedding = InputEmbedding(self.d_model, self.vocab_size)
        self.layers = nn.ModuleList([DecoderLayer(d_model, num_heads, d_ff, dropout)
                                     for _ in range(num_layers)])
        self.norm_final = RMSNORM(d_model)
        # We want to get the next vocab after this 
        # Weight Tying: $$W_{out} = W_{input_embed}^T$$
        # Because these two matrices operate on the exact same semantic space, the original Transformer paper (and modern LLMs like GPT) tie their weights. They force the output projection to use the transposed weight matrix of the input embedding.
        self.output_projection = nn.Linear(d_model, vocab_size, bias=False)
        self.output_projection.weight = self.input_embedding.weight # Tie weights

    def forward(self, x, enc_output, tgt_mask=None, memory_mask=None):
        x = self.input_embedding(x) # (B,T,C)
        x = self.dropout(x)
        for layer in self.layers:
            x = layer(x, enc_output, tgt_mask, memory_mask)
        x = self.norm_final(x) # (B,T,C)
        return self.output_projection(x) # (B,T,Vocab)
    
class Transformer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, num_layers, vocab_size, dropout=0.1):
        super().__init__()
        self.encoder = Encoder(d_model, num_heads, d_ff, num_layers, vocab_size, dropout)
        self.decoder = Decoder(d_model, num_heads, d_ff, num_layers, vocab_size, dropout)

    def forward(self, src, tgt, src_mask=None, tgt_mask=None):
        enc_output = self.encoder(src, src_mask)
        dec_output = self.decoder(tgt, enc_output, tgt_mask, src_mask)
        return dec_output
        

        
# ---------------------------------------------------------
# Execution Check
# ---------------------------------------------------------

# 1. Load Data
if __name__ == "__main__":
    # Load tokenizer only for vocab size
    model_name = "Geotrend/bert-base-en-de-cased"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    vocab_size = tokenizer.vocab_size 

    # Hyperparameters
    d_model = 512 
    num_heads = 8
    batch_size = 32
    d_ff = d_model * 4
    num_layers = 4  
    dropout = 0.1

    try:
        train_data, validation, test = load_data()
        train_dataloader = DataLoader(train_data, batch_size=batch_size)
    except Exception as e:
        print(f"Error loading data: {e}")
        train_dataloader = []

    # process Transformer object
    transformer = Transformer(d_model, num_heads, d_ff, num_layers, vocab_size, dropout)

    # target[:, 1:] is for target labels (ground truth labels) (teacher forcing), target[:, :-1] is for decoder input
    """
    Decoder Input ([:, :-1]): The sequence including the Start Token (<SOS>) but excluding the final End Token (<EOS>). This is what the model "sees".
    Loss Target ([:, 1:]): The sequence excluding the Start Token but including the End Token. This is what the model "predicts".

    """
    # train 
    for batch in train_dataloader:
        src = batch["input_ids"] # shape: (Batch, Max_Seq_Len=128)
        tgt = batch["labels"][:,:-1] # decoder input, shape: (Batch, Max_Seq_Len-1=127)
        src_mask = batch["input_attention_mask"].unsqueeze(1).unsqueeze(2) # shape: (Batch, 1, 1, Max_Seq_Len) to broadcast correctly in attention, which is in shape of (Batch, Num_Heads, Seq_Len, Seq_Len)

        tgt_sequence_length = tgt.size(1)
        tgt_mask = torch.tril(torch.ones((tgt_sequence_length, tgt_sequence_length))).unsqueeze(0).unsqueeze(0) # shape: (1, 1, Max_Seq_Len-1, Max_Seq_Len-1)

        # run model 
        output = transformer(src, tgt, src_mask, tgt_mask)
        print(f"Output shape: {output.shape}") # Expected: (Batch, Max_Seq_Len-1, Vocab_Size)