# nanoGPT-Bigram-and-GPT-model
Use of Transformers (Character Level Decoder only) to implement of GPT-2 from scratch (with the lecture series hosted by Andrej Karpathy)



## 🏗️ Architecture Overview

- **Bigram Model**: Simple next-token prediction based on single previous character
- **Multi-Head Attention**: Core attention mechanism for capturing long-range dependencies
- **Transformer Blocks**: Complete transformer architecture with self-attention and feed-forward layers
- **GPT-2 Architecture**: Full implementation with positional embeddings, layer normalization, and residual connections

## 📁 Repository Structure

```
nanoGPT-Bigram-and-GPT-model/
├── bigram.py              # Main implementation file
├── utils.py               # Helper functions and utilities
├── input.txt              # Training dataset (Shakespeare text)
├── output.txt             # Generated text samples
├── checkpoints/           # Saved model weights
│   ├── Bigram_ckpt.pt     # Original Bigram
│   ├── Bigram_with_SHA.pt #Self head
│   └── Bigram_with_MHA.pt #Multi Head Approach
└── README.md
```

## 🚀 Quick Start

### Prerequisites
```bash
pip install torch numpy matplotlib
```

### Training
```bash
python bigram.py
```

### Generate Text
After training, the model will automatically generate sample text and save it to `output.txt`.

## 🔧 Model Components

### Custom Neural Network Layers
- **Linear**: Fully connected layer with Kaiming initialization
- **BatchNorm1d**: Batch normalization for training stability
- **Embedding**: Token and positional embeddings
- **MultiHeadAttention**: Self-attention mechanism
- **FeedForward**: Position-wise feed-forward network
- **TransformerBlock**: Complete transformer block


## 📊 Training Details

- **Dataset**: Shakespeare's complete works (~1M characters)
- **Vocabulary Size**: 65 unique characters
- **Context Length**: 256 tokens
- **Model Parameters**: ~10M parameters

## 🎯 Results

The model achieves convincing Shakespeare-style text generation:

```
JULIET:
What say you? shall we go and kill him?

MERCUTIO:
Ay, marry, will we; and that's the way to make
him a good husband. But soft! but soft!
```

## 📚 Learning Resources

This implementation follows Andrej Karpathy's GPT tutorial series:
- [Let's build GPT: from scratch](https://www.youtube.com/watch?v=kCc8FmEb1nY)
- [Neural Networks: Zero to Hero](https://github.com/karpathy/nn-zero-to-hero)


### Hyperparameters
```python
batch_size = 32          # Batch size for training
context_length = 256     # Maximum sequence length
n_embd = 384            # Embedding dimension
n_head = 6              # Number of attention heads
n_layer = 6             # Number of transformer blocks
learning_rate = 3e-4    # Learning rate
```

### Adding New Features
- Modify `bigram.py` to experiment with different architectures
- Adjust attention patterns in the MultiHeadAttention class
- Try different datasets by replacing `input.txt`



## 📄 License

This project is for educational purposes. Please respect the original lecture content and licensing.


## 🙏 Acknowledgments

- **Andrej Karpathy** for the incredible educational content
---

*"The best way to understand transformers is to build them from scratch!"* 🚀
