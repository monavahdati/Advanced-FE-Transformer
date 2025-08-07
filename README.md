# Advanced FE Transformer

A PyTorch-based implementation of an advanced feature embedding Transformer model, designed for binary classification tasks with structured input data.

## 📌 Key Features

- Custom linear feature embedding
- Positional encoding for sequential awareness
- Transformer encoder layers with dropout and layer normalization
- Global average pooling for robust aggregation
- Optimized with AdamW optimizer and BCEWithLogitsLoss

## 🧠 Architecture

```python
Advanced_FE_Transformer(
    input_dim=7,
    embed_size=256,
    num_heads=8,
    num_layers=4,
    forward_expansion=4,
    dropout=0.3,
    num_classes=1,
    max_len=50000
)
