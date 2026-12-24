# TinyLM

TinyLM is a from-scratch decoder-only language model and a standalone Rust CPU inference engine. The project covers byte-level BPE, dataset preparation, PyTorch pretraining, evaluation, and running the trained model in Rust.

## Baseline configuration

TinyLM-17M uses eight pre-norm transformer blocks, six attention heads of width 64, a 384-wide embedding, a 1,536-wide GELU feed-forward layer, learned positions for 256 tokens, tied input and output embeddings, and 0.1 training dropout. Implement attention with PyTorch tensor primitives and train from random initialization. The expected parameter count is 17,440,512 with bias-enabled linear layers, affine LayerNorm, and a bias-free output head. Verify the count in code.

Completed milestones are recorded in [PROGRESS.md](PROGRESS.md).
