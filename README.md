# TinyLM

TinyLM is a project to build and train a 17M-parameter decoder-only language model from scratch in Python and PyTorch.

## Completed milestones

### Byte-level BPE tokenizer

Built an 8,192-token tokenizer with UTF-8 byte encoding, deterministic merge training, an end-of-document token, and JSON save/load. Trained vocabularies on 4 MiB and 24 MiB samples and verified exact round trips on the same 129 held-out documents. [Tokenizer implementation and benchmarks](tokenizer/README.md)
