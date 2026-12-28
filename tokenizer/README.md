# TinyLM tokenizer

TinyLM uses a byte-level BPE tokenizer written in Python with the standard library. Its vocabulary is learned from text, then frozen so the same input produces the same IDs throughout model training and evaluation. For an explanation of what those IDs represent and why the algorithm works, read [Tokenizer concepts](concept.md).

## Vocabulary layout

| IDs at the 8,192-token target | Count | Meaning |
| --- | ---: | --- |
| `0–255` | 256 | Individual UTF-8 byte values |
| `256–8190` | 7,935 | Learned merges in training order |
| `8191` | 1 | `<\|endofdocument\|>` |

The requested size includes special tokens. Training returns a smaller vocabulary if it runs out of pairs to merge, and special IDs follow the last actual merge. Read `tokenizer.vocab_size` and `tokenizer.special_tokens` from the trained tokenizer before building a model or writing token shards.

## Training and encoding

1. **Split the text.** A Unicode-aware regex separates runs of letters and other non-decimal word characters, decimal digits, punctuation and symbols, underscores, and whitespace. One leading ASCII space can travel with the next run, so `"the world!"` becomes `"the"`, `" world"`, and `"!"`. Every character is preserved. Merges stay within a piece and pieces stay within their source document.
2. **Learn merges from the training split.** The trainer counts each distinct piece once, weighting its pairs by how often the piece occurs. A heap picks the pair with the highest current count. Ties are broken by the pair's IDs in ascending order. After each merge, the trainer updates counts only for pieces that contained the winning pair.
3. **Apply the learned rules.** Encoding starts from UTF-8 byte IDs and repeatedly applies the available pair learned earliest. Occurrences of that pair are replaced left to right without overlap. A per-tokenizer cache stores up to 4,096 encoded pieces so repeated text chunks can reuse earlier work.
4. **Decode the bytes.** Each ID expands into bytes. The decoder joins all the bytes before decoding UTF-8. This preserves text even when a Unicode character spans several tokens. The default `errors="strict"` raises on an incomplete UTF-8 sequence.

## Python example

Run from the repository root. This example requests a small vocabulary and trains on two documents.

```python
from tokenizer import ByteBPETokenizer, EOD_TOKEN

documents = ["the blue sky", "the blue sea"]
tokenizer = ByteBPETokenizer.train(documents, vocab_size=270)
tokenizer.save("tokenizer.json")

tokenizer = ByteBPETokenizer.load("tokenizer.json")
text = "the blue sky 🙂"
ids = tokenizer.encode(text)
assert tokenizer.decode(ids) == text

document_ids = [*ids, tokenizer.special_tokens[EOD_TOKEN]]
```

`encode` treats special marker spellings in raw input as ordinary text. Append the reserved ID explicitly when packing documents. To parse special markers in trusted, already formatted input, pass `allowed_special={EOD_TOKEN}` to `encode`. Decoding a reserved ID writes its marker spelling into the output.

## Saved JSON format

```json
{
  "version": 1,
  "merges": [[97, 98], [256, 97]],
  "special_tokens": ["<|endofdocument|>"]
}
```

The first pair gets ID `256` and expands to `b"ab"`. The second gets ID `257` and expands to `b"aba"`. The marker gets ID `258`. The byte vocabulary is implicit, and loading rebuilds it and the merge table from the saved order. Version `1` uses the splitting rules in [bpe.py](bpe.py). Keep the tokenizer JSON with any model trained using its IDs.

## CPU benchmarks

We trained two experimental vocabularies on a roughly 60/40 mixture of FineWeb-Edu-Dedup and Cosmopedia v2 **by UTF-8 bytes**. The 24 MiB sample included the original 4 MiB sample. Both tokenizers were evaluated on the same 129 held-out documents from the two sources. [SmolLM-Corpus dataset card](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus)

| Metric | 4 MiB sample | 24 MiB sample |
| --- | ---: | ---: |
| Training documents | 984 | 5,862 |
| Vocabulary size | 8,192 | 8,192 |
| Fit time | 17.57 s | 50.97 s |
| Peak training process RAM | 80.3 MiB | 162.9 MiB |
| FineWeb held-out tokens | 88,567 | 87,883 |
| Cosmopedia held-out tokens | 48,099 | 47,558 |
| Total held-out tokens | 136,666 | 135,441 |
| UTF-8 bytes per held-out token | 3.95 | 3.99 |

The larger sample used 1,225 fewer tokens on the same 540,150 held-out bytes, a reduction of 0.90%. All held-out documents round-tripped exactly. Fit time and peak working set were measured in the local training process. Collection, model save/load, and held-out scoring were outside the measurement. Counts exclude end-of-document tokens.

## Source files and tests

| File | Responsibility |
| --- | --- |
| [bpe.py](bpe.py) | Text splitting, encoding and decoding, special tokens, and JSON persistence |
| [trainer.py](trainer.py) | Weighted pair counts, heap priorities, and incremental merge training |
| [pair_counts.py](pair_counts.py) | Counting adjacent pairs within sequences |
| [pair_merge.py](pair_merge.py) | Replacing one learned pair without overlap |

```sh
python -B -m unittest discover -s tests -v
```

The [tests](../tests/test_tokenizer.py) cover Unicode round trips, merge order, boundaries, special markers, save/load, and agreement between the incremental trainer and a full recount.
