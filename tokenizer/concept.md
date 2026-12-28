# How tokenizers turn text into model inputs

Type `hello` at the start of a line, then type `hello` after a space. A tokenizer can assign those two versions different IDs. It can also divide an emoji into tokens that look like nothing on their own. Both choices follow from the same job. The tokenizer needs a finite vocabulary of pieces that can represent whatever text it receives.

## Text, bytes, tokens, and IDs

Unicode assigns numbers called *code points* to characters and other text elements. UTF-8 writes those code points as bytes. One character you see on screen can be composed of several code points, so even counting visible characters takes a rule of its own.

| Text | Unicode code points | UTF-8 bytes in hex |
| --- | --- | --- |
| `A` | `U+0041` | `41` |
| `é` | `U+00E9` | `C3 A9` |
| `e` followed by a combining acute accent | `U+0065 U+0301` | `65 CC 81` |
| `🙂` | `U+1F642` | `F0 9F 99 82` |

The two versions of `é` can look identical. A tokenizer that preserves the bytes sees two different inputs and can give them different IDs. A tokenizer with Unicode normalization can make some such forms equivalent first. That decision changes what the decoder can recover. If normalization changes the source, decoding recovers the normalized form wherever that change took place.

A *token* is a piece in the vocabulary, such as one byte, several bytes that spell `hello`, or a reserved boundary marker. A *token ID* is the integer assigned to that piece. The ID is an address. Token `501` can represent a shorter string than token `12`, and IDs that are close together can represent completely unrelated pieces.

## Why the model needs token IDs

An embedding table has one row per ID. Feed it three token IDs and it fetches three vectors. During next-token training, the model predicts a score for each vocabulary entry from the tokens it has seen so far.

```text
encoded document   [  42,  713,  256, 8191 ]
input IDs          [  42,  713,  256       ]
target IDs         [ 713,  256, 8191       ]
```

The model learns to predict `713` after `42`, then `256` after that prefix, then `8191`. The tokenizer assigned the IDs before model training began. If you rebuild the tokenizer and ID `713` now means something else, the embedding row and the prediction for `713` still carry the old meaning. That is why a trained model needs its original tokenizer and its exact encoding rules.

## The units a tokenizer can use

| Starting point | What it buys you | Where it costs you |
| --- | --- | --- |
| Words | Common words take one slot each. | Names, numbers, typos, and new forms need a growing vocabulary or an unknown-word rule. Word boundaries also vary across writing systems. |
| Unicode code points | A large share of text can be represented with short sequences of basic units. | Coverage depends on which code points the vocabulary includes. Combining marks and emoji sequences can take several units. |
| Bytes | A vocabulary of 256 entries covers every byte in valid UTF-8 text. | Common strings are repeated many times as individual bytes, and many scripts use several bytes per code point. |
| Learned subwords | Frequently seen strings can occupy one slot while rarer strings use smaller pieces. | Results depend on the training data, the learning rule, and where the tokenizer allows pieces to cross boundaries. |

Byte-level BPE combines the last two ideas. Keep all 256 byte values so any valid UTF-8 string can be represented. Spend extra vocabulary slots on byte sequences that occur often enough to justify a single ID.

## Splitting rules decide what BPE can learn

Many tokenizers follow the same pipeline. Normalize if desired, split the text, segment each piece into subwords, then add any required special tokens. Each stage makes a different decision. The initial split, sometimes called *pre-tokenization*, determines which stretches of text the subword algorithm can consider together.

TinyLM splits `"red apple!"` into `"red"`, `" apple"`, and `"!"`. That lets BPE learn a token containing `" apple"` if it occurs often. The merge trainer cannot learn `"apple!"` under these rules because `!` begins another piece. There is also no merge across the boundary between `"red"` and `" apple"`.

Keeping the leading space is useful because spaces belong to the original text and patterns often repeat with them attached. The trade-off is that `"apple"` at the start of a line and `" apple"` mid-sentence can learn different segmentations. Rules for spaces, punctuation, and digits influence the vocabulary even when the BPE algorithm itself stays the same.

The regex is a practical design choice for this project. A language written without spaces or a dataset full of source code might warrant different boundaries. Changing those boundaries changes the strings the trainer is allowed to learn.

## BPE training learns an ordered list of pairs

Start with the corpus `abab`, `abab`, `aba`. Each document in this example is one piece. Initially `a` is byte ID `97` and `b` is `98`.

| Piece | Frequency | Initial IDs |
| --- | ---: | --- |
| `abab` | 2 | `[97, 98, 97, 98]` |
| `aba` | 1 | `[97, 98, 97]` |

The pair `(97, 98)` occurs twice in `abab` and once in `aba`. Its training count is `2 × 2 + 1 × 1 = 5`. `(98, 97)` occurs once per piece for a count of `3`. Merge `(97, 98)` first and give it ID `256`.

| Piece | IDs after merge 1 | Pairs after merge 1 |
| --- | --- | --- |
| `abab` | `[256, 256]` | `(256, 256)` |
| `aba` | `[256, 97]` | `(256, 97)` |

Now `(256, 256)` wins with a weighted count of `2`. Give it ID `257`. Its bytes are the bytes of token `256` followed by the bytes of token `256` again, which spells `abab`. A merge can build on an earlier merge, which is how useful pieces grow beyond two bytes.

Pair counts include overlapping neighbors. `aaa` contains `aa` at offsets 0 and 1. When applying the pair, consuming the first two `a` tokens leaves the last one alone. That is why a count of two in this example gives only one replacement. BPE is greedy. It picks a pair from the current counts and moves on, with no search over all possible vocabularies. [Sennrich et al. on BPE for subword segmentation](https://aclanthology.org/P16-1162/)

### Incremental pair counting

A straightforward trainer could recount every pair after every merge. TinyLM totals identical pieces once and multiplies their pair counts by how often each piece occurs. It also keeps an index from pairs to the pieces containing them.

When a winning pair is merged, only those indexed pieces can acquire or lose neighbors. For each one, the trainer subtracts the old local counts from the new local counts and adds the weighted difference to the global totals. A heap tracks likely winners. Old entries can stay in the heap until they reach the top, where their stored count is checked against the current total. This makes a difference once you have thousands of merge rounds and most pieces stay untouched in any given round.

## BPE encoding follows merge rank

Training chooses the highest-count pair in the corpus. Encoding a new piece uses the learned order to settle conflicts between pairs that are now available. There is no corpus recount at this stage.

Suppose a tokenizer learned these rules in the following order.

```text
rank 0   c + d    -> cd
rank 1   a + b    -> ab
rank 2   ab + c   -> abc
```

Given `abcd`, both `a + b` and `c + d` are initially available. `c + d` has the earlier rank, so it goes first. Then `a + b` merges and the result is `ab | cd`. The vocabulary also contains `abc`, but the merge that creates it needs a separate `c`, which was already consumed. This is why a tokenizer JSON stores the ordered rules. Knowing the set of strings in the vocabulary is insufficient to reproduce BPE encoding.

## Decoding can cross token boundaries

To decode, expand each ordinary token into its sequence of bytes, concatenate the results, and decode the complete byte sequence as UTF-8. The tokens themselves may end mid-character. For instance, two byte IDs `[195, 169]` decode to `é` together. The first byte alone signals the beginning of a two-byte UTF-8 sequence and needs the second byte before a strict decoder can emit a character.

This matters when reading text a token at a time. A streaming decoder should keep incomplete bytes between updates and emit the character when the sequence is complete. Applying replacement decoding independently to each token can display `�` even when the combined bytes encode valid text. Replacement decoding is useful when the full byte sequence is genuinely incomplete or invalid and you need displayable output.

## Special tokens carry structure

An end-of-document ID marks a boundary between documents packed into one training stream. The model can learn to predict that ID because it appears in the target sequence. A padding token, if the model uses one, fills unused positions in a batch. The training code still needs to mask those positions where appropriate. A token ID alone changes no attention or loss behavior.

TinyLM registers `<|endofdocument|>` as the visible spelling of its boundary token. If that exact spelling appears in an article about language models, ordinary encoding treats it as literal article text. The data pipeline appends the actual reserved ID after encoding the document. Keeping these operations separate allows the training code to place boundaries deliberately.

## Other subword algorithms

**WordPiece** also uses a fixed subword vocabulary. In BERT's implementation, encoding looks for the longest vocabulary piece that fits at the current position. Continuation pieces have a marker such as `##`, and the implementation can emit an unknown token if the word cannot be segmented. This greedy search uses the vocabulary entries directly. [BERT tokenizer implementation](https://github.com/google-research/bert/blob/master/tokenization.py)

**Unigram** learns probabilities for candidate pieces. Several full segmentations can cover one string, so the tokenizer can compare their total scores with dynamic programming. A unigram tokenizer can select the highest-scoring segmentation or sample alternatives during training. [Kudo on unigram subword segmentation](https://aclanthology.org/P18-1007/)

Both approaches still need answers to the surrounding questions. How is whitespace represented? Is the input normalized? How are rare characters handled? Which IDs are reserved? Two tokenizers can use the same subword algorithm and produce very different sequences because of those decisions and the data they saw.

## Vocabulary size trades model width for sequence length

More vocabulary entries give the tokenizer room to learn longer or more specific pieces. When those pieces occur in the input, the resulting sequence can use fewer positions. In TinyLM, the context limit is 256 **tokens**. A document that tokenizes into 200 IDs fits within that many positions. The same document at 300 IDs needs truncation or another window.

Every vocabulary entry also needs an embedding row. An `8192 × 384` table contains 3,145,728 parameters. TinyLM's planned tied embeddings let the input lookup and output head share those weights, while the model still computes a score for every vocabulary item. Doubling the vocabulary doubles the number of rows and the number of scores computed at each position. The payoff depends on how much useful sequence length the new entries save, and how often the training data uses them.

## Held-out text tells you how the tokenizer generalizes

Set aside whole documents before learning merges, then give the same held-out documents to each tokenizer you want to compare. Count the resulting IDs and verify that decoding recovers the original. In TinyLM's experiments, the 24 MiB fit used fewer IDs on the shared holdout while keeping the vocabulary size fixed. That measures sequence length on those documents. Model loss, factual accuracy, and generation quality require their own evaluation. The measurements are in the [TinyLM tokenizer reference](README.md#cpu-benchmarks).

Three checks help explain the result.

- **Bytes per token** divides the total raw UTF-8 bytes by the total encoded tokens. On the same text, a higher value means fewer model positions are needed. Disk size depends separately on how the IDs are stored. Across languages, bytes per token also reflects how many bytes UTF-8 uses for each script, so inspect tokens per comparable passage too.
- **Document length and single-byte share** show where an average hides problems. Check long documents and inspect how math, identifiers, accented characters, and other scripts split. A raw byte token can represent ordinary punctuation, a space, or a fragment of a longer character. Its presence can be entirely expected.
- **Exact round trips and repeatable IDs** catch different kinds of errors. A round trip catches lost bytes. Fixed input and ID fixtures catch changes to splitting, merge order, or vocabulary assignment even when both versions still decode to the same string.
