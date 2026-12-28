import random
import tempfile
import unittest
from pathlib import Path

from tokenizer import EOD_TOKEN, ByteBPETokenizer
from tokenizer.pair_counts import count_pairs
from tokenizer.pair_merge import merge_pair
from tokenizer.trainer import train_merges


class ByteBPETokenizerTest(unittest.TestCase):
    def test_byte_ids_and_unicode_round_trips(self):
        tokenizer = ByteBPETokenizer()
        self.assertEqual(tokenizer.encode("Aé🙂"), [65, 195, 169, 240, 159, 153, 130])
        text = "\x00e\u0301_42!\r\n\t  नमस्ते 中文 🙂"
        trained = ByteBPETokenizer.train([text] * 3, vocab_size=280)
        self.assertEqual(trained.decode(trained.encode(text)), text)
        self.assertEqual(trained.encode(""), [])
        self.assertEqual(trained.decode([]), "")

    def test_pair_counts_and_non_overlapping_merge(self):
        self.assertEqual(count_pairs([[97, 97, 97], [98]]), {(97, 97): 2})
        self.assertEqual(merge_pair([97, 97, 97], (97, 97), 256), [256, 97])

    def test_training_does_not_merge_across_boundaries(self):
        tokenizer = ByteBPETokenizer.train(["a", "b", "a!"], vocab_size=260)
        self.assertEqual(tokenizer.merges, ())
        self.assertEqual(tokenizer.vocab_size, 257)

    def test_encoding_uses_learned_order(self):
        tokenizer = ByteBPETokenizer([(97, 98), (98, 99), (256, 99)])
        self.assertEqual(tokenizer.encode("abc"), [258])
        self.assertEqual(tokenizer.decode([258]), "abc")

    def test_special_tokens_are_opt_in(self):
        tokenizer = ByteBPETokenizer(special_tokens=(EOD_TOKEN, "<x>", "<x>more"))
        marker_id = tokenizer.special_tokens[EOD_TOKEN]
        text = "one" + EOD_TOKEN + "two<x>more"
        self.assertNotIn(marker_id, tokenizer.encode(text))
        ids = tokenizer.encode(text, allowed_special=tokenizer.special_tokens)
        self.assertEqual(ids, [111, 110, 101, marker_id, 116, 119, 111, 258])
        self.assertEqual(tokenizer.decode(ids), text)
        with self.assertRaises(ValueError):
            tokenizer.encode(text, allowed_special={"<unknown>"})

    def test_save_and_load_preserve_id_assignments(self):
        tokenizer = ByteBPETokenizer.train(["abracadabra", "ababa"], vocab_size=264)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tokenizer.json"
            tokenizer.save(path)
            restored = ByteBPETokenizer.load(path)

        self.assertEqual(restored.merges, tokenizer.merges)
        self.assertEqual(restored.special_tokens, tokenizer.special_tokens)
        self.assertEqual(restored.encode("abracadabra"), tokenizer.encode("abracadabra"))

    def test_incremental_training_matches_a_full_recount(self):
        rng = random.Random(0)
        for _ in range(30):
            pieces = [bytes(rng.choices(b"abcd", k=rng.randrange(12))) for _ in range(40)]
            sequences = [list(piece) for piece in pieces]
            expected = []
            for new_id in range(256, 288):
                counts = count_pairs(sequences)
                if not counts:
                    break
                pair = min(counts, key=lambda pair: (-counts[pair], pair))
                expected.append(pair)
                sequences = [merge_pair(ids, pair, new_id) for ids in sequences]

            self.assertEqual(train_merges(pieces, 32), expected)
            self.assertEqual(train_merges(reversed(pieces), 32), expected)
