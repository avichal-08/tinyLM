# used for encoding and decoding through cli

import argparse
import json
from pathlib import Path

from .bpe import ByteBPETokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="encode or decode TinyLM tokens")
    parser.add_argument("action", choices=("encode", "decode"))
    parser.add_argument("value", help="text to encode or a JSON list of token ids to decode")
    args = parser.parse_args()

    path = Path(__file__).resolve().parent.parent / "data" / "tokenizer" / "tokenizer.json"
    try:
        tokenizer = ByteBPETokenizer.load(path)
        if args.action == "encode":
            print(json.dumps(tokenizer.encode(args.value)))
        else:
            token_ids = json.loads(args.value)
            if not isinstance(token_ids, list) or any(type(token_id) is not int for token_id in token_ids):
                raise ValueError("provide a JSON list of integer token ids")
            print(tokenizer.decode(token_ids))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
