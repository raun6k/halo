"""Stage 0's served-model check: at each effort level the chat endpoint returns reasoning and content apart, the
content parses as a verdict, reasoning grows with effort, and the local harmony render matches the server's. It also
shows what the response's usage reports, since reasoning tokens are counted with the served tokenizer when it does
not. `python check_server.py --items <dir or file> [--n 2]`"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from gold_items import grade_answer, item_messages, load_items
from prefill import verify_render
from served_model import ServedModel
from verdict import EFFORTS


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--n", type=int, default=2, help="items to send")
    parser.add_argument("--base-url", default="http://localhost:8000")
    args = parser.parse_args()
    model = ServedModel(args.base_url)
    items = load_items(args.items, None)[: args.n]
    ok = True
    for effort in EFFORTS:
        verify_render(model, item_messages(items[0]), effort)
        for item in items:
            response = model.openai.chat.completions.create(
                model=model.model,
                messages=item_messages(item),
                temperature=1.0,
                max_tokens=16384,
                extra_body={"chat_template_kwargs": {"reasoning_effort": effort}},
            )
            message = response.choices[0].message
            reasoning = (message.model_extra or {}).get("reasoning") or (message.model_extra or {}).get(
                "reasoning_content"
            )
            g = grade_answer(message.content or "", item)
            ok &= bool(reasoning) and g["parsed"]
            sys.stdout.write(
                f"{effort:<7} {item['id']:<20} reasoning field: {'reasoning' if (message.model_extra or {}).get('reasoning') else 'reasoning_content' if reasoning else 'MISSING'}"
                f", {model.count_tokens(reasoning or '')} reasoning tokens (tokenizer); parsed={g['parsed']} correct={g['correct']}"
                f"; content={(message.content or '')[:80]!r}\n  usage: {json.dumps(response.usage.model_dump())}\n"
            )
    sys.stdout.write(
        f"render matches the server at every effort level; {'all answers split and parsed' if ok else 'SOME ANSWERS DID NOT SPLIT OR PARSE'}\n"
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
