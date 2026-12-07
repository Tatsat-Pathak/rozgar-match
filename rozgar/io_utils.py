import json
from pathlib import Path


def read_jsonl(p) -> list[dict]:
    """Read a .jsonl file (one record per line). Also accepts records an editor has pretty-printed."""
    txt, dec, out, i = Path(p).read_text(encoding="utf-8"), json.JSONDecoder(), [], 0
    while True:
        while i < len(txt) and txt[i] in " \t\r\n":
            i += 1
        if i >= len(txt):
            return out
        obj, i = dec.raw_decode(txt, i)
        out.append(obj)


def write_jsonl(p, rows, readable: bool = False) -> None:
    """One record per line. readable=True also writes <name>_readable.json (indented) for people."""
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    with p.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    if readable:
        p.with_name(p.stem + "_readable.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
