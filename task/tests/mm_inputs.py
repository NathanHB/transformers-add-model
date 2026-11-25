"""Deterministic inputs for the `generation` equivalence kind (grade_mm.py), from env.json's `equivalence.inputs`.

Inputs are built once, on the reference side, from a seed and the shapes the model's config implies, and saved in
ref.pt: the model under test gets the identical tensors and never rebuilds them. So the reference implementation may
size them (`probe:` below counts the feature vectors an image becomes with the reference's own code).

A builder returns a dict:
  batch     kwargs of the full forward pass
  padded    kwargs of the padded variant (one row left-padded, with its attention_mask), or None
  text      [B, S] bool: positions whose log-probabilities are graded (text tokens, not media placeholders)
  text_pad  the same for the padded variant (real text positions only)
  pad_row, pad_left   which row is left-padded, and by how many tokens
  gen       {"kwargs", "prompt_len", "new"} for greedy generation, or None
  trace     kwargs of one row, for the debugger trace
  meta      what was built (shapes, token counts), copied into the report

Values in a spec may be literals or "config:<dotted.path>", read from the model's config (sub-configs, dict keys and
list indices included: "config:vision_config.image_size.0").

Builder:
  media_tokens   LLaVA-style: in each row a placeholder token repeated once per media feature vector,
                 [text * at][start][token * n][end][text ...] up to `seq`, with the row's media tensors.
"""

import torch

SEED = 1  # equivalence.SEED + 1, as the text path's inputs


def value(v, config):
    """A literal, or "config:a.b.c" read from the config (attributes, dict keys, list indices)."""
    if isinstance(v, str) and v.startswith("config:"):
        obj = config
        for part in v[len("config:"):].split("."):
            if isinstance(obj, dict):
                obj = obj[part]
            elif isinstance(obj, (list, tuple)) and part.isdigit():
                obj = obj[int(part)]
            else:
                obj = getattr(obj, part)
        return obj
    if isinstance(v, list):
        return [value(x, config) for x in v]
    if isinstance(v, dict):
        return {k: value(x, config) for k, x in v.items()}
    return v


def draw(shape, g, dtype="float32", dist="normal", scale=1.0):
    shape = [int(s) for s in shape]
    if dist != "normal":
        raise ValueError(f"dist {dist!r}: only 'normal' is supported")
    return (torch.randn(shape, generator=g) * scale).to(getattr(torch, dtype))


def text_ids(n, vocab, avoid, g):
    """n random token ids in [0, vocab), none of them a special id the model treats differently (the media
    placeholder, start/end markers, `avoid`)."""
    avoid = {int(a) for a in avoid if a is not None}
    ids = torch.randint(0, vocab, (n,), generator=g)
    for a in avoid:  # deterministic remap, keeps the draw count fixed
        ids[ids == a] = (a + 1 + len(avoid)) % vocab
    while any(int(i) in avoid for i in ids):
        for a in avoid:
            ids[ids == a] = (a + 1) % vocab
    return ids


def _count_features(out):
    """Feature vectors a media encoder returned (tensor [.., N, D], list of them, or a ModelOutput)."""
    if not torch.is_tensor(out):
        for attr in ("pooler_output", "last_hidden_state", "image_embeds"):
            if getattr(out, attr, None) is not None:
                out = getattr(out, attr)
                break
    if isinstance(out, (list, tuple)):
        return sum(_count_features(o) for o in out)
    return out.numel() // out.shape[-1]


def _n_tokens(spec, config, model, row_media):
    """Placeholder tokens one row's media becomes: a literal / "config:" value, or a probe: the reference's own media
    encoder run on the row ("probe:<method>" or {"probe": "<method>", "kwargs": {...}}; without the kwargs when the
    method doesn't take them), counting feature vectors."""
    n = spec["n_tokens"]
    if isinstance(n, str) and n.startswith("probe:"):
        n = {"probe": n[len("probe:"):]}
    if isinstance(n, dict):
        fn = model
        for part in n["probe"].split("."):  # "model.get_image_features": a sub-module's method
            fn = getattr(fn, part)
        with torch.no_grad():
            try:
                return _count_features(fn(**row_media, **value(n.get("kwargs", {}), config)))
            except TypeError:  # another implementation's signature (the parity tool probes the agent's model)
                return _count_features(fn(**row_media))
    return int(value(n, config))


def media_tokens(spec, config, model, g):
    """spec: batch (2), seq (64), vocab, token_id, n_tokens, at (4), start_id / end_id (optional), avoid (special ids
    random text must not hit), pad_id (0), media {name: {shape (per row, no batch dim), dtype, scale}}, layout
    {name: "stack" (default: a new batch dim) | "cat" (concatenated along dim 0, e.g. image tiles)},
    padded {"row": 1, "left": 7} (that row left-padded with an attention_mask), gen {"prompt": P, "new": N}
    (P must reach past the media)."""
    B, S = int(spec.get("batch", 2)), int(spec.get("seq", 64))
    vocab = int(value(spec["vocab"], config))
    tok = int(value(spec["token_id"], config))
    start, end = value(spec.get("start_id"), config), value(spec.get("end_id"), config)
    avoid = [tok, start, end, *value(spec.get("avoid", []), config)]
    at = int(spec.get("at", 4))
    layout = spec.get("layout", {})
    media_rows = [{n: draw(**value(t, config), g=g) for n, t in spec["media"].items()} for _ in range(B)]

    def batched(rows):
        return {n: (torch.cat if layout.get(n) == "cat" else torch.stack)([r[n] for r in rows]) for n in rows[0]}

    def one(r):  # the media of one row, as a batch of one
        return {n: (v if layout.get(n) == "cat" else v[None]) for n, v in r.items()}

    def row_ids(n, length, pad_left=0):
        head = text_ids(at, vocab, avoid, g)
        mid = torch.tensor(([start] if start is not None else []) + [tok] * n + ([end] if end is not None else []))
        if pad_left + at + len(mid) + 1 > length:
            raise ValueError(f"seq {length} too short for {n} media tokens")
        tail = text_ids(length - pad_left - at - len(mid), vocab, avoid, g)
        pad = torch.full((pad_left,), int(value(spec.get("pad_id", 0), config) or 0))
        return torch.cat([pad, head, mid, tail]).long()

    counts = [_n_tokens(spec, config, model, one(r)) for r in media_rows]
    ids = torch.stack([row_ids(counts[i], S) for i in range(B)])
    batch = {"input_ids": ids, "attention_mask": torch.ones_like(ids), **batched(media_rows)}
    text = ids != tok
    padded = text_pad = None
    row = left = None
    if spec.get("padded"):
        row, left = int(spec["padded"].get("row", 1)), int(spec["padded"].get("left", 7))
        pids = ids.clone()
        pids[row] = row_ids(counts[row], S, pad_left=left)
        mask = torch.ones_like(pids)
        mask[row, :left] = 0
        padded = {"input_ids": pids, "attention_mask": mask, **batched(media_rows)}
        text_pad = (pids != tok) & mask.bool()
    gen = None
    if spec.get("gen"):
        P = int(spec["gen"].get("prompt", S // 2))
        if (text[:, :P].sum(1) == P).any():
            raise ValueError(f"gen.prompt {P} doesn't reach the media tokens")
        gen = {"kwargs": {"input_ids": ids[:, :P], "attention_mask": torch.ones_like(ids[:, :P]), **batched(media_rows)},
               "prompt_len": P, "new": int(spec["gen"].get("new", 10))}
    trace = {"input_ids": ids[:1], "attention_mask": torch.ones_like(ids[:1]), **one(media_rows[0])}
    meta = {"builder": "media_tokens", "token_id": tok, "media_tokens_per_row": counts, "seq": S,
            "text_positions": int(text.sum()), "padded_row": row, "pad_left": left,
            "media": {n: list(v.shape) for n, v in batch.items() if n not in ("input_ids", "attention_mask")}}
    return {"batch": batch, "padded": padded, "text": text, "text_pad": text_pad, "pad_row": row, "pad_left": left,
            "gen": gen, "trace": trace, "meta": meta}


BUILDERS = {"media_tokens": media_tokens}


def build_inputs(spec, config, model):
    if spec.get("builder") not in BUILDERS:
        raise ValueError(f"equivalence.inputs.builder {spec.get('builder')!r}: one of {', '.join(BUILDERS)}")
    g = torch.Generator().manual_seed(SEED)
    return BUILDERS[spec["builder"]](spec, config, model, g)
