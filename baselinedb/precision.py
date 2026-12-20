"""The numeric precision of a run (fp8, int4, awq, bf16, ...), read from a model name or from setup text.

Precision is a setting of the run, not a different checkpoint: a quantised run stays with the full-precision model.

    split_name("Qwen3-32B-AWQ")                                -> ("Qwen3-32B", "awq")
    split_name("Qwen2.5-7B-Instruct (Q4_K_M)")                 -> ("Qwen2.5-7B-Instruct", "gguf-q4_k_m")
    from_text("zero-shot CoT, 4-bit quantized, temperature 0") -> "4bit"
    from_text("greedy decoding, bf16")                         -> "bf16"
"""
import re

# Name tokens, most specific first. Value = the stored label; None = a GGUF quant type, stored as "gguf-<type>".
_NAME_TOKENS = [
    (r"gptq[-_ ]?int4", "gptq-int4"), (r"gptq[-_ ]?int8", "gptq-int8"), (r"awq[-_ ]?int4", "awq"),
    (r"bnb[-_ ]?4[-_ ]?bit", "bnb-4bit"), (r"bnb[-_ ]?8[-_ ]?bit", "bnb-8bit"),
    (r"q[2-8]_k(?:_[sml])?", None), (r"q[48]_[01]", None),
    (r"gguf", "gguf"), (r"awq", "awq"), (r"gptq", "gptq"), (r"fp8(?:[-_ ]?dynamic)?", "fp8"), (r"nvfp4", "nvfp4"),
    (r"mxfp4", "mxfp4"), (r"mxfp8", "mxfp8"), (r"fp4", "fp4"), (r"w\d+a\d+", None), (r"int4", "int4"), (r"int8", "int8"),
    (r"nf4", "nf4"), (r"[2-8][-_ ]?bit", None), (r"mlx", "mlx"), (r"exl2", "exl2"),
]
_SEP = r"[-_ ./()\[\],]"
_NAME_RX = [(re.compile(rf"(?i)(?:^|{_SEP})({p})(?={_SEP}|$)"), v) for p, v in _NAME_TOKENS]

# In setup text a bare "8-bit" may be about something else (8-bit Adam, 8-bit images), so a precision word needs a
# quantisation word near it; formats that only mean quantisation (GGUF, AWQ, GPTQ, NF4, FP8 unless training) count alone.
_TEXT_RX = re.compile(
    r"(?i)\b(gguf|awq|gptq|nf4|nvfp4|mxfp4|mxfp8|fp4|fp8(?![- ]?(?:mixed|train))|w\d+a\d+|bitsandbytes|bnb[-_ ]?[48][-_ ]?bit"
    r"|q[2-8]_k(?:_[sml])?|q[48]_[01]"
    r"|(?:fp8|int[2-8]|[2-8][- ]?bit)[^.;]{0,25}?(?:\w*quant|precision|inference|weights?)"
    r"|\w*quant\w*[^.;]{0,25}?(?:fp8|int[2-8]|[2-8][- ]?bit|nf4))")
# Unquantised precisions: recorded only when no quantised format is stated next to them ("BF16 baseline, W4A4").
_FULL_RX = re.compile(r"(?i)\b(bf16|bfloat16|fp16|float16|half[- ]precision|fp32|float32|full[- ]precision|"
                      r"(?:no|without|non|un)[- ]?quantiz\w*)\b")
_FULL_LABEL = [("bf", "bf16"), ("fp16", "fp16"), ("float16", "fp16"), ("half", "fp16"), ("fp32", "fp32"),
               ("float32", "fp32")]


def _label(tok, value):
    """None marks a family whose label is the token itself: GGUF types ("gguf-q4_k_m"), wNaM schemes ("w4a16")."""
    if value is not None:
        return value
    t = tok.lower()
    if re.fullmatch(r"[2-8][-_ ]?bit", t):
        return t[0] + "bit"
    if t.startswith("w"):
        w, a = map(int, re.findall(r"\d+", t)[:2])
        # W16A16 / W32A32 are the unquantised baselines of quantisation papers
        return {16: "fp16", 32: "fp32"}[w] if w >= 16 and a >= 16 and w in (16, 32) else t
    return "gguf-" + t


def split_name(name):
    """(name without its quantisation tokens, quantisation label); label None when the name has none."""
    if not name:
        return name, None
    s, found = name, []
    for rx, v in _NAME_RX:
        m = rx.search(s)
        if m:
            found.append(_label(m.group(1), v))
            s = s[:m.start(1)] + s[m.end(1):]
    if not found:
        return name, None
    s = re.sub(r"\(\s*\)|\[\s*\]", "", s)
    s = re.sub(r"[-_ ]{2,}", "-", s).strip(" -_./,")
    found = [f for f in found if not (f == "gguf" and any(x.startswith("gguf-") for x in found))]
    return s, "+".join(dict.fromkeys(found))


# A match about the KV cache, a recurrent state or the activations alone is not about the model's weights.
_NOT_WEIGHTS = re.compile(r"(?i)(kv|cache|state|activation)s?\W{0,3}\w*\W{0,3}$")
_NOT_WEIGHTS_IN = re.compile(r"(?i)\b(kv\d*|cache|state|activations?)\b")
# "quantized", "quantisation", "GuidedQuant", "PTQ"; not "quantum" / "quantile" / "quantity".
_QUANT_WORD = re.compile(r"(?i)\w*quant(?:iz|is)\w*|\w+quant\b|\bquant\b(?!-ph)|\b[pq]tq\b")
_TRAINING = re.compile(r"(?i)\btrain|\boptimi[sz]er|\badam")


def from_text(text):
    """Precision stated in setup text (eval_setting / notes), or None. Every match is read; the most specific
    labels are kept ("Q8_0 quantized GGUF" -> gguf-q8_0, "NVFP4 weights" wins over a 4-bit state). With no
    quantised format, an unquantised precision ("bf16", "full precision", "no quantization") is returned."""
    if not text:
        return None
    labels = []
    for m in _TEXT_RX.finditer(text):
        if (_NOT_WEIGHTS.search(text[max(0, m.start() - 25):m.start()]) or _NOT_WEIGHTS_IN.search(m.group(0))
                or _TRAINING.search(text[m.start():m.end() + 25])):
            continue
        t = " " + m.group(0).lower() + " "
        lab = next((_label(mm.group(1), v) for rx, v in _NAME_RX if (mm := rx.search(t))), None)
        labels.append(lab or ("bnb" if "bitsandbytes" in t else "quantized"))
    if not labels:
        # A quantisation the vocabulary does not know ("GuidedQuant", a custom scheme) must not fall back to the
        # fp16 / bf16 mentioned beside it.
        if not re.search(r"(?i)\b(?:no|without|non|un)[- ]?quantiz", text):
            for m in _QUANT_WORD.finditer(text):
                near = text[max(0, m.start() - 25):m.end() + 25]
                if not _NOT_WEIGHTS_IN.search(near) and not _TRAINING.search(near):
                    return "quantized"
        return _full_precision(text)
    labels = [x for x in labels if not (x == "gguf" and any(y.startswith("gguf-") for y in labels))]
    labels = [x for x in labels if not (x == "fp4" and any(y in ("mxfp4", "nvfp4") for y in labels))]
    quant = [x for x in labels if x not in ("fp16", "fp32")]
    return "+".join(dict.fromkeys(quant or labels))


def _full_precision(text):
    labels = []
    for m in _FULL_RX.finditer(text):
        around = text[max(0, m.start() - 20):m.end() + 30]
        if _TRAINING.search(around) or re.match(r"(?i)\W{0,3}(kv|cache|activation)", text[m.end():m.end() + 12]):
            continue
        t = m.group(1).lower()
        labels.append(next((lab for k, lab in _FULL_LABEL if k in t), "full"))
    specific = [x for x in labels if x != "full"]
    return (specific or labels or [None])[0]
