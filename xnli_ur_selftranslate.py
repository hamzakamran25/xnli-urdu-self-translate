#!/usr/bin/env python3
"""
Partial reproduction of Etxaniz et al. 2024, "Do Multilingual Language Models Think
Better in English?" (arXiv:2308.01223) on XNLI Urdu with XGLM, plus a Roman Urdu probe.

Settings (all zero-shot, score 3 filled-in prompts, pick highest log-likelihood):
  direct          Urdu test set, Urdu prompt words (authors' harness: xnli_ur)
  self_translate  XGLM's own English translation (authors' release: juletxara/xnli_mt/<xglm>)
  mt_nllb         NLLB-200-3.3B English translation (juletxara/xnli_mt/nllb-200-3.3B)
  english         original English test set (upper bound, authors' xnli_en)
  direct_roman            1,000-example subset (seed 42), LLM-transliterated to Roman Urdu
  self_translate_roman    XGLM translates the Roman Urdu subset to English (authors' 4-shot prompt)

Scoring is a re-implementation of the authors' lm-evaluation-harness fork
(juletx/lm-evaluation-harness@translation, lm_eval/tasks/xnli.py):
  text  = premise + ", " + QW + "? " + LABEL + ", " + hypothesis
  score = loglikelihood_rolling(text) = sum_i log p(tok_i | </s>, tok_<i), no length norm.

Runs on Kaggle, Colab (as a notebook cell, so Drive can mount) or a local GPU.
Every stage writes to OUT_DIR and is skipped/resumed from those files on re-run.
Configure with environment variables (see CFG). LIMIT=N runs a smoke test on N rows.
"""
import os, sys, json, time, random, re, gc, csv, platform, subprocess, importlib, importlib.util

# ----------------------------------------------------------------------------- config
CFG = dict(
    xglm=os.environ.get("XGLM_MODEL", "facebook/xglm-2.9B"),      # or facebook/xglm-1.7B
    xglm_dtype=os.environ.get("XGLM_DTYPE", "auto"),               # auto|float32|float16|int8|int4
    tokens_per_batch=int(os.environ.get("TOKENS_PER_BATCH", "512")),  # scoring batch budget
    gen_bs=int(os.environ.get("GEN_BS", "16")),                    # XGLM self-translate batch
    translit_backend=os.environ.get("TRANSLIT_BACKEND", "hf"),     # hf | anthropic
    translit_hf_model=os.environ.get("TRANSLIT_HF_MODEL", "Qwen/Qwen2.5-7B-Instruct"),
    translit_api_model=os.environ.get("TRANSLIT_API_MODEL", "claude-sonnet-5-5"),
    translit_bs=int(os.environ.get("TRANSLIT_BS", "16")),
    roman_n=1000, roman_seed=42, check_n=200,
    roman_selftranslate=os.environ.get("ROMAN_SELFTRANSLATE", "1") == "1",
    limit=int(os.environ.get("LIMIT", "0")),
    cache_models_in_out=os.environ.get("CACHE_MODELS_IN_OUT", "0") == "1",
)
N_FULL = 5010
LABELS = ["entailment", "neutral", "contradiction"]
# Prompt words: question word + (entail, neutral, contradict). ur/en copied from the harness.
WORDS = {
    "ur": ("صحیح", "جی ہاں", "اس لئے", "نہیں"),
    "en": ("right", "Yes", "Also", "No"),
    # Roman-script spelling of the harness's Urdu words (our choice; not from the paper).
    "roman": ("sahi", "ji haan", "is liye", "nahin"),
}
# Authors' self-translate shots: first 4 FLORES-200 dev sentences with len(src) < 100
# (translate_dataset_few_shot.py, shots=4). Extracted from flores200_dataset.tar.gz, dev lines 3-6.
FLORES_SHOTS = [
    ("پائلٹ کو اسکواڈرن لیڈر ڈیلوکرٹ پٹاوی کے نام سے شناخت کیا گیا۔",
     "The pilot was identified as Squadron Leader Dilokrit Pattavee."),
    ("مقامی میڈیا نے بتایا کہ ہوائی اڈے کی ایک آگ بھجانے والی گاڑی کاروائی کرتے وقت الٹ گئی۔",
     "Local media reports an airport fire vehicle rolled over while responding."),
    ("28 سالہ ویدال نے سیویلا سے تین سیزن قبل بارسا کو جوائن کیا تھا۔",
     "28-year-old Vidal had joined Barça three seasons ago, from Sevilla."),
    ("کیٹالن-کیپٹل کو منتقل ہونے کے بعد وڈال نے اس کلب کے لئے 49 گیم کھیلے۔",
     "Since moving to the Catalan-capital, Vidal had played 49 games for the club."),
]
# Few-shot transliteration examples (hand-written, not from XNLI or FLORES).
TRANSLIT_SYSTEM = (
    "You transliterate Urdu written in Perso-Arabic script into Roman Urdu, i.e. Urdu "
    "written in Latin letters the way people in Pakistan commonly type it. Transliterate "
    "only: do not translate, paraphrase, correct, add or drop words. Keep numbers, names "
    "and punctuation. Write English loanwords with their normal English spelling. "
    "Reply with the transliteration only, on one line."
)
TRANSLIT_SHOTS = [
    ("یہ کتاب بہت دلچسپ ہے، میں نے اسے دو دن میں ختم کر لیا۔",
     "Yeh kitaab bohat dilchasp hai, main ne isay do din mein khatam kar liya."),
    ("مجھے نہیں معلوم کہ اس نے ایسا کیوں کہا۔",
     "Mujhe nahin maloom ke us ne aisa kyun kaha."),
    ("حکومت نے نئی پالیسی کا اعلان کیا ہے جس سے کسانوں کو فائدہ ہوگا۔",
     "Hukoomat ne nayi policy ka elaan kiya hai jis se kisaanon ko faida hoga."),
    ("ہم بازار گئے لیکن دکانیں بند تھیں۔",
     "Hum bazaar gaye lekin dukaanen band theen."),
    ("اس کمپنی میں 500 ملازمین کام کرتے ہیں۔",
     "Is company mein 500 mulazimeen kaam karte hain."),
]
# Authors' released accuracies, lm_eval/results/xglm/<m>/<m>_xnli{,-mt,-mt_xglm}_0-shot.json
PAPER_ACC = {
    "facebook/xglm-2.9B": dict(direct=0.40099800399201596, self_translate=0.4223552894211577,
                               mt_nllb=0.4536926147704591, english=0.5107784431137724),
    "facebook/xglm-1.7B": dict(direct=0.39500998003992016, self_translate=0.41936127744510976,
                               mt_nllb=0.4419161676646707, english=0.49680638722554893),
}


# ----------------------------------------------------------------------------- setup
def pip_install(*pkgs):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)


def ensure_deps():
    need = {"pandas": "pandas", "sklearn": "scikit-learn", "sentencepiece": "sentencepiece",
            "accelerate": "accelerate", "huggingface_hub": "huggingface_hub",
            "transformers": "transformers", "torch": "torch"}
    if CFG["translit_backend"] == "anthropic":
        need["anthropic"] = "anthropic"
    missing = [p for m, p in need.items() if importlib.util.find_spec(m) is None]
    if missing:
        pip_install(*missing)


def pick_out_dir():
    if os.environ.get("OUT_DIR"):
        out = os.environ["OUT_DIR"]
    elif os.path.isdir("/kaggle/working"):
        out = "/kaggle/working/xnli_ur_repro"
    elif importlib.util.find_spec("google.colab") is not None:
        try:
            from google.colab import drive
            drive.mount("/content/drive")
            out = "/content/drive/MyDrive/xnli_ur_repro"
        except Exception as e:  # e.g. run via `!python`, where mount cannot prompt
            print(f"!!! Drive mount failed ({e}); results go to local disk and are lost on "
                  "disconnect. Run this file as a notebook cell instead.")
            out = "/content/xnli_ur_repro"
    else:
        out = os.path.abspath("xnli_ur_repro")
    if CFG["limit"]:
        out += f"_smoke{CFG['limit']}"
    os.makedirs(out, exist_ok=True)
    src = os.environ.get("RESUME_FROM")  # e.g. /kaggle/input/<prev-notebook-output>/xnli_ur_repro
    if src and os.path.isdir(src):
        import shutil
        for root, _, files in os.walk(src):
            for fn in files:
                dst = os.path.join(out, os.path.relpath(os.path.join(root, fn), src))
                if not os.path.exists(dst):
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    shutil.copy2(os.path.join(root, fn), dst)
        print("resumed files from", src)
    return out


ensure_deps()
OUT = pick_out_dir()
if CFG["cache_models_in_out"]:
    os.environ.setdefault("HF_HOME", os.path.join(OUT, "hf_cache"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
import torch
import transformers
from transformers import AutoTokenizer, AutoModelForCausalLM
from huggingface_hub import hf_hub_download
from sklearn.metrics import f1_score, accuracy_score

DEV = "cuda" if torch.cuda.is_available() else "cpu"
XSHORT = CFG["xglm"].split("/")[-1]
P = lambda *a: os.path.join(OUT, *a)


def jload(path, default):
    return json.load(open(path)) if os.path.exists(path) else default


def jsave(obj, path):
    tmp = path + ".tmp"
    json.dump(obj, open(tmp, "w"), indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def tick(stage, seconds):
    """Accumulate measured wall-clock seconds per stage (survives resumes)."""
    rt = jload(P("runtime.json"), {})
    rt.setdefault(stage, {"seconds": 0.0})
    rt[stage]["seconds"] = round(rt[stage]["seconds"] + seconds, 1)
    rt[stage]["gpu"] = torch.cuda.get_device_name(0) if DEV == "cuda" else "cpu"
    jsave(rt, P("runtime.json"))


def log_env(extra=None):
    env = jload(P("env.json"), {"runs": []})
    run = {
        "started": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "platform": platform.platform(), "python": platform.python_version(),
        "torch": torch.__version__, "transformers": transformers.__version__,
        "cuda": torch.version.cuda,
        "gpus": [dict(name=torch.cuda.get_device_name(i),
                      mem_gb=round(torch.cuda.get_device_properties(i).total_memory / 2**30, 1))
                 for i in range(torch.cuda.device_count())],
        "cfg": CFG,
    }
    run.update(extra or {})
    env["runs"].append(run)
    jsave(env, P("env.json"))


def free():
    gc.collect()
    if DEV == "cuda":
        torch.cuda.empty_cache()


# ----------------------------------------------------------------------------- stage 1: data
def read_tsv(path):
    return pd.read_csv(path, sep="\t", quoting=csv.QUOTE_NONE, keep_default_na=False,
                       dtype={"premise": str, "hypothesis": str, "label": int})


def stage_data():
    path = P("data", "xnli_ur_all.csv")
    if os.path.exists(path):
        return pd.read_csv(path, keep_default_na=False)
    t0 = time.time()
    os.makedirs(P("data"), exist_ok=True)
    pq = lambda lang: pd.read_parquet(hf_hub_download(
        "facebook/xnli", f"{lang}/test-00000-of-00001.parquet", repo_type="dataset"))
    mt = lambda m: read_tsv(hf_hub_download("juletxara/xnli_mt", f"{m}/xnli.ur.test.tsv",
                                            repo_type="dataset"))
    ur, en, st, nl = pq("ur"), pq("en"), mt(XSHORT), mt("nllb-200-3.3B")
    for name, d in [("ur", ur), ("en", en), ("self_translate", st), ("nllb", nl)]:
        assert len(d) == N_FULL, (name, len(d))
        assert (d["label"].values == ur["label"].values).all(), f"label mismatch: {name}"
    df = pd.DataFrame({
        "id": np.arange(N_FULL), "label": ur["label"].values,
        "ur_premise": ur["premise"], "ur_hypothesis": ur["hypothesis"],
        "en_premise": en["premise"], "en_hypothesis": en["hypothesis"],
        "st_premise": st["premise"], "st_hypothesis": st["hypothesis"],
        "mt_premise": nl["premise"], "mt_hypothesis": nl["hypothesis"],
    })
    df.to_csv(path, index=False)
    tick("1_data", time.time() - t0)
    return df


# ----------------------------------------------------------------------------- XGLM
_XGLM = {}


def xglm():
    if "m" in _XGLM:
        return _XGLM["tok"], _XGLM["m"]
    tok = AutoTokenizer.from_pretrained(CFG["xglm"])
    choice = CFG["xglm_dtype"]
    if choice == "auto":
        n = float(re.search(r"([\d.]+)([MB])", XSHORT).group(1)) * (1e6 if "M" in XSHORT else 1e9)
        mem = torch.cuda.get_device_properties(0).total_memory if DEV == "cuda" else 0
        # fp32 matches the authors' harness (dtype=None -> fp32); fall back only if it won't fit.
        choice = ("float32" if DEV == "cpu" or n * 4 * 1.3 < mem else
                  "float16" if n * 2 * 1.3 < mem else "int8" if n * 1.3 < mem else "int4")
    kw = {}
    if choice in ("int8", "int4"):
        if importlib.util.find_spec("bitsandbytes") is None:
            pip_install("bitsandbytes")
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = (BitsAndBytesConfig(load_in_8bit=True) if choice == "int8" else
                                     BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                        bnb_4bit_compute_dtype=torch.float16))
    else:
        kw["dtype"] = getattr(torch, choice)
    if DEV == "cuda":
        kw["device_map"] = {"": 0}  # stream weights to GPU; avoids a full fp32 copy in CPU RAM
    print(f"Loading {CFG['xglm']} as {choice} on {DEV}")
    m = AutoModelForCausalLM.from_pretrained(CFG["xglm"], low_cpu_mem_usage=True, **kw)
    if "device_map" not in kw:
        m = m.to(DEV)
    m.eval()
    _XGLM.update(tok=tok, m=m, dtype=choice)
    info = jload(P("xglm_load.json"), {})
    info[CFG["xglm"]] = choice
    jsave(info, P("xglm_load.json"))
    return tok, m


def unload_xglm():
    _XGLM.pop("m", None)
    free()


@torch.no_grad()
def loglik(texts):
    """Harness loglikelihood_rolling for short strings: sum log p(t_i | </s>, t_<i)."""
    tok, m = xglm()
    enc = [[tok.eos_token_id] + tok(t, add_special_tokens=False).input_ids for t in texts]
    order = sorted(range(len(enc)), key=lambda i: -len(enc[i]))
    out = [0.0] * len(enc)
    budget, s = CFG["tokens_per_batch"], 0
    while s < len(order):
        L = len(enc[order[s]])
        idx = order[s:s + max(1, budget // L)]
        ids = torch.full((len(idx), L), tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(idx), L), dtype=torch.long)
        for r, i in enumerate(idx):
            ids[r, :len(enc[i])] = torch.tensor(enc[i])
            mask[r, :len(enc[i])] = 1
        ids, mask = ids.to(m.device), mask.to(m.device)
        try:
            logits = m(input_ids=ids, attention_mask=mask).logits[:, :-1].float()
        except torch.cuda.OutOfMemoryError:
            free()
            budget = max(L, budget // 2)
            print(f"OOM -> tokens_per_batch {budget}")
            continue
        tgt = ids[:, 1:]
        lp = logits.gather(-1, tgt[..., None]).squeeze(-1) - torch.logsumexp(logits, -1)
        lp = (lp * mask[:, 1:]).sum(1).double().cpu().tolist()
        for r, i in enumerate(idx):
            out[i] = lp[r]
        s += len(idx)
        del logits
    return out


def nli_text(p, h, words, lab):
    q = words[0]
    return f"{p}, {q}? {words[1 + lab]}, {h}"


def stage_score(setting, df, pcol, hcol, lang):
    """Score one setting; checkpoint every chunk to preds/<setting>.partial.csv."""
    final = P("preds", f"{setting}.csv")
    if os.path.exists(final):
        return pd.read_csv(final)
    os.makedirs(P("preds"), exist_ok=True)
    part = P("preds", f"{setting}.partial.csv")
    done = set(pd.read_csv(part)["id"]) if os.path.exists(part) else set()
    todo = df[~df["id"].isin(done)]
    words = WORDS[lang]
    for c in range(0, len(todo), 250):
        t0 = time.time()
        ch = todo.iloc[c:c + 250]
        texts = [nli_text(p, h, words, k) for p, h in zip(ch[pcol], ch[hcol]) for k in range(3)]
        ll = np.array(loglik(texts)).reshape(-1, 3)
        rows = pd.DataFrame({
            "id": ch["id"].values, "gold": ch["label"].values, "pred": ll.argmax(1),
            "setting": setting, "ll_entailment": ll[:, 0], "ll_neutral": ll[:, 1],
            "ll_contradiction": ll[:, 2],
        })
        rows.to_csv(part, mode="a", header=not os.path.exists(part), index=False)
        tick(f"score_{setting}", time.time() - t0)
        print(f"[{setting}] {len(done) + c + len(ch)}/{len(df)}")
    res = pd.read_csv(part).drop_duplicates("id").sort_values("id")
    assert len(res) == len(df), (setting, len(res), len(df))
    res.to_csv(final, index=False)
    os.remove(part)
    write_summary()
    return res


@torch.no_grad()
def xglm_self_translate(texts, shots):
    """Authors' few-shot self-translation (translate_dataset_few_shot.py + translate_few_shot.py):
    prompt '<src>: s</s>English: e</s>...<src>: {x}</s>English:', greedy, 64 new tokens,
    left padding, special tokens added, output = text after the last 'English:'."""
    tok, m = xglm()
    tok.padding_side = "left"
    prefix = "".join(f"Urdu: {s}</s>English: {e}</s>" for s, e in shots) + "Urdu:"
    prompts = [f"{prefix} {t}</s>English:".rstrip().strip() for t in texts]
    out = [None] * len(prompts)
    order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
    for s in range(0, len(order), CFG["gen_bs"]):
        idx = order[s:s + CFG["gen_bs"]]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True,
                  truncation=True, max_length=1024, pad_to_multiple_of=8).to(m.device)
        enc.pop("token_type_ids", None)
        gen = m.generate(**enc, max_new_tokens=64, num_beams=1, do_sample=False,
                         pad_token_id=tok.pad_token_id)
        for i, d in zip(idx, tok.batch_decode(gen, skip_special_tokens=True)):
            out[i] = d.split("English:")[-1].strip().replace("\n", " ")
    tok.padding_side = "right"
    return out


# ----------------------------------------------------------------------------- transliteration
def has_arabic(s):
    return bool(re.search(r"[؀-ۿݐ-ݿﭐ-﷿ﹰ-﻿]", s))


def mostly_latin(s):
    """XNLI-ur already has some rows typed in Roman script (216 premises, 325 hypotheses)."""
    return len(re.findall(r"[A-Za-z]", s)) > len(re.findall(r"[؀-ۿ]", s))


def translit_messages(text):
    msgs = [{"role": "system", "content": TRANSLIT_SYSTEM}]
    for u, r in TRANSLIT_SHOTS:
        msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": r}]
    return msgs + [{"role": "user", "content": text}]


def first_line(s):
    lines = [l.strip() for l in s.strip().splitlines() if l.strip()]
    return lines[0] if lines else ""


def transliterate(texts):
    """Cache-backed (translit_cache.jsonl) so an interrupted run resumes."""
    cpath = P("roman", "translit_cache.jsonl")
    os.makedirs(P("roman"), exist_ok=True)
    cache = {}
    if os.path.exists(cpath):
        for line in open(cpath, encoding="utf-8"):
            r = json.loads(line)
            cache[r["ur"]] = r["roman"]
    for t in texts:  # copied unchanged, never sent to the LLM
        if t not in cache and mostly_latin(t):
            cache[t] = t
    todo = sorted({t for t in texts if t not in cache}, key=len, reverse=True)
    print(f"transliteration: {len(cache)} cached/passthrough, {len(todo)} to do")
    if todo:
        backend = CFG["translit_backend"]
        model_name = CFG["translit_hf_model"] if backend == "hf" else CFG["translit_api_model"]
        f = open(cpath, "a", encoding="utf-8")

        def save(srcs, outs):
            for u, r in zip(srcs, outs):
                cache[u] = r
                f.write(json.dumps({"ur": u, "roman": r, "backend": backend, "model": model_name},
                                   ensure_ascii=False) + "\n")
            f.flush()

        if backend == "hf":
            tok = AutoTokenizer.from_pretrained(model_name)
            tok.padding_side = "left"
            kw = dict(dtype=torch.float32) if DEV == "cpu" else dict(dtype=torch.float16, device_map={"": 0})
            if DEV == "cuda" and os.environ.get("TRANSLIT_4BIT", "1") == "1":
                if importlib.util.find_spec("bitsandbytes") is None:
                    pip_install("bitsandbytes")
                from transformers import BitsAndBytesConfig
                kw = dict(quantization_config=BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16), device_map={"": 0})
            lm = AutoModelForCausalLM.from_pretrained(model_name, low_cpu_mem_usage=True, **kw)
            if "device_map" not in kw:
                lm = lm.to(DEV)
            lm.eval()
            info = jload(P("roman", "translit_model.json"), {})
            info.update(backend=backend, model=model_name,
                                quant="nf4-4bit" if "quantization_config" in kw else str(kw["dtype"]))
            jsave(info, P("roman", "translit_model.json"))
            bs = CFG["translit_bs"]
            for s in range(0, len(todo), bs):
                t0 = time.time()
                batch = todo[s:s + bs]
                prompts = [tok.apply_chat_template(translit_messages(t), tokenize=False,
                                                   add_generation_prompt=True) for t in batch]
                enc = tok(prompts, return_tensors="pt", padding=True).to(lm.device)
                with torch.no_grad():
                    gen = lm.generate(**enc, max_new_tokens=384, do_sample=False,
                                      pad_token_id=tok.pad_token_id or tok.eos_token_id)
                outs = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
                save(batch, [first_line(o) for o in outs])
                tick("transliterate", time.time() - t0)
                print(f"[translit] {s + len(batch)}/{len(todo)}")
            del lm
            free()
        else:
            import anthropic
            from concurrent.futures import ThreadPoolExecutor
            client = anthropic.Anthropic()  # needs ANTHROPIC_API_KEY
            jsave(dict(backend=backend, model=model_name), P("roman", "translit_model.json"))

            def call(t):
                msgs = translit_messages(t)
                for attempt in range(6):
                    try:
                        r = client.messages.create(model=model_name, max_tokens=512, temperature=0,
                                                   system=msgs[0]["content"], messages=msgs[1:])
                        return first_line(r.content[0].text)
                    except Exception as e:
                        print("retry", attempt, e)
                        time.sleep(2 ** attempt)
                raise RuntimeError("anthropic call failed")

            with ThreadPoolExecutor(8) as ex:
                for s in range(0, len(todo), 64):
                    t0 = time.time()
                    batch = todo[s:s + 64]
                    save(batch, list(ex.map(call, batch)))
                    tick("transliterate", time.time() - t0)
                    print(f"[translit] {s + len(batch)}/{len(todo)}")
        f.close()
    return [cache[t] for t in texts]


def stage_roman(df):
    path = P("roman", "roman_subset.csv")
    if os.path.exists(path):
        return pd.read_csv(path, keep_default_na=False)
    ids = sorted(random.Random(CFG["roman_seed"]).sample(range(len(df)), min(CFG["roman_n"], len(df))))
    os.makedirs(P("roman"), exist_ok=True)
    jsave(ids, P("roman", "roman_subset_ids.json"))
    sub = df.set_index("id").loc[ids].reset_index()
    shot_src = [s for s, _ in FLORES_SHOTS]
    rom = transliterate(list(sub["ur_premise"]) + list(sub["ur_hypothesis"]) + shot_src)
    n = len(sub)
    sub = sub[["id", "label", "ur_premise", "ur_hypothesis"]].copy()
    sub["roman_premise"], sub["roman_hypothesis"] = rom[:n], rom[n:2 * n]
    sub["premise_was_latin"] = sub["ur_premise"].map(mostly_latin)
    sub["hypothesis_was_latin"] = sub["ur_hypothesis"].map(mostly_latin)
    jsave([[r, e] for r, (_, e) in zip(rom[2 * n:], FLORES_SHOTS)], P("roman", "roman_flores_shots.json"))
    sub.to_csv(path, index=False)
    # 200-example manual-check sample (seed 42) with automatic red flags
    chk = sub.set_index("id").loc[sorted(random.Random(CFG["roman_seed"]).sample(
        list(sub["id"]), min(CFG["check_n"], n)))].reset_index()
    for f in ("premise", "hypothesis"):
        chk[f"flag_{f}"] = [
            "; ".join(x for x, bad in [("empty", not r), ("urdu_script_left", has_arabic(r)),
                                       ("length_ratio", bool(r) and not 0.5 < len(r) / max(1, len(u)) < 2.5)] if bad)
            for u, r in zip(chk[f"ur_{f}"], chk[f"roman_{f}"])]
        chk[f"already_latin_{f}"] = chk[f"ur_{f}"].map(mostly_latin)
    chk["label"] = chk["label"].map(dict(enumerate(LABELS)))
    chk["ok_premise (y/n)"] = ""
    chk["ok_hypothesis (y/n)"] = ""
    chk["notes"] = ""
    chk.to_csv(P("roman", "roman_manual_check_200.csv"), index=False, encoding="utf-8-sig")
    return sub


def stage_roman_selftranslate(rom):
    path = P("roman", "roman_self_translated.csv")
    if os.path.exists(path):
        return pd.read_csv(path, keep_default_na=False)
    shots = [tuple(x) for x in json.load(open(P("roman", "roman_flores_shots.json")))]
    part = P("roman", "roman_self_translated.partial.jsonl")
    done = {}
    if os.path.exists(part):
        for line in open(part, encoding="utf-8"):
            r = json.loads(line)
            done[r["src"]] = r["en"]
    srcs = list(dict.fromkeys(list(rom["roman_premise"]) + list(rom["roman_hypothesis"])))
    todo = [s for s in srcs if s not in done]
    with open(part, "a", encoding="utf-8") as f:
        for s in range(0, len(todo), 128):
            t0 = time.time()
            batch = todo[s:s + 128]
            for src, en in zip(batch, xglm_self_translate(batch, shots)):
                done[src] = en
                f.write(json.dumps({"src": src, "en": en}, ensure_ascii=False) + "\n")
            f.flush()
            tick("roman_self_translate_generate", time.time() - t0)
            print(f"[roman self-translate] {s + len(batch)}/{len(todo)}")
    out = rom[["id", "label", "roman_premise", "roman_hypothesis"]].copy()
    out["st_premise"] = [done[x] for x in out["roman_premise"]]
    out["st_hypothesis"] = [done[x] for x in out["roman_hypothesis"]]
    out.to_csv(path, index=False)
    return out


# ----------------------------------------------------------------------------- summary
ORDER = ["direct", "self_translate", "mt_nllb", "english", "direct_roman", "self_translate_roman"]


def write_summary():
    preds = {s: pd.read_csv(P("preds", f"{s}.csv")) for s in ORDER if os.path.exists(P("preds", f"{s}.csv"))}
    if not preds:
        return
    ref = PAPER_ACC.get(CFG["xglm"], {}) if not CFG["limit"] else {}
    rows = []

    def add(name, d, subset):
        rows.append(dict(setting=name, subset=subset, n=len(d),
                         accuracy=round(accuracy_score(d["gold"], d["pred"]), 4),
                         macro_f1=round(f1_score(d["gold"], d["pred"], labels=[0, 1, 2], average="macro"), 4),
                         authors_released_acc=round(ref[name], 4) if subset == "full" and name in ref else None))

    for s, d in preds.items():
        add(s, d, "roman_subset" if s.endswith("_roman") else "full")
    ids_path = P("roman", "roman_subset_ids.json")
    if os.path.exists(ids_path):  # same 1,000 ids, for a like-for-like comparison
        ids = set(json.load(open(ids_path)))
        for s in ("direct", "self_translate", "mt_nllb", "english"):
            if s in preds:
                add(s, preds[s][preds[s]["id"].isin(ids)], "roman_subset")
    summ = pd.DataFrame(rows)
    summ.insert(0, "model", CFG["xglm"])
    summ["xglm_dtype"] = jload(P("xglm_load.json"), {}).get(CFG["xglm"])
    summ.to_csv(P("summary.csv"), index=False)
    allp = pd.concat([d[["id", "gold", "pred", "setting"]] for d in preds.values()])
    allp = allp.assign(gold_label=allp["gold"].map(dict(enumerate(LABELS))),
                       prediction=allp["pred"].map(dict(enumerate(LABELS))))
    allp[["id", "gold_label", "prediction", "setting"]].to_csv(P("predictions_all.csv"), index=False)
    with open(P("summary.md"), "w") as f:
        f.write(summ.to_markdown(index=False) if importlib.util.find_spec("tabulate") else summ.to_string(index=False))
        f.write("\n\nruntime (s): " + json.dumps(jload(P("runtime.json"), {})) + "\n")
    print(summ.to_string(index=False))


# ----------------------------------------------------------------------------- main
def main():
    log_env()
    df = stage_data()
    if CFG["limit"]:
        df = df.iloc[:CFG["limit"]].copy()
    stage_score("direct", df, "ur_premise", "ur_hypothesis", "ur")
    stage_score("self_translate", df, "st_premise", "st_hypothesis", "en")
    stage_score("mt_nllb", df, "mt_premise", "mt_hypothesis", "en")
    stage_score("english", df, "en_premise", "en_hypothesis", "en")
    if not os.path.exists(P("roman", "roman_subset.csv")):
        unload_xglm()  # free GPU for the transliteration LLM
    rom = stage_roman(df)
    rdf = rom.rename(columns={"roman_premise": "rp", "roman_hypothesis": "rh"})
    stage_score("direct_roman", rdf, "rp", "rh", "roman")
    if CFG["roman_selftranslate"]:
        st = stage_roman_selftranslate(rom)
        stage_score("self_translate_roman", st, "st_premise", "st_hypothesis", "en")
    write_summary()
    print("done ->", OUT)


if __name__ == "__main__":
    main()
