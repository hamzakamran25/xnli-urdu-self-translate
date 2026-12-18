"""
Finishing experiments for the CS 5316 project (XNLI Urdu / Roman Urdu self-translate, XGLM 2.9B).

Reuses the first notebook's module (xnli_ur_selftranslate.py) for paths, model loading,
log-likelihood scoring (loglik / stage_score) and XGLM self-translation, so the baseline
protocol is unchanged. Existing results are only read; new outputs go to
analysis/, errors/, instruct/, ablations/ and final_results/ inside the same Drive folder.

Stages (each resumable; a finished stage is recorded in final_results/stage_log.json):
  0 sanity check  -> stops if any saved accuracy differs from the reported numbers
  A1 statistics   A2 chrF  A3 manual-check scorer  A4 error-analysis sheet
  B1 Qwen2.5-7B-Instruct (4-bit) on the 1,000 subset   B2 XGLM ablations
  final           -> final_results/ (RESULTS.md, tables, predictions, PDF figures, versions)
Env flags: RUN_B1=0 / RUN_B2=0 to skip, B2_ROMAN_SHOTS=0 to skip the Roman shot ablation,
INSTRUCT_MODEL to change the instruct model, LIMIT=N for a smoke test (skips the sanity numbers).
"""
import os, sys, json, time, math, glob, shutil, traceback, platform, subprocess, importlib.util
from contextlib import contextmanager

sys.path.insert(0, os.environ.get("CORE_DIR", "/content"))
import xnli_ur_selftranslate as core  # mounts Drive and sets core.OUT, exactly like the first run

for mod, pkg in [("sacrebleu", "sacrebleu"), ("scipy", "scipy"), ("matplotlib", "matplotlib"),
                 ("tabulate", "tabulate")]:
    if importlib.util.find_spec(mod) is None:
        core.pip_install(pkg)

import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, f1_score
from sacrebleu.metrics import CHRF
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = core.OUT
LIMIT = core.CFG["limit"]
LAB = core.LABELS
RUN_B1 = os.environ.get("RUN_B1", "1") == "1"
RUN_B2 = os.environ.get("RUN_B2", "1") == "1"
B2_ROMAN_SHOTS = os.environ.get("B2_ROMAN_SHOTS", "1") == "1"
INSTRUCT = os.environ.get("INSTRUCT_MODEL", "Qwen/Qwen2.5-7B-Instruct")
ST_INSTRUCTION = "Translate the following text into English. Output only the translation."
ROMAN_VARIANT = ("sahi", "haan", "aur", "nahi")  # B2c variant, mapping explained in RESULTS.md
N_BOOT, SEED = 10_000, 42
EXPECT_FULL = dict(direct=40.10, self_translate=42.42, mt_nllb=45.37, english=51.08)
EXPECT_SUB = dict(direct=39.8, self_translate=43.5, mt_nllb=45.3, english=51.3,
                  direct_roman=32.5, self_translate_roman=33.7)
ERROR_CATEGORIES = ["mistranslation", "lost negation or idiom", "named entity",
                    "transliteration noise", "reasoning error despite good translation", "other"]


def R(*a):
    """Path inside the results folder; creates parent folders."""
    p = os.path.join(BASE, *a)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def warn(msg):
    print("WARNING:", msg)
    with open(R("final_results", "warnings.md"), "a") as f:
        f.write(f"- [{time.strftime('%Y-%m-%d %H:%M')}] {msg}\n")


def acc(d):
    return 100 * float((d["gold"] == d["pred"]).mean())


def mf1(d):
    return 100 * float(f1_score(d["gold"], d["pred"], labels=[0, 1, 2], average="macro"))


@contextmanager
def out_at(folder):
    """Point the first-run helpers (stage_score, tick, xglm_load) at a new subfolder."""
    old = core.OUT, core.write_summary
    core.OUT = R(folder, "x")[:-2]
    core.write_summary = lambda: None  # its summary assumes the first run's layout
    try:
        yield
    finally:
        core.OUT, core.write_summary = old


def run_stage(name, fn):
    log_path = R("final_results", "stage_log.json")
    log = core.jload(log_path, {})
    if log.get(name, {}).get("status") == "done":
        print(f"[{name}] already done, skipping")
        return
    print(f"===== {name} =====")
    t0 = time.time()
    if core.DEV == "cuda":
        torch.cuda.reset_peak_memory_stats()
    try:
        status = fn() or "done"
    except Exception as e:
        status = "failed"
        warn(f"stage {name} FAILED: {e!r}. Traceback in final_results/stage_log.json")
        log.setdefault(name, {})["traceback"] = traceback.format_exc()
    rec = log.setdefault(name, {})
    rec["seconds"] = round(rec.get("seconds", 0) + time.time() - t0, 1)
    rec["status"] = status
    rec["gpu"] = torch.cuda.get_device_name(0) if core.DEV == "cuda" else "cpu"
    if core.DEV == "cuda":
        rec["peak_gpu_mem_gb"] = max(rec.get("peak_gpu_mem_gb", 0),
                                     round(torch.cuda.max_memory_allocated() / 2**30, 2))
    core.jsave(log, log_path)


# ----------------------------------------------------------------------------- data
DF = pd.read_csv(os.path.join(BASE, "data", "xnli_ur_all.csv"), keep_default_na=False)
if LIMIT:
    DF = DF.iloc[:LIMIT].copy()
IDS = json.load(open(os.path.join(BASE, "roman", "roman_subset_ids.json")))
ROM = pd.read_csv(os.path.join(BASE, "roman", "roman_subset.csv"), keep_default_na=False)
ROM_ST = pd.read_csv(os.path.join(BASE, "roman", "roman_self_translated.csv"), keep_default_na=False)
SUB = DF[DF["id"].isin(IDS)].merge(ROM[["id", "roman_premise", "roman_hypothesis"]], on="id")
PREDS = {s: pd.read_csv(os.path.join(BASE, "preds", f"{s}.csv")) for s in core.ORDER}


def views():
    """'setting@full' (5,010) and 'setting@subset' (the 1,000 Roman-subset ids)."""
    v = {}
    for s, d in PREDS.items():
        if s.endswith("_roman"):
            v[f"{s}@subset"] = d
        else:
            v[f"{s}@full"] = d
            v[f"{s}@subset"] = d[d["id"].isin(IDS)].reset_index(drop=True)
    return v


# ----------------------------------------------------------------------------- 0 sanity
def sanity():
    v = views()
    rows = []
    for s, exp in EXPECT_FULL.items():
        rows.append((f"{s}@full", len(v[f"{s}@full"]), round(acc(v[f"{s}@full"]), 2), exp))
    for s, exp in EXPECT_SUB.items():
        rows.append((f"{s}@subset", len(v[f"{s}@subset"]), round(acc(v[f"{s}@subset"]), 1), exp))
    t = pd.DataFrame(rows, columns=["view", "n", "accuracy", "expected"])
    for d in PREDS.values():  # saved predictions must equal the argmax of the saved scores
        ll = d[["ll_entailment", "ll_neutral", "ll_contradiction"]].values
        assert (ll.argmax(1) == d["pred"].values).all(), "pred != argmax(log-likelihoods)"
    t.to_csv(R("analysis", "sanity_check.csv"), index=False)
    print(t.to_string(index=False))
    if LIMIT:
        print("LIMIT set: smoke test, expected numbers not compared")
        return
    bad = t[(t["accuracy"] != t["expected"]) |
            ((t["view"].str.endswith("@full")) & (t["n"] != 5010)) |
            ((t["view"].str.endswith("@subset")) & (t["n"] != 1000))]
    if len(bad):
        warn("SANITY CHECK FAILED, stopping:\n" + bad.to_string(index=False))
        raise SystemExit("Sanity check failed: saved results differ from the reported numbers.")


# ----------------------------------------------------------------------------- A1 statistics
def boot_ci(x, rng):
    """95% percentile bootstrap CI of a mean (x = 0/1 array), N_BOOT resamples."""
    means = np.concatenate([x[rng.integers(0, len(x), (1000, len(x)))].mean(1)
                            for _ in range(N_BOOT // 1000)])
    return np.percentile(means, [2.5, 97.5])


def paired(da, db):
    """Exact McNemar test + bootstrap CI of acc(B) - acc(A) on the same ids."""
    m = da[["id", "gold", "pred"]].merge(db[["id", "pred"]], on="id", suffixes=("_a", "_b"))
    a = (m["pred_a"] == m["gold"]).values.astype(float)
    b = (m["pred_b"] == m["gold"]).values.astype(float)
    only_a, only_b = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    p = stats.binomtest(min(only_a, only_b), only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
    rng = np.random.default_rng(SEED)
    lo, hi = boot_ci(b - a, rng) * 100
    return dict(n=len(m), acc_a=100 * a.mean(), acc_b=100 * b.mean(), diff_b_minus_a=100 * (b - a).mean(),
                diff_ci_lo=lo, diff_ci_hi=hi, a_right_b_wrong=only_a, a_wrong_b_right=only_b,
                mcnemar_exact_p=p)


PAIRS = [("direct@full", "self_translate@full"), ("self_translate@full", "mt_nllb@full"),
         ("direct@subset", "self_translate@subset"), ("self_translate@subset", "mt_nllb@subset"),
         ("direct@subset", "direct_roman@subset"),
         ("self_translate@subset", "self_translate_roman@subset"),
         ("direct_roman@subset", "self_translate_roman@subset")]


def class_tables(vs, prefix):
    """Confusion matrices, per-class P/R/F1, predicted-class distribution, accuracy + bootstrap CI."""
    pc, summ = [], []
    for key, d in vs.items():
        cm = confusion_matrix(d["gold"], d["pred"], labels=[0, 1, 2])
        pd.DataFrame(cm, index=[f"gold_{l}" for l in LAB], columns=[f"pred_{l}" for l in LAB]
                     ).to_csv(R(prefix, "confusion", f"{key}.csv"))
        p, r, f, s = precision_recall_fscore_support(d["gold"], d["pred"], labels=[0, 1, 2],
                                                     zero_division=0)
        for i, l in enumerate(LAB):
            n_pred = int((d["pred"] == i).sum())
            pc.append(dict(view=key, label=l, precision=100 * p[i], recall=100 * r[i], f1=100 * f[i],
                           gold_count=int(s[i]), predicted_count=n_pred,
                           predicted_share=100 * n_pred / len(d)))
        lo, hi = boot_ci((d["gold"] == d["pred"]).values.astype(float), np.random.default_rng(SEED)) * 100
        summ.append(dict(view=key, n=len(d), accuracy=acc(d), acc_ci_lo=lo, acc_ci_hi=hi, macro_f1=mf1(d)))
    pd.DataFrame(pc).round(2).to_csv(R(prefix, "per_class.csv"), index=False)
    pd.DataFrame(summ).round(2).to_csv(R(prefix, "accuracy_ci.csv"), index=False)


def a1():
    v = views()
    class_tables(v, "analysis")
    t = pd.DataFrame([dict(a=a, b=b, **paired(v[a], v[b])) for a, b in PAIRS])
    t.round(4).to_csv(R("analysis", "paired_tests.csv"), index=False)
    print(t.round(3).to_string(index=False))


# ----------------------------------------------------------------------------- A2 chrF
CHRF_M = CHRF()  # sacrebleu defaults: char order 6, word order 0, beta 2


def chrf_rows(setting, view, ids, hyp_p, hyp_h, pred_df):
    gold = DF.set_index("id").loc[ids]
    cp = [CHRF_M.sentence_score(h, [r]).score for h, r in zip(hyp_p, gold["en_premise"])]
    ch = [CHRF_M.sentence_score(h, [r]).score for h, r in zip(hyp_h, gold["en_hypothesis"])]
    d = pd.DataFrame(dict(id=ids, setting=setting, view=view, chrf_premise=cp, chrf_hypothesis=ch))
    d["chrf_mean"] = (d["chrf_premise"] + d["chrf_hypothesis"]) / 2
    pr = pred_df.set_index("id").loc[ids]
    d["correct"] = (pr["gold"] == pr["pred"]).values
    return d


def chrf_tables(per, eng, prefix):
    """per: per-example chrF rows; eng: {view: english preds} for the error attribution."""
    per.round(3).to_csv(R(prefix, "chrf_per_example.csv"), index=False)
    summ, quint, corr, attr = [], [], [], []
    for (s, v), d in per.groupby(["setting", "view"], sort=False):
        for f in ("chrf_premise", "chrf_hypothesis", "chrf_mean"):
            summ.append(dict(setting=s, view=v, field=f, n=len(d), mean=d[f].mean(), median=d[f].median()))
        q = pd.qcut(d["chrf_mean"].rank(method="first"), 5, labels=False) if len(d) >= 5 else pd.Series(0, index=d.index)
        for qi, g in d.groupby(q):
            quint.append(dict(setting=s, view=v, quintile=int(qi) + 1, n=len(g), chrf_min=g["chrf_mean"].min(),
                              chrf_max=g["chrf_mean"].max(), accuracy=100 * g["correct"].mean()))
        if d["correct"].nunique() > 1 and d["chrf_mean"].nunique() > 1:
            r, p = stats.pointbiserialr(d["correct"].astype(int), d["chrf_mean"])
        else:
            r, p = float("nan"), float("nan")
            warn(f"point-biserial undefined for {s}@{v} (constant correctness or chrF)")
        corr.append(dict(setting=s, view=v, n=len(d), point_biserial_r=r, p_value=p))
        e = eng[v].set_index("id").loc[d["id"]]
        en_ok = (e["gold"] == e["pred"]).values
        wrong = ~d["correct"].values
        attr.append(dict(setting=s, view=v, n_english_correct=int(en_ok.sum()),
                         n_wrong_after_translation=int((en_ok & wrong).sum()),
                         translation_loss_pct=100 * (en_ok & wrong).sum() / max(1, en_ok.sum()),
                         n_english_wrong=int((~en_ok).sum()), n_also_wrong=int((~en_ok & wrong).sum()),
                         understanding_error_pct=100 * (~en_ok & wrong).sum() / max(1, (~en_ok).sum())))
    for name, rows in [("chrf_summary", summ), ("chrf_quintiles", quint),
                       ("chrf_correlation", corr), ("error_attribution", attr)]:
        pd.DataFrame(rows).round(4).to_csv(R(prefix, f"{name}.csv"), index=False)


def a2():
    v = views()
    rows = []
    for s, pc in [("self_translate", "st"), ("mt_nllb", "mt")]:
        d = chrf_rows(s, "full", list(DF["id"]), DF[f"{pc}_premise"], DF[f"{pc}_hypothesis"], PREDS[s])
        rows += [d, d[d["id"].isin(IDS)].assign(view="subset")]
    rows.append(chrf_rows("self_translate_roman", "subset", list(ROM_ST["id"]), ROM_ST["st_premise"],
                          ROM_ST["st_hypothesis"], PREDS["self_translate_roman"]))
    chrf_tables(pd.concat(rows), {"full": v["english@full"], "subset": v["english@subset"]}, "analysis")
    warn("A2: no NLLB translation exists for Roman Urdu (NLLB inputs are Urdu script only), "
         "so Roman Urdu chrF/attribution covers self-translate only.")
    print(pd.read_csv(R("analysis", "chrf_summary.csv")).round(2).to_string(index=False))


# ----------------------------------------------------------------------------- A3 manual check
def a3():
    path = os.path.join(BASE, "roman", "roman_manual_check_200.csv")
    c = pd.read_csv(path, keep_default_na=False, encoding="utf-8-sig")
    rows, bad = [], []
    for f in ("premise", "hypothesis"):
        vals = c[f"ok_{f} (y/n)"].astype(str).str.strip().str.lower().str[:1]
        latin = c[f"already_latin_{f}"].astype(str).str.lower() == "true"
        keep = ~latin
        y, n = int(((vals == "y") & keep).sum()), int(((vals == "n") & keep).sum())
        rows.append(dict(field=f, n_checked_rows=int(keep.sum()), excluded_already_latin=int(latin.sum()),
                         yes=y, no=n, blank_or_other=int(keep.sum()) - y - n,
                         pct_faithful=100 * y / (y + n) if y + n else float("nan")))
        bad.append(c[(vals == "n") & keep].assign(field=f))
    t = pd.DataFrame(rows)
    if (t["yes"] + t["no"]).sum() == 0:
        warn("A3: roman_manual_check_200.csv has no y/n answers yet. Fill the ok_* columns and rerun.")
        return "pending_input"
    t.round(2).to_csv(R("analysis", "manual_check_summary.csv"), index=False)
    print(t.round(2).to_string(index=False))
    nb = pd.concat(bad)
    cols = ["id", "field", "ur_premise", "roman_premise", "ur_hypothesis", "roman_hypothesis", "notes"]
    print("Up to 10 rows marked 'n':")
    print(nb[cols].head(10).to_string(index=False))
    nb[cols].to_csv(R("analysis", "manual_check_n_rows.csv"), index=False, encoding="utf-8-sig")
    if t["blank_or_other"].sum():
        warn(f"A3: {int(t['blank_or_other'].sum())} premise/hypothesis cells are still blank")


# ----------------------------------------------------------------------------- A4 error sheet
def a4():
    path = R("errors", "error_sheet.csv")
    if os.path.exists(path):  # never overwrite: humans may have filled it in
        print("error sheet exists; not regenerated")
        return
    chrf = pd.read_csv(R("analysis", "chrf_per_example.csv"))
    gold = DF.set_index("id")
    sheets = []
    for s, src, tr in [("self_translate", DF, None), ("self_translate_roman", SUB, ROM_ST)]:
        d = PREDS[s]
        err = d[d["gold"] != d["pred"]]
        quota = {0: 17, 1: 17, 2: 16}  # stratified by gold label, 50 in total
        pick = pd.concat([g.sample(min(quota[k], len(g)), random_state=SEED) for k, g in err.groupby("gold")])
        if len(pick) < 50:
            warn(f"A4: only {len(pick)} errors sampled for {s} (fewer available in some class)")
        srcs = src.set_index("id").loc[pick["id"]]
        trs = tr.set_index("id").loc[pick["id"]] if tr is not None else srcs
        view = "subset" if s.endswith("_roman") else "full"
        cm = chrf[(chrf["setting"] == s) & (chrf["view"] == view)].set_index("id")["chrf_mean"]
        rom = s.endswith("_roman")
        sheets.append(pd.DataFrame(dict(
            id=pick["id"].values, setting=s,
            source_premise=srcs["roman_premise" if rom else "ur_premise"].values,
            source_hypothesis=srcs["roman_hypothesis" if rom else "ur_hypothesis"].values,
            translation_premise=trs["st_premise"].values, translation_hypothesis=trs["st_hypothesis"].values,
            gold_en_premise=gold.loc[pick["id"], "en_premise"].values,
            gold_en_hypothesis=gold.loc[pick["id"], "en_hypothesis"].values,
            gold_label=[LAB[i] for i in pick["gold"]], prediction=[LAB[i] for i in pick["pred"]],
            chrf_mean=cm.loc[pick["id"]].round(2).values, category="", notes="")))
    pd.concat(sheets).to_csv(path, index=False, encoding="utf-8-sig")
    with open(R("errors", "README.txt"), "w") as f:
        f.write("Fill the 'category' column with exactly one of:\n" + "\n".join(ERROR_CATEGORIES) +
                "\nThen rerun the notebook (or call tabulate_errors()) to count them.\n")


def tabulate_errors():
    path = R("errors", "error_sheet.csv")
    if not os.path.exists(path):
        return
    e = pd.read_csv(path, keep_default_na=False, encoding="utf-8-sig")
    e["category"] = e["category"].str.strip().str.lower()
    if not (e["category"] != "").any():
        warn("A4: error_sheet.csv categories not filled yet; counts not produced.")
        return
    unknown = sorted(set(e["category"]) - set(ERROR_CATEGORIES) - {""})
    if unknown:
        warn(f"A4: unknown categories in error sheet: {unknown}")
    t = pd.crosstab(e["category"].replace("", "(blank)"), e["setting"])
    t.to_csv(R("errors", "error_category_counts.csv"))
    print(t.to_string())


# ----------------------------------------------------------------------------- generation cache
def gen_cached(texts, fn, path, every=128):
    """Translate unique texts with fn(list)->list, appending to a jsonl cache (resumable)."""
    done = {}
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            done[r["src"]] = r["en"]
    todo = [t for t in dict.fromkeys(texts) if t not in done]
    with open(path, "a", encoding="utf-8") as f:
        for i in range(0, len(todo), every):
            batch = todo[i:i + every]
            for s, e in zip(batch, fn(batch)):
                done[s] = e
                f.write(json.dumps({"src": s, "en": e}, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[translate] {min(i + every, len(todo))}/{len(todo)} -> {os.path.basename(path)}")
    return [done[t] for t in texts]


def with_translations(df, pcol, hcol, path, fn):
    out = df.copy()
    tr = gen_cached(list(df[pcol]) + list(df[hcol]), fn, path)
    out["tr_premise"], out["tr_hypothesis"] = tr[:len(df)], tr[len(df):]
    return out


# ----------------------------------------------------------------------------- B1 instruct model
def b1():
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    core.unload_xglm()
    tok = AutoTokenizer.from_pretrained(INSTRUCT)
    kw = dict(dtype=torch.float32)
    if core.DEV == "cuda":
        if importlib.util.find_spec("bitsandbytes") is None:
            core.pip_install("bitsandbytes")
        kw = dict(device_map={"": 0}, quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16))
    else:
        warn("B1 ran on CPU without 4-bit quantisation (smoke test only)")
    model = AutoModelForCausalLM.from_pretrained(INSTRUCT, low_cpu_mem_usage=True, **kw).eval()
    if core.DEV == "cpu":
        model = model.to("cpu")
    # core.loglik scores with whatever model sits in core._XGLM: same protocol as XGLM
    # (sum of token log-probs after an eos prefix token, no length normalisation).
    core._XGLM.update(tok=tok, m=model)

    @torch.no_grad()
    def translate(texts):
        tok.padding_side = "left"
        prompts = [tok.apply_chat_template([{"role": "user", "content": f"{ST_INSTRUCTION}\n\n{t}"}],
                                           tokenize=False, add_generation_prompt=True) for t in texts]
        out = []
        for i in range(0, len(prompts), 16):
            enc = tok(prompts[i:i + 16], return_tensors="pt", padding=True).to(model.device)
            g = model.generate(**enc, max_new_tokens=128, do_sample=False, pad_token_id=tok.pad_token_id)
            out += [t.strip().replace("\n", " ") for t in
                    tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)]
        tok.padding_side = "right"
        return out

    try:
        st = with_translations(SUB, "ur_premise", "ur_hypothesis", R("instruct", "qwen_translations_ur.jsonl"), translate)
        st_r = with_translations(SUB, "roman_premise", "roman_hypothesis",
                                 R("instruct", "qwen_translations_roman.jsonl"), translate)
        with out_at("instruct"):
            core.stage_score("direct", SUB, "ur_premise", "ur_hypothesis", "ur")
            core.stage_score("direct_roman", SUB, "roman_premise", "roman_hypothesis", "roman")
            core.stage_score("self_translate", st, "tr_premise", "tr_hypothesis", "en")
            core.stage_score("self_translate_roman", st_r, "tr_premise", "tr_hypothesis", "en")
            core.stage_score("mt_nllb", SUB, "mt_premise", "mt_hypothesis", "en")
            core.stage_score("english", SUB, "en_premise", "en_hypothesis", "en")
        core.jsave(dict(model=INSTRUCT, quantisation="nf4 4-bit" if core.DEV == "cuda" else "none (cpu)",
                        translation_prompt=ST_INSTRUCTION, decoding="greedy, max_new_tokens=128",
                        scoring_prefix_token=tok.eos_token), R("instruct", "setup.json"))
    finally:
        core._XGLM.clear()
        del model
        core.free()
    ip = {s: pd.read_csv(R("instruct", "preds", f"{s}.csv")) for s in core.ORDER}
    v = views()
    class_tables({f"{s}@subset": d for s, d in ip.items()}, "instruct")
    rows = [chrf_rows("self_translate", "subset", list(st["id"]), st["tr_premise"], st["tr_hypothesis"], ip["self_translate"]),
            chrf_rows("self_translate_roman", "subset", list(st_r["id"]), st_r["tr_premise"],
                      st_r["tr_hypothesis"], ip["self_translate_roman"])]
    chrf_tables(pd.concat(rows), {"subset": ip["english"]}, "instruct")
    comp = [dict(setting=s, xglm_acc=acc(v[f"{s}@subset"]), xglm_macro_f1=mf1(v[f"{s}@subset"]),
                 instruct_acc=acc(ip[s]), instruct_macro_f1=mf1(ip[s])) for s in core.ORDER]
    t = pd.DataFrame(comp).round(2)
    t.to_csv(R("instruct", "comparison_with_xglm.csv"), index=False)
    print(t.to_string(index=False))


# ----------------------------------------------------------------------------- B2 ablations
def oom_retry(fn):
    """On CUDA out-of-memory, halve the generation batch size and retry the same batch."""
    def g(batch):
        while True:
            try:
                return fn(batch)
            except torch.cuda.OutOfMemoryError:
                core.free()
                if core.CFG["gen_bs"] == 1:
                    raise
                core.CFG["gen_bs"] //= 2
                warn(f"B2: CUDA out of memory while translating; generation batch size lowered to {core.CFG['gen_bs']}")
    return g


def b2():
    core._XGLM.clear()
    core.free()
    roman_shots = [tuple(x) for x in json.load(open(os.path.join(BASE, "roman", "roman_flores_shots.json")))]
    rows = []

    def add(ablation, variant, d, note=""):
        rows.append(dict(ablation=ablation, variant=variant, n=len(d), accuracy=acc(d), macro_f1=mf1(d), note=note))

    v = views()
    # (a) number of translation shots, Urdu script (and Roman)
    runs = [("ur", "ur_premise", "ur_hypothesis", core.FLORES_SHOTS)]
    if B2_ROMAN_SHOTS:
        runs.append(("roman", "roman_premise", "roman_hypothesis", roman_shots))
    for script, pc, hc, shots in runs:
        for k in (0, 2, 4):
            name = f"shots_{script}_k{k}"
            st = with_translations(SUB, pc, hc, R("ablations", name, "translations.jsonl"),
                                   oom_retry(lambda b, s=shots[:k]: core.xglm_self_translate(b, list(s))))
            with out_at(f"ablations/{name}"):
                d = core.stage_score("self_translate", st, "tr_premise", "tr_hypothesis", "en")
            note = ""
            if script == "ur" and k == 4:
                same = (st["tr_premise"] == st["st_premise"]).tolist() + (st["tr_hypothesis"] == st["st_hypothesis"]).tolist()
                note = f"{100 * np.mean(same):.1f}% of translations identical to the authors' released 4-shot ones"
            add(f"self-translate shots ({script})", f"{k}-shot", d, note)
        if script == "ur":
            add("self-translate shots (ur)", "4-shot (released)", v["self_translate@subset"])
        else:
            add("self-translate shots (roman)", "4-shot (first run)", v["self_translate_roman@subset"])
    # (b) direct prompt language on Urdu
    with out_at("ablations/prompt_lang_ur"):
        d = core.stage_score("direct_en_words", SUB, "ur_premise", "ur_hypothesis", "en")
    add("direct prompt words (ur)", "English words", d)
    add("direct prompt words (ur)", "Urdu words (authors')", v["direct@subset"])
    # (c) Roman direct prompt words
    core.WORDS["roman_variant"] = ROMAN_VARIANT
    with out_at("ablations/roman_words"):
        d_en = core.stage_score("direct_roman_en_words", SUB, "roman_premise", "roman_hypothesis", "en")
        d_var = core.stage_score("direct_roman_variant", SUB, "roman_premise", "roman_hypothesis", "roman_variant")
    add("direct prompt words (roman)", "sahi/ji haan/is liye/nahin (first run)", v["direct_roman@subset"])
    add("direct prompt words (roman)", "English words", d_en)
    add("direct prompt words (roman)", "/".join(ROMAN_VARIANT), d_var)
    t = pd.DataFrame(rows).round(2)
    t.to_csv(R("ablations", "ablation_results.csv"), index=False)
    print(t.to_string(index=False))
    core.unload_xglm()


# ----------------------------------------------------------------------------- final results
def figures():
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "pdf.fonttype": 42,
                         "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"]})
    short = lambda k: k.replace("self_translate", "self-tr.").replace("mt_nllb", "MT").replace("_roman", " Roman").replace("@full", "").replace("@subset", " (sub.)")
    W, F = 3.4, R("final_results", "figures", "x")[:-2]

    def cms(keys, folder, out, title_fn=short):
        keys = [k for k in keys if os.path.exists(R(folder, "confusion", f"{k}.csv"))]
        if not keys:
            return
        cols = 2
        rws = math.ceil(len(keys) / cols)
        fig, axs = plt.subplots(rws, cols, figsize=(W, 1.55 * rws + 0.2), squeeze=False)
        for ax, k in zip(axs.flat, keys):
            cm = pd.read_csv(R(folder, "confusion", f"{k}.csv"), index_col=0).values
            ax.imshow(cm, cmap="Blues")
            for i in range(3):
                for j in range(3):
                    ax.text(j, i, cm[i, j], ha="center", va="center",
                            color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=7)
            ax.set_xticks(range(3), ["E", "N", "C"])
            ax.set_yticks(range(3), ["E", "N", "C"])
            ax.set_title(title_fn(k), fontsize=7)
        for ax in list(axs.flat)[len(keys):]:
            ax.axis("off")
        fig.supxlabel("predicted", fontsize=8)
        fig.supylabel("gold", fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(F, out))
        plt.close(fig)

    cms([f"{s}@full" for s in ("direct", "self_translate", "mt_nllb", "english")], "analysis", "confusion_full.pdf")
    cms(["direct@subset", "self_translate@subset", "direct_roman@subset", "self_translate_roman@subset"],
        "analysis", "confusion_subset_roman.pdf")
    cms([f"{s}@subset" for s in core.ORDER], "instruct", "confusion_instruct.pdf", lambda k: "Qwen " + short(k))

    q = pd.read_csv(R("analysis", "chrf_quintiles.csv"))
    fig, ax = plt.subplots(figsize=(W, 2.2))
    q = q[(q["view"] == "full") | q["setting"].str.endswith("_roman")]  # Urdu on all 5,010; Roman on its subset
    for (s, v), g in q.groupby(["setting", "view"], sort=False):
        ax.plot(g["quintile"], g["accuracy"], marker="o", ms=3, lw=1, label=short(f"{s}@{v}"))
    ax.axhline(100 / 3, ls="--", lw=0.8, color="grey")
    ax.set_xlabel("chrF quintile (1 = lowest)")
    ax.set_ylabel("accuracy (%)")
    ax.legend(fontsize=6, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(F, "accuracy_by_chrf_quintile.pdf"))
    plt.close(fig)

    a = pd.read_csv(R("analysis", "error_attribution.csv"))
    lab = [short(f"{s}@{v}") for s, v in zip(a["setting"], a["view"])]
    x = np.arange(len(a))
    fig, ax = plt.subplots(figsize=(W, 2.3))
    ax.bar(x - 0.2, a["translation_loss_pct"], 0.4, label="English right, translated wrong")
    ax.bar(x + 0.2, a["understanding_error_pct"], 0.4, label="English wrong, translated wrong")
    ax.set_xticks(x, lab, rotation=30, ha="right", fontsize=6)
    ax.set_ylabel("% of examples")
    ax.set_ylim(0, 100)
    ax.legend(fontsize=6, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=1)
    fig.tight_layout()
    fig.savefig(os.path.join(F, "error_attribution.pdf"))
    plt.close(fig)

    if os.path.exists(R("ablations", "ablation_results.csv")):
        t = pd.read_csv(R("ablations", "ablation_results.csv"))
        fig, ax = plt.subplots(figsize=(W, 0.22 * len(t) + 0.7))
        y = np.arange(len(t))[::-1]
        ax.barh(y, t["accuracy"], color=[f"C{i}" for i in pd.factorize(t["ablation"])[0]])
        tag = {"self-translate shots (ur)": "ST Urdu", "self-translate shots (roman)": "ST Roman",
               "direct prompt words (ur)": "Urdu words", "direct prompt words (roman)": "Roman words"}
        ax.set_yticks(y, [f"{tag.get(a, a)}: {v}" for a, v in zip(t["ablation"], t["variant"])], fontsize=6)
        ax.axvline(100 / 3, ls="--", lw=0.8, color="grey")
        ax.set_xlabel("accuracy (%)")
        fig.tight_layout()
        fig.savefig(os.path.join(F, "ablations.pdf"))
        plt.close(fig)


def versions():
    lines = [f"python {platform.python_version()}", f"platform {platform.platform()}",
             f"torch {torch.__version__} cuda {torch.version.cuda}",
             "gpu " + (torch.cuda.get_device_name(0) if core.DEV == "cuda" else "none (cpu)"), ""]
    lines += subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout.splitlines()
    open(R("final_results", "versions.txt"), "w").write("\n".join(lines) + "\n")


def compute_table():
    rows = []
    for p in glob.glob(os.path.join(BASE, "**", "runtime.json"), recursive=True):
        for stage, r in json.load(open(p)).items():
            rows.append(dict(source=os.path.relpath(os.path.dirname(p), BASE), stage=stage,
                             seconds=r.get("seconds"), gpu=r.get("gpu"), peak_gpu_mem_gb=None))
    for stage, r in core.jload(R("final_results", "stage_log.json"), {}).items():
        rows.append(dict(source="final_results/stage_log.json", stage=stage, seconds=r.get("seconds"),
                         gpu=r.get("gpu"), peak_gpu_mem_gb=r.get("peak_gpu_mem_gb"), status=r.get("status")))
    t = pd.DataFrame(rows)
    t.to_csv(R("final_results", "compute.csv"), index=False)
    return t


def md(path, **kw):
    return pd.read_csv(path, **kw).round(2).to_markdown(index=False) if os.path.exists(path) else "_not produced (stage skipped or failed)_"


def final():
    fr = lambda *a: R("final_results", *a)
    tables = {"sanity_check": "analysis/sanity_check.csv", "accuracy_ci": "analysis/accuracy_ci.csv",
              "per_class": "analysis/per_class.csv", "paired_tests": "analysis/paired_tests.csv",
              "chrf_summary": "analysis/chrf_summary.csv", "chrf_quintiles": "analysis/chrf_quintiles.csv",
              "chrf_correlation": "analysis/chrf_correlation.csv", "error_attribution": "analysis/error_attribution.csv",
              "manual_check_summary": "analysis/manual_check_summary.csv",
              "error_category_counts": "errors/error_category_counts.csv",
              "instruct_comparison": "instruct/comparison_with_xglm.csv",
              "instruct_accuracy_ci": "instruct/accuracy_ci.csv", "instruct_chrf_summary": "instruct/chrf_summary.csv",
              "instruct_error_attribution": "instruct/error_attribution.csv",
              "ablation_results": "ablations/ablation_results.csv"}
    for name, rel in tables.items():
        if os.path.exists(R(rel)):
            shutil.copy(R(rel), fr("tables", f"{name}.csv"))
    for p in glob.glob(os.path.join(BASE, "**", "preds", "*.csv"), recursive=True):
        group = os.path.relpath(os.path.dirname(os.path.dirname(p)), BASE).replace(os.sep, "__")
        group = "xglm_first_run" if group == "." else group
        shutil.copy(p, fr("predictions", f"{group}__{os.path.basename(p)}"))
    figures()
    versions()
    comp = compute_table()
    log = core.jload(fr("stage_log.json"), {})
    status = "\n".join(f"- {k}: {v.get('status')}" for k, v in log.items())
    warnings = open(fr("warnings.md")).read() if os.path.exists(fr("warnings.md")) else "None."
    text = f"""# Final results: XNLI Urdu / Roman Urdu self-translate (CS 5316)

Every number below is read from a CSV written by this notebook from saved predictions. Folder: `{BASE}`.

## Setup
- Model under test: {core.CFG['xglm']}, fp32, zero-shot log-likelihood scoring (authors' template
  "premise, q? LABEL, hypothesis"; sum of token log-probs after an eos prefix token; no length normalisation).
- Reused from the authors (juletxara/xnli_mt): XGLM self-translations and NLLB-200 3.3B translations of the
  Urdu test set. Re-run by us: all scoring, the Roman Urdu transliteration (Qwen2.5-7B-Instruct, first run),
  XGLM self-translation of Roman Urdu, and everything in B1/B2.
- Subset: 1,000 ids sampled with seed 42 (roman/roman_subset_ids.json). Bootstrap: {N_BOOT} resamples, seed {SEED}.
  Paired tests: exact McNemar (two-sided binomial on discordant pairs).
- chrF: sacrebleu CHRF defaults (character order 6, word order 0, beta 2), sentence level, against the original
  English XNLI premise/hypothesis of the same id. chrF_mean = mean of premise and hypothesis chrF.
- B1: {INSTRUCT} (4-bit nf4 on GPU), same scoring protocol; its self-translation uses the chat prompt
  "{ST_INSTRUCTION}" (zero-shot, greedy, max 128 new tokens), for Urdu-script and Roman inputs.
  NLLB inputs reused from the authors. Prefix token for scoring = the model's eos token.
- "English words" = right? / Yes / Also / No. "first run" = the existing results; "released" = the authors' translations.
- B2 (XGLM, subset): (a) 0/2/4 FLORES shots for self-translation (the first k of the authors' 4 shots; Roman uses
  the transliterated shots); (b) English vs Urdu prompt words for direct Urdu; (c) Roman prompt words: first-run set,
  English words, and the variant {' / '.join(ROMAN_VARIANT)} (question / entailment / neutral / contradiction):
  the most common casual spellings ("haan", "nahi"), and "aur" ("and/also") to mirror the English "Also",
  where the authors' Urdu "is liye" means "therefore".

## Stage status
{status}

## 0. Sanity check (saved predictions vs reported numbers)
{md(R(tables['sanity_check']))}

## A1. Accuracy with 95% bootstrap CI, macro-F1
{md(R(tables['accuracy_ci']))}

### Paired comparisons (B minus A, points)
{md(R(tables['paired_tests']))}

### Per-class precision / recall / F1 and predicted-class distribution
{md(R(tables['per_class']))}

Confusion matrices: analysis/confusion/*.csv and figures/confusion_*.pdf.

## A2. Translation quality (chrF)
{md(R(tables['chrf_summary']))}

### Accuracy by chrF quintile
{md(R(tables['chrf_quintiles']))}

### Correctness vs chrF (point-biserial)
{md(R(tables['chrf_correlation']))}

### Error attribution (relative to the gold-English run on the same ids)
{md(R(tables['error_attribution']))}

## A3. Manual transliteration check
{md(R(tables['manual_check_summary']))}

## A4. Error analysis
Sheet: errors/error_sheet.csv (50 self-translate errors on Urdu script, 50 on Roman Urdu; stratified by gold label,
seed {SEED}). Categories: {', '.join(ERROR_CATEGORIES)}.
{md(R(tables['error_category_counts']))}

## B1. Instruction-tuned model ({INSTRUCT}) vs XGLM, 1,000-example subset
{md(R(tables['instruct_comparison']))}

{md(R(tables['instruct_chrf_summary']))}

## B2. Ablations ({core.CFG['xglm']}, 1,000-example subset)
{md(R(tables['ablation_results']))}

## Compute
{comp.round(1).to_markdown(index=False) if len(comp) else 'none'}

## Deviations and warnings (timestamped log across all sessions; later entries supersede earlier ones)
{warnings}
"""
    open(fr("RESULTS.md"), "w").write(text)
    summary()


def summary():
    out = []
    p = R("analysis", "accuracy_ci.csv")
    if os.path.exists(p):
        for r in pd.read_csv(p).itertuples():
            out.append(f"{r.view:32s} acc {r.accuracy:5.2f} [{r.acc_ci_lo:5.2f},{r.acc_ci_hi:5.2f}] mF1 {r.macro_f1:5.2f}")
    p = R("analysis", "paired_tests.csv")
    if os.path.exists(p):
        for r in pd.read_csv(p).itertuples():
            out.append(f"{r.b} - {r.a}: {r.diff_b_minus_a:+.2f} pts, McNemar p={r.mcnemar_exact_p:.3g}")
    p = R("analysis", "chrf_summary.csv")
    if os.path.exists(p):
        for r in pd.read_csv(p).query("field == 'chrf_mean'").itertuples():
            out.append(f"chrF {r.setting}@{r.view}: mean {r.mean:.1f}, median {r.median:.1f}")
    p = R("instruct", "comparison_with_xglm.csv")
    if os.path.exists(p):
        out.append("Qwen acc: " + ", ".join(f"{r.setting} {r.instruct_acc:.1f}" for r in pd.read_csv(p).itertuples()))
    print("\n".join(["===== SUMMARY ====="] + out[:29]))


# ----------------------------------------------------------------------------- main
def main():
    sanity()  # raises SystemExit on any mismatch
    run_stage("A1_statistics", a1)
    run_stage("A2_chrf", a2)
    run_stage("A3_manual_check", a3)
    run_stage("A4_error_sheet", a4)
    tabulate_errors()
    if RUN_B1:
        run_stage("B1_instruct", b1)
    else:
        warn("B1 skipped (RUN_B1=0)")
    if RUN_B2:
        run_stage("B2_ablations", b2)
    else:
        warn("B2 skipped (RUN_B2=0)")
    final()
    print("done ->", R("final_results", "RESULTS.md"))


if __name__ == "__main__":
    main()
