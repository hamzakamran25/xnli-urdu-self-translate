# Compare our loglik() with the authors' harness (HuggingFaceAutoLM.loglikelihood_rolling) on real XNLI-ur prompts.
import os, sys, numpy as np, pandas as pd
from lm_eval.models.huggingface import AutoCausalLM
import importlib.util as iu
_sp = iu.spec_from_file_location("xnli_task", "lm-evaluation-harness/lm_eval/tasks/xnli.py")
_x = iu.module_from_spec(_sp); _sp.loader.exec_module(_x); XNLI_ur, XNLI_en = _x.XNLI_ur, _x.XNLI_en
os.environ.update(OUT_DIR="./smoke_cmp", XGLM_MODEL="facebook/xglm-564M", LIMIT="12", TOKENS_PER_BATCH="256")
sys.argv = ["x"]; sys.path.insert(0, ".")
import xnli_ur_selftranslate as R
df = pd.read_csv("smoke_smoke12/data/xnli_ur_all.csv", keep_default_na=False).iloc[:6]
import gc
lm = AutoCausalLM(pretrained="facebook/xglm-564M", batch_size=1, device="cpu")
res = {}
for cls, lang, pc, hc in [(XNLI_ur, "ur", "ur_premise", "ur_hypothesis"), (XNLI_en, "en", "en_premise", "en_hypothesis")]:
    t = cls.__new__(cls)
    theirs_txt, ours_txt = [], []
    for p, h in zip(df[pc], df[hc]):
        ctx = t.doc_to_text({"premise": p, "hypothesis": h})
        theirs_txt += [ctx.replace("[MASK]", w) for w in (t.ENTAILMENT_LABEL, t.NEUTRAL_LABEL, t.CONTRADICTION_LABEL)]
        ours_txt += [R.nli_text(p, h, R.WORDS[lang], k) for k in range(3)]
    assert theirs_txt == ours_txt, "prompt strings differ"
    res[lang] = (ours_txt, np.array(lm.loglikelihood_rolling([(s,) for s in theirs_txt])))
del lm; gc.collect()
for lang, (txt, theirs) in res.items():
    ours = np.array(R.loglik(txt))
    print(lang, "prompts identical; max |diff| =", np.abs(theirs - ours).max(), "| argmax agree:",
          (theirs.reshape(-1,3).argmax(1) == ours.reshape(-1,3).argmax(1)).all())
    print("   e.g.", theirs[:3].round(4), ours[:3].round(4))
