# Re-generate XGLM-564M self-translations for 10 Urdu sentences and compare with the authors' release.
import os, sys, pandas as pd
os.environ.update(OUT_DIR="./smoke_cmp", XGLM_MODEL="facebook/xglm-564M", LIMIT="12", GEN_BS="5")
sys.argv = ["x"]; sys.path.insert(0, ".")
import xnli_ur_selftranslate as R
ur = pd.read_parquet("data/ur_test.parquet")
rel = R.read_tsv("data/ur_xglm-564M.tsv")
idx = [0, 1, 3, 6, 9, 12, 15, 300, 2000, 4000]
src = [ur.hypothesis[i] for i in idx]
ours = R.xglm_self_translate(src, R.FLORES_SHOTS)
exact = 0
for i, o in zip(idx, ours):
    r = rel.hypothesis[i]; exact += (o == r)
    print(f"{i:5d} {'SAME' if o == r else 'DIFF'}\n   ours: {o}\n   rel : {r}")
print(f"exact match {exact}/{len(idx)}")
