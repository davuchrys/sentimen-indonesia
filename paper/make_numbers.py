"""Menyalin angka dari results/results.json ke numbers.tex, supaya angka di paper selalu sama dengan hasil notebook."""
import json
from pathlib import Path

here = Path(__file__).parent
r = json.loads((here.parent / "results" / "results.json").read_text(encoding="utf8"))
b, t, s, e, cal = r["baseline"], r["baseline"]["test"], r["significance"], r["eda"], r["calibration"]
bert, pc, eff, raw = r["indobert"], r["per_class"], r["efficiency"], r["raw_format"]
neg = {x["subset"]: x for x in r["negation"]}
M = {}


def p1(x): return f"{100 * x:.1f}"
def sci(x):
    m, ex = f"{x:.1e}".split("e")
    return rf"{m}\times10^{{{int(ex)}}}"


KEYS = {"F": "macro_f1", "P": "macro_precision", "R": "macro_recall", "A": "accuracy"}
for tag, key in (("Maj", "majority"), ("Nb", "nb"), ("Svm", "svm"), ("LrD", "lr_default"), ("Lr", "lr_tuned")):
    for k, v in KEYS.items(): M[tag + k] = p1(t[key][v])
    M[tag + "M"] = f"{t[key]['mcc']:.3f}"
for k, v in KEYS.items():
    M["Bert" + k], M["BertSd" + k], M["BertSel" + k] = p1(bert["mean"][v]), p1(bert["std"][v]), p1(bert["selected"][v])
M["BertM"], M["BertSdM"], M["BertSelM"] = (f"{bert[k]['mcc']:.3f}" for k in ("mean", "std", "selected"))
for tag, k in (("Lr", "lr_tuned"), ("Bert", "indobert")):
    for c in ("positive", "neutral", "negative"):
        for short, m in (("Pr", "precision"), ("Re", "recall"), ("Fo", "f1-score")):
            M[f"{tag}{c.capitalize()}{short}"] = p1(pc[k][c][m])
    M[tag + "RawF"] = p1(raw[k]["raw"]["macro_f1"])
M |= {"NegTrain": f"{e['negation_pct']['train']['all']:.1f}", "NegValid": f"{e['negation_pct']['valid']['all']:.1f}",
      "NegTest": f"{e['negation_pct']['test']['all']:.1f}", "OovValid": f"{e['oov_token_pct']['valid']:.1f}", "OovTest": f"{e['oov_token_pct']['test']:.1f}",
      "ImbRatio": f"{e['imbalance_ratio_train']:.1f}", "ShiftTest": sci(e["shift_p"]["test"]), "ShiftValid": f"{e['shift_p']['valid']:.3f}",
      "LenPosTrain": f"{e['median_len']['train']['positive']:.0f}", "LenPosTest": f"{e['median_len']['test']['positive']:.0f}",
      "BestLR": rf"${bert['best_lr'] * 1e5:.0f}\times10^{{-5}}$", "BestC": f"{b['best']['C']:.0f}", "NFeat": f"{b['n_features']:,}".replace(",", "{,}"),
      "LrValF": p1(b["valid"]["lr_tuned"]["macro_f1"]), "SvmValF": p1(r["best_svm"]["valid_macro_f1"]), "NbValF": p1(r["best_nb"]["valid_macro_f1"]),
      "BertValMean": p1(sum(x["valid_macro_f1"] for x in bert["seeds"]) / len(bert["seeds"])),
      "BertMinF": p1(min(x["test_macro_f1"] for x in bert["seeds"])), "BertMaxF": p1(max(x["test_macro_f1"] for x in bert["seeds"])),
      "Diff": p1(s["diff"]), "DiffLo": p1(s["diff_ci"][0]), "DiffHi": p1(s["diff_ci"][1]), "LrLo": p1(s["lr_ci"][0]), "LrHi": p1(s["lr_ci"][1]),
      "BertLo": p1(s["bert_ci"][0]), "BertHi": p1(s["bert_ci"][1]), "OnlyLr": s["mcnemar"]["only_first"], "OnlyBert": s["mcnemar"]["only_second"],
      "McP": sci(s["mcnemar"]["p"]), "McPMax": sci(max(x["p"] for x in s["mcnemar_all_seeds"].values())),
      "TempT": f"{cal['T']:.3f}", "EceLr": f"{cal['ece_lr']:.3f}", "EceBert": f"{cal['ece_bert']:.3f}", "EceBertT": f"{cal['ece_bert_T']:.3f}",
      "LatLr": f"{eff['lr_cpu']['p50_ms']:.1f}", "LatBertCpu": f"{eff['bert_cpu']['p50_ms']:.0f}", "LatBertGpu": f"{eff['bert_gpu']['p50_ms']:.0f}",
      "SizeLr": f"{eff['lr_size_mb']:.0f}", "SizeBert": f"{eff['bert_size_mb']:.0f}", "TrainMin": f"{eff['bert_train_minutes_mean']:.1f}", "TrainLr": f"{eff['lr_train_seconds']:.1f}",
      "ProbeLr": r["probes"]["lr_correct"], "ProbeBert": r["probes"]["bert_correct"], "ProbeN": r["probes"]["n"], "NErr": len(r["errors"])}
for tag, k in (("NegAll", "with negation"), ("NoNeg", "without negation"), ("NegPos", "negation & true positive"), ("NegNeu", "negation & true neutral"), ("NegNeg", "negation & true negative")):
    M |= {tag + "N": neg[k]["n"], tag + "Lr": p1(neg[k]["lr_acc"]), tag + "Bert": p1(neg[k]["bert_acc_seed_mean"])}
(here / "numbers.tex").write_text("% Dibuat otomatis oleh make_numbers.py\n" + "".join(rf"\newcommand{{\{k}}}{{{v}}}" + "\n" for k, v in M.items()), encoding="utf8")
print(len(M), "angka ditulis")
