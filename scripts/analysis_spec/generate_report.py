#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Generate standalone interactive HTML ablation report for Qwen3.8-27B spec decode."""

import json
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from pathlib import Path

import regex as re

EXCEL_PATH = Path("scripts/output/spec_decode_top_p0.8_top_k100_两轮对比.xlsx")
DIAG_DIR = Path("scripts/output/diag-len-qwen38")
OUT_DIR = Path("scripts/analysis_spec")
TEMPLATE_HTML = OUT_DIR / "template.html"
OUT_HTML = OUT_DIR / "qwen38_ablation_analysis.html"

NS = {
    "m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
}


def col_to_idx(ref: str) -> int:
    col = re.match(r"([A-Z]+)", ref).group(1)
    idx = 0
    for c in col:
        idx = idx * 26 + (ord(c) - ord("A") + 1)
    return idx - 1


def load_sheets(path: Path, names: list[str]) -> dict[str, list[list[str]]]:
    out: dict[str, list[list[str]]] = {}
    with zipfile.ZipFile(path) as z:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in z.namelist():
            ss = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in ss.findall("m:si", NS):
                shared.append("".join(t.text or "" for t in si.findall(".//m:t", NS)))
        wb = ET.fromstring(z.read("xl/workbook.xml"))
        rels = {
            rel.attrib["Id"]: rel.attrib["Target"].lstrip("/")
            for rel in ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        }
        for sh in wb.findall(".//m:sheet", NS):
            name = sh.attrib["name"]
            if name not in names:
                continue
            target = rels[
                sh.attrib[
                    "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
                ]
            ]
            if not target.startswith("xl/"):
                target = "xl/" + target
            root = ET.fromstring(z.read(target))
            rows: list[list[str]] = []
            for row in root.findall(".//m:sheetData/m:row", NS):
                r: dict[int, str] = {}
                for c in row.findall("m:c", NS):
                    idx = col_to_idx(c.attrib["r"])
                    t = c.attrib.get("t")
                    v = c.find("m:v", NS)
                    if t == "s" and v is not None:
                        val = shared[int(v.text)]
                    elif t == "inlineStr":
                        val = "".join(x.text or "" for x in c.findall(".//m:t", NS))
                    elif v is not None:
                        val = v.text
                    else:
                        val = ""
                    r[idx] = val
                if r:
                    max_c = max(r.keys())
                    rows.append([r.get(i, "") for i in range(max_c + 1)])
            out[name] = rows
    return out


def to_float(v: str):
    try:
        return float(v)
    except Exception:
        return None


def classify_qwen38(draft: str) -> dict:
    if draft in ("原生 MTP", "原生 MTP · 7 步", "Inco DFlash2", "Red Hat DSpark"):
        return {
            "group": "baseline",
            "group_label": "公开/原生基线",
            "short": draft,
            "arch": (
                "Native MTP (1L FullAttn)"
                if "原生" in draft
                else (
                    "DFlash2 (5L SWA w=2048)"
                    if "Inco" in draft
                    else "DSpark (5L SWA, TP4)"
                )
            ),
            "note": (
                "冻结主干内置 MTP"
                if "原生" in draft
                else (
                    "Inco 公开 7 步 SWA 草稿"
                    if "Inco" in draft
                    else "Red Hat 公开 8 步草稿 (TP4)"
                )
            ),
        }
    if draft.startswith("DeepSpec DMTP ·"):
        sub = draft.replace("DeepSpec DMTP · ", "")
        return {
            "group": "residual_dmtp",
            "group_label": "Residual DMTP (冻结原生MTP+残差块)",
            "short": f"Res-DMTP {sub}",
            "arch": "Frozen Native MTP(T1) + 5L DFlash2 Residual(T2-7)",
            "note": {
                "run1": "Double-anchor, MTPPrefixConditioner, slot_input_norm=False",
                "1norm run1": "Double-anchor, slot_input_norm=True (init=0.002)",
                "1norm hidden run1": (
                    "Double-anchor, layout=hidden, slot_input_norm=True"
                ),
            }.get(sub, sub),
        }
    if draft.startswith("DeepSpec DMTP7"):
        sub = (
            draft.replace("DeepSpec DMTP7", "").strip(" ·") or "sandwich_1norm (Markov)"
        )
        return {
            "group": "dmtp7",
            "group_label": "DMTP7 (SlotConv k=3, g=64)",
            "short": f"DMTP7 {sub}",
            "arch": "5L Qwen3DMTP7 (FullAttn, SlotConv k=3 g=64)",
            "note": {
                "sandwich_1norm (Markov)": (
                    "Markov head + sandwich_norm + slot_input_norm"
                ),
                "original selector": "Top-16 Selector + 1:1 sTV, layout=original",
                "hidden selector": "Top-16 Selector + 1:1 sTV, layout=hidden",
                "predecessor selector": "Top-16 Selector + 1:1 sTV, layout=predecessor",
            }.get(sub, sub),
        }
    if draft.startswith("DeepSpec DFlash2"):
        sub = draft.replace("DeepSpec DFlash2 · ", "")
        return {
            "group": "dflash2",
            "group_label": "DeepSpec DFlash2 损失/比例消融",
            "short": f"DFlash2 {sub}",
            "arch": "5L Qwen3DFlash2 (FullAttn, conv k=2 g=16)",
            "note": {
                "run3": "Draft CE0.1+TV1.8, Sel CE1.0 (无 Sel TV)",
                "sum1_run1": "Draft CE0.05+TV0.9, Sel CE0.5 (无 Sel TV)",
                "sum1_sTV-1-9_run1": "Draft:Sel = 1:9 (Sel TV=1.62)",
                "sum1_sTV_run1": "Draft:Sel = 1:1 (Draft TV=0.9, Sel TV=0.9)",
                "sum1_sTV-9-1_run1": "Draft:Sel = 9:1 (Draft TV=1.62, Sel TV=0.18)",
                "sum1_sTV_dpace_run1": "Draft:Sel = 1:1 + dpace 动态位置权重",
            }.get(sub, sub),
        }
    if draft == "DeepSpec DSpark":
        return {
            "group": "dspark_mtp7",
            "group_label": "DSpark & MTP7 微调对照",
            "short": "DeepSpec DSpark",
            "arch": "5L Qwen3DSpark (FullAttn, Markov head)",
            "note": "5 层 DSpark + Markov head, target=[1,16,31,46,61]",
        }
    if draft == "DeepSpec MTP7":
        return {
            "group": "dspark_mtp7",
            "group_label": "DSpark & MTP7 微调对照",
            "short": "DeepSpec MTP7 (FT)",
            "arch": "1L Native MTP 微调 (lr=2e-4, 7-step unroll)",
            "note": "在 4K PerfectBlend 上微调原生 MTP 层",
        }
    return {
        "group": "other",
        "group_label": "其他",
        "short": draft,
        "arch": draft,
        "note": "",
    }


def extract_dataset():
    sheets = load_sheets(
        EXCEL_PATH,
        [
            "接受长度对比",
            "得分与吞吐量",
            "分步接受数",
            "阶段统计",
            "数据集评分",
            "两轮对比",
            "统计口径",
        ],
    )

    st_map = {}
    for row in sheets["得分与吞吐量"][3:]:
        row += [""] * (15 - len(row))
        key = (row[0], row[1], int(float(row[2])) if row[2] else None)
        st_map[key] = {
            "scores": {
                "AIME25": to_float(row[6]),
                "GPQA": to_float(row[7]),
                "GSM8K": to_float(row[8]),
                "MTBench": to_float(row[9]),
            },
            "tps": {
                "AIME25": to_float(row[10]),
                "GPQA": to_float(row[11]),
                "GSM8K": to_float(row[12]),
                "MTBench": to_float(row[13]),
                "total": to_float(row[14]),
            },
        }

    pos_cnt = defaultdict(lambda: defaultdict(lambda: {"drafts": 0, "pos": [0] * 8}))
    pos_thk_ds = defaultdict(lambda: defaultdict(lambda: {"drafts": 0, "pos": [0] * 8}))
    for row in sheets["分步接受数"][3:]:
        row += [""] * (18 - len(row))
        ds, model, draft, step, k, tp, dtp, phase, drafts, avg_len = row[:10]
        key = (model, draft, int(float(step)) if step else None)
        d = pos_cnt[key][phase]
        d["drafts"] += int(float(drafts or 0))
        for i in range(8):
            if row[10 + i] != "":
                d["pos"][i] += int(float(row[10 + i]))
        if phase == "思考":
            dd = pos_thk_ds[key][ds]
            dd["drafts"] += int(float(drafts or 0))
            for i in range(8):
                if row[10 + i] != "":
                    dd["pos"][i] += int(float(row[10 + i]))

    phase_agg = defaultdict(
        lambda: defaultdict(
            lambda: {"drafts": 0, "accepted": 0, "tokens": 0, "time": 0.0}
        )
    )
    phase_ds = defaultdict(lambda: defaultdict(dict))
    for row in sheets["阶段统计"][3:]:
        row += [""] * (16 - len(row))
        (
            ds,
            model,
            draft,
            step,
            k,
            tp,
            dtp,
            phase,
            drafts,
            prop,
            acc,
            avg_draft,
            avg_len,
            out_tok,
            secs,
            tps,
        ) = row[:16]
        key = (model, draft, int(float(step)) if step else None)
        a = phase_agg[key][phase]
        a["drafts"] += int(float(drafts or 0))
        a["accepted"] += int(float(acc or 0))
        a["tokens"] += int(float(out_tok or 0))
        a["time"] += float(secs or 0)
        phase_ds[key][ds][phase] = {
            "avg_len": round(float(avg_len), 4),
            "drafts": int(float(drafts or 0)),
            "accepted": int(float(acc or 0)),
            "tokens": int(float(out_tok or 0)),
            "tps": round(float(tps), 1),
        }

    # Parse alignment TV info from 统计口径
    tv_notes = {}
    for row in sheets["统计口径"][3:]:
        if len(row) >= 2:
            k_txt, v_txt = row[0], row[1]
            m = re.match(r"^(DeepSpec .+?) · step (\d+)$", k_txt)
            if m:
                d_name, stp = m.group(1), int(m.group(2))
                # Extract max TV values
                tv_all = re.findall(r"全词表最大 TV ([0-9.]+)", v_txt)
                tv_cond = re.findall(r"最大条件 TV ([0-9.]+)", v_txt)
                tv_prop = re.findall(
                    r"最大提议分布 TV ([0-9.]+)|实际提议分布最大总变差 ([0-9.]+)", v_txt
                )
                tv_prompts = re.findall(
                    r"(original|arithmetic|science) 最大 TV ([0-9.]+)", v_txt
                )
                max_tv = None
                if tv_all:
                    max_tv = float(tv_all[0])
                elif tv_prompts:
                    max_tv = max(float(x[1]) for x in tv_prompts)
                elif tv_prop:
                    vals = [float(a or b) for a, b in tv_prop]
                    max_tv = max(vals)
                elif tv_cond:
                    max_tv = float(tv_cond[0])
                tv_notes[(d_name, stp)] = {
                    "max_tv": round(max_tv, 5) if max_tv is not None else None,
                    "cond_tv": round(float(tv_cond[0]), 5) if tv_cond else None,
                    "detail": v_txt,
                }

    # Two-round comparison for Qwen3.8
    two_round = []
    for row in sheets["两轮对比"][3:]:
        row += [""] * 23
        if row[1] == "Qwen3.8-27B" and row[7] != "":
            two_round.append(
                {
                    "dataset": row[0],
                    "draft": row[2],
                    "r1_acc": round(float(row[7]), 4),
                    "r2_acc": round(float(row[8]), 4),
                    "delta_acc": round(float(row[9]), 4),
                    "r1_score": to_float(row[11]),
                    "r2_score": to_float(row[12]),
                }
            )

    qwen38_records = []
    other_records = []

    for row in sheets["接受长度对比"][3:]:
        row += [""] * (12 - len(row))
        model, draft, step, k, tp, dtp, aime, gpqa, gsm, mtb, wavg, mavg = row[:12]
        step_int = int(float(step)) if step else None
        key = (model, draft, step_int)
        st = st_map[key]
        pa = phase_agg[key]
        pc = pos_cnt[key]["全程"]
        k_int = int(float(k))
        p_rates = [round(pc["pos"][i] / pc["drafts"], 5) for i in range(k_int)]
        cond = [p_rates[0]] + [
            round(p_rates[i] / p_rates[i - 1], 5) if p_rates[i - 1] > 0 else 0.0
            for i in range(1, k_int)
        ]
        thk_len = 1.0 + pa["思考"]["accepted"] / pa["思考"]["drafts"]
        ans_len = 1.0 + pa["回答"]["accepted"] / pa["回答"]["drafts"]
        ms_per_round = pa["全程"]["time"] * 1000.0 / pa["全程"]["drafts"]

        rec = {
            "model": model,
            "draft": draft,
            "step": step_int,
            "k": k_int,
            "tp": int(float(tp)),
            "weighted": round(float(wavg), 5),
            "mean": round(float(mavg), 5),
            "AIME25": round(float(aime), 5),
            "GPQA": round(float(gpqa), 5),
            "GSM8K": round(float(gsm), 5),
            "MTBench": round(float(mtb), 5),
            "think": round(thk_len, 5),
            "answer": round(ans_len, 5),
            "tps": round(st["tps"]["total"], 1),
            "tps_ds": {
                k2: round(v2, 1) for k2, v2 in st["tps"].items() if k2 != "total"
            },
            "scores": st["scores"],
            "ms_per_round": round(ms_per_round, 3),
            "drafts": pa["全程"]["drafts"],
            "tokens": pa["全程"]["tokens"],
            "p": p_rates,
            "cond": cond,
            "phase_ds": phase_ds[key],
        }
        if model == "Qwen3.8-27B":
            meta = classify_qwen38(draft)
            rec.update(meta)
            tv = tv_notes.get((draft, step_int))
            rec["max_tv"] = tv["max_tv"] if tv else None
            rec["cond_tv"] = tv["cond_tv"] if tv else None
            qwen38_records.append(rec)
        else:
            other_records.append(rec)

    diag_len = extract_len_diag(phase_ds, pos_thk_ds)

    return {
        "qwen38": qwen38_records,
        "others": other_records,
        "two_round": two_round,
        "diag_len": diag_len,
    }


def extract_len_diag(phase_ds: dict, pos_thk_ds: dict) -> list[dict]:
    """Load 4K/8K diagnostic runs and merge with 32K thinking baselines."""
    if not DIAG_DIR.is_dir():
        return []
    specs = [
        (
            "inco-dflash2",
            "Inco DFlash2 (SWA w=2048)",
            "#38bdf8",
            ("Qwen3.8-27B", "Inco DFlash2", None),
            "",
        ),
        (
            "native-mtp7",
            "原生 MTP · 7 步 (FullAttn)",
            "#60a5fa",
            ("Qwen3.8-27B", "原生 MTP · 7 步", None),
            "",
        ),
        (
            "dmtp-1norm-hidden-s6000",
            "Res-DMTP 1norm-hidden (s6000)",
            "#34d399",
            ("Qwen3.8-27B", "DeepSpec DMTP · 1norm hidden run1", 4800),
            "32K参照为s4800",
        ),
        (
            "dmtp7-sandwich-s14000",
            "DMTP7 sandwich_1norm (s14000)",
            "#c084fc",
            ("Qwen3.8-27B", "DeepSpec DMTP7", 14000),
            "",
        ),
        (
            "dflash2-sTV-s14000",
            "DFlash2 sTV 1:1 (s14000)",
            "#fbbf24",
            ("Qwen3.8-27B", "DeepSpec DFlash2 · sum1_sTV_run1", 14000),
            "",
        ),
        (
            "deepspec-mtp7-s6400",
            "DeepSpec MTP7 FT (s6400)",
            "#f87171",
            ("Qwen3.8-27B", "DeepSpec MTP7", 5800),
            "32K参照为s5800",
        ),
    ]
    ds_map = {"gpqa": "GPQA Diamond", "aime25": "AIME25"}
    out = []
    for scene, label, color, excel_key, ref_note in specs:
        fp = DIAG_DIR / f"{scene}.json"
        if not fp.is_file():
            continue
        raw = json.loads(fp.read_text(encoding="utf-8"))
        entry: dict = {
            "scene": scene,
            "label": label,
            "color": color,
            "ref_note": ref_note,
            "datasets": {},
        }
        for ds_short, ds_full in ds_map.items():
            d4 = raw["caps"]["4096"][ds_short]
            d8 = raw["caps"]["8192"][ds_short]
            d32 = phase_ds[excel_key][ds_full]["思考"]
            dr48 = d8["rounds"] - d4["rounds"]
            da48 = d8["accepted"] - d4["accepted"]
            m48 = 1.0 + da48 / dr48 if dr48 > 0 else 0.0
            dr832 = d32["drafts"] - d8["rounds"]
            da832 = d32["accepted"] - d8["accepted"]
            m832 = 1.0 + da832 / dr832 if dr832 > 0 else 0.0

            p4 = [round(x, 5) for x in d4["pos_rates"][:7]]
            p48 = [
                round((d8["positions"][i] - d4["positions"][i]) / dr48, 5)
                if dr48 > 0
                else 0.0
                for i in range(7)
            ]
            pt32 = pos_thk_ds[excel_key][ds_full]
            p32 = [
                round(pt32["pos"][i] / pt32["drafts"], 5) if pt32["drafts"] > 0 else 0.0
                for i in range(7)
            ]

            def to_cond(arr: list[float]) -> list[float]:
                return [arr[0]] + [
                    round(arr[i] / arr[i - 1], 5) if arr[i - 1] > 0 else 0.0
                    for i in range(1, len(arr))
                ]

            entry["datasets"][ds_short] = {
                "cum4k": round(d4["avg_accept_len"], 4),
                "cum8k": round(d8["avg_accept_len"], 4),
                "cum32k": round(d32["avg_len"], 4),
                "seg0_4k": round(d4["avg_accept_len"], 4),
                "seg4k_8k": round(m48, 4),
                "seg8k_32k": round(m832, 4),
                "hit4k": f"{d4['hit_length_cap']}/{d4['num_questions']}",
                "hit8k": f"{d8['hit_length_cap']}/{d8['num_questions']}",
                "p4": p4,
                "p48": p48,
                "p32": p32,
                "c4": to_cond(p4),
                "c48": to_cond(p48),
                "c32": to_cond(p32),
            }
        out.append(entry)
    return out


def build_html(data: dict) -> str:
    data_json = json.dumps(data, ensure_ascii=False)
    template = TEMPLATE_HTML.read_text(encoding="utf-8")
    return template.replace("__DATA_JSON__", data_json)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = extract_dataset()
    html = build_html(data)
    OUT_HTML.write_text(html, encoding="utf-8")
    print(
        f"Wrote {OUT_HTML} ({len(html):,} bytes): "
        f"{len(data['qwen38'])} Qwen3.8 configs, "
        f"{len(data['others'])} reference configs, "
        f"{len(data['two_round'])} two-round rows."
    )


if __name__ == "__main__":
    main()
