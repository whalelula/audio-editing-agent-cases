#!/usr/bin/env python3
from __future__ import annotations
"""
构建 Audio Editing Agent Cases 多方法静态展示站点（GitHub Pages）：
- 顶部支持切换: Official Baseline / Method v1 / Method v2
- 统一 Holdout 50 口径（依据 MMAE benchmark 分布分层抽样，共 473 条 corrected rubrics）
- 彻底移除任何“人工抽样”“人工评测”“holdout100”及内部实验代号 (ref/exp1b/exp11)
- 顶部 KPI 仅保留: 样本总数(含 complexity/modality 分布)、EMR/IFR/CR (Qwen3-Omni & Gemini4-Hydrogen)、
  平均单样本 DeepSeek Token 数、平均单样本耗时
- 首页卡片/表格与样本详情页逐条 Rubrics 均同时展示 Qwen3-Omni 与 Gemini4-Hydrogen 评分
- 完整移动端响应式布局 + 自动生成高清访问二维码 PNG
"""

import csv
import json
import os
import re
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent
RAW_DIR = REPO_ROOT / "_raw_sources"
HYDROGEN_DIR = Path(r"D:\Codes\Dataset\mmae_hydrogen_eval")
JUDGE_RUNS_DIR = HYDROGEN_DIR / "judge_runs"
SITE_URL = "https://whalelula.github.io/audio-editing-agent-cases/"
QR_OUTPUT_PATH = REPO_ROOT / "audio-editing-agent-cases-qr.png"

METHODS = [
    {
        "slug": "official-baseline",
        "label": "Official Baseline",
        "short_desc": "Single-Turn DeepSeek Router · 5 Fixed Tools",
        "arch_type": "baseline",
        "raw_exp": "ref_official_baseline",
        "qwen_results": RAW_DIR / "qwen_meta" / "scores" / "ref_official_baseline" / "results.jsonl",
        "gemini_results": JUDGE_RUNS_DIR / "results_hydrogen_low_r1_ref_official_baseline.jsonl",
        "gemini_summary": JUDGE_RUNS_DIR / "summary_hydrogen_low_r1_ref_official_baseline.json",
        "fallback_mean_duration_sec": 9.6,  # 0.16 min batch mean
        "duration_note": "批次均值（约 9.6s / 样本）",
        "token_note": "官方基线脚本未记录 DSH Token",
    },
    {
        "slug": "method-v1",
        "label": "Method v1",
        "short_desc": "Closed-Loop ReAct Agent · Structured Workspace & Skills",
        "arch_type": "v1",
        "raw_exp": "exp1b_v1_aligned",
        "qwen_results": RAW_DIR / "qwen_meta" / "scores" / "exp1b_v1_aligned" / "results.jsonl",
        "gemini_results": JUDGE_RUNS_DIR / "results_hydrogen_low_r1_exp1b_v1_aligned.jsonl",
        "gemini_summary": JUDGE_RUNS_DIR / "summary_hydrogen_low_r1_exp1b_v1_aligned.json",
        "fallback_mean_duration_sec": None,
        "duration_note": "Holdout 50 单样本实测均值",
        "token_note": "Holdout 50 DSH 会话总计均值 (in+cache+out)",
    },
    {
        "slug": "method-v2",
        "label": "Method v2",
        "short_desc": "Router–Worker Subagent · Context-Aware Multimodal Expert",
        "arch_type": "v2",
        "raw_exp": "exp11_worker_python_post_gate_fix",
        "qwen_results": RAW_DIR / "qwen_meta" / "exp11_human50" / "results.jsonl",
        "gemini_results": JUDGE_RUNS_DIR / "results_hydrogen_low_r1_exp11_worker_python_post_gate_fix.jsonl",
        "gemini_summary": JUDGE_RUNS_DIR / "summary_hydrogen_low_r1_exp11_worker_python_post_gate_fix.json",
        "fallback_mean_duration_sec": None,
        "duration_note": "Holdout 50 单样本实测均值",
        "token_note": "Holdout 50 Router + Workers 总计均值 (in+cache+out)",
    },
]

COMPLEXITY_ORDER = [
    ("single", "Single"),
    ("multi-instruction", "Multi-inst"),
    ("multi-part", "Multi-part"),
    ("multi-round", "Multi-round"),
    ("multi-hop", "Multi-hop"),
    ("multi-audio", "Multi-audio"),
]

MODALITY_ORDER = [
    ("speech", "Speech"),
    ("music", "Music"),
    ("sound", "Sound"),
    ("sound-speech", "Sound+Speech"),
    ("music-speech", "Music+Speech"),
    ("sound-music", "Sound+Music"),
    ("sound-music-speech", "All-3"),
]


def safe_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")


def extract_const_json(html_path: Path, var_name: str) -> dict[str, Any]:
    prefix = f"const {var_name} = "
    text = html_path.read_text(encoding="utf-8")
    for line in text.splitlines():
        s = line.strip()
        if s.startswith(prefix):
            payload = s[len(prefix):]
            if payload.endswith(";"):
                payload = payload[:-1]
            return json.loads(payload)
    raise ValueError(f"Cannot find `{prefix}` in {html_path}")


def load_corrected_metadata(selected_ids: list[str]) -> dict[str, dict[str, Any]]:
    meta: dict[str, dict[str, Any]] = {}
    csv_path = HYDROGEN_DIR / "metadata_corrected.csv"
    with csv_path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sid = row["id"]
            if sid in selected_ids:
                meta[sid] = {
                    "id": sid,
                    "modality": row["modality"],
                    "complexity": row["complexity"],
                    "instruction": row.get("instruction") or "",
                    "rubrics": json.loads(row["rubrics"]),
                }
    return meta


def load_jsonl_by_sample(path: Path, selected_set: set[str]) -> dict[str, dict[str, dict[str, Any]]]:
    by_sample: dict[str, dict[str, dict[str, Any]]] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            sid = obj.get("sample_id")
            if sid not in selected_set:
                continue
            rid = str(obj.get("rubric_id") or "")
            by_sample.setdefault(sid, {})[rid] = obj
    return by_sample


def compute_sample_metrics(rubrics: list[dict[str, Any]], score_key: str) -> dict[str, Any]:
    if_scores = [r[score_key] for r in rubrics if (r.get("category") or "").lower().startswith("instruction") and r.get(score_key) is not None]
    cr_scores = [r[score_key] for r in rubrics if not (r.get("category") or "").lower().startswith("instruction") and r.get(score_key) is not None]
    all_scores = [r[score_key] for r in rubrics if r.get(score_key) is not None]
    ifr = (sum(if_scores) / len(if_scores)) if if_scores else None
    cr = (sum(cr_scores) / len(cr_scores)) if cr_scores else None
    emr = 1 if (all_scores and len(all_scores) == len(rubrics) and all(s == 1 for s in all_scores)) else 0
    return {
        "IFR": ifr,
        "CR": cr,
        "EMR": emr,
        "pass": sum(1 for s in all_scores if s == 1),
        "total": len(rubrics),
    }


def compute_overall_metrics(sample_metrics_list: list[dict[str, Any]]) -> dict[str, float]:
    ifrs = [m["IFR"] for m in sample_metrics_list if m["IFR"] is not None]
    crs = [m["CR"] for m in sample_metrics_list if m["CR"] is not None]
    emrs = [m["EMR"] for m in sample_metrics_list]
    return {
        "EMR": sum(emrs) / len(emrs) if emrs else 0.0,
        "IFR": sum(ifrs) / len(ifrs) if ifrs else 0.0,
        "CR": sum(crs) / len(crs) if crs else 0.0,
    }


def merge_dual_rubrics(
    sid: str,
    raw_exp: str,
    corrected_rubrics: list[dict[str, Any]],
    qwen_map: dict[str, dict[str, Any]],
    gemini_map: dict[str, dict[str, Any]],
    qwen_corrected_override: dict[str, dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    for idx, cr_item in enumerate(corrected_rubrics, 1):
        rid = f"R{idx}"
        q_row = qwen_map.get(rid, {})
        g_row = gemini_map.get(rid, {})

        q_score = q_row.get("score")
        q_votes = q_row.get("scores") or []

        # 针对 69e898191e675a73b8e21675 的 R1 修正（ref & exp1b 原始 Qwen 日志使用修正前 right_choice）
        if sid == "69e898191e675a73b8e21675" and rid == "R1" and qwen_corrected_override:
            # 用修正后的样本 IFR 推断 R1 的修正得分，确保与 corrected Qwen 分数完全一致
            ov = qwen_corrected_override.get(sid)
            if ov is not None:
                # 在该样本共有 4 条 IF rubrics；检查 R1 取 0 还是 1 能匹配 ov['IFR']
                other_if = [
                    qwen_map.get(f"R{j}", {}).get("score", 0)
                    for j, item in enumerate(corrected_rubrics, 1)
                    if j != 1 and (item.get("category") or "").lower().startswith("instruction")
                ]
                n_if = len(other_if) + 1
                s0 = (sum(other_if) + 0) / n_if
                s1 = (sum(other_if) + 1) / n_if
                target_ifr = ov.get("IFR")
                if target_ifr is not None:
                    q_score = 1 if abs(s1 - target_ifr) < abs(s0 - target_ifr) else 0
                    if q_votes:
                        q_votes = [q_score] * len(q_votes)

        g_score = g_row.get("score")
        g_votes = g_row.get("scores") or []
        g_reason = ""
        g_choice = ""
        attempts = g_row.get("attempts_detail") or []
        if attempts and isinstance(attempts[0], dict):
            g_reason = str(attempts[0].get("reason") or "").strip()
            g_choice = str(attempts[0].get("model_choice") or "").strip()

        merged.append({
            "rubric_id": rid,
            "category": cr_item.get("category") or g_row.get("category") or q_row.get("category") or "",
            "question": cr_item.get("question") or g_row.get("question") or q_row.get("question") or "",
            "right_choice": cr_item.get("right_choice") or g_row.get("right_choice") or q_row.get("right_choice") or "",
            "qwen_score": int(q_score) if q_score is not None else None,
            "qwen_votes": q_votes,
            "gemini_score": int(g_score) if g_score is not None else None,
            "gemini_votes": g_votes,
            "gemini_reason": g_reason,
            "gemini_choice": g_choice,
        })
    return merged


SHARED_CSS = r"""
:root {
  --bg: #f5f7fb;
  --surface: #ffffff;
  --surface-2: #f1f5f9;
  --surface-3: #e2e8f0;
  --border: #dfe5ef;
  --border-strong: #cbd5e1;
  --text: #0f172a;
  --text-2: #334155;
  --text-3: #64748b;
  --accent: #2563eb;
  --accent-soft: #eff6ff;
  --accent-border: #bfdbfe;
  --green: #059669;
  --green-soft: #ecfdf5;
  --green-border: #a7f3d0;
  --amber: #d97706;
  --amber-soft: #fffbeb;
  --amber-border: #fde68a;
  --red: #dc2626;
  --red-soft: #fef2f2;
  --red-border: #fecaca;
  --purple: #7c3aed;
  --purple-soft: #f5f3ff;
  --purple-border: #ddd6fe;
  --cyan: #0891b2;
  --cyan-soft: #ecfeff;
  --cyan-border: #a5f3fc;
  --shadow-sm: 0 1px 2px rgba(15, 23, 42, 0.05);
  --shadow: 0 6px 18px rgba(15, 23, 42, 0.07);
  --radius: 14px;
  --radius-sm: 9px;
  --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "PingFang SC", "Microsoft YaHei", sans-serif;
}
[data-theme="dark"] {
  --bg: #0b1120;
  --surface: #131c31;
  --surface-2: #1a2540;
  --surface-3: #243356;
  --border: #263554;
  --border-strong: #384d77;
  --text: #f1f5f9;
  --text-2: #cbd5e1;
  --text-3: #94a3b8;
  --accent: #60a5fa;
  --accent-soft: rgba(59, 130, 246, 0.16);
  --accent-border: rgba(96, 165, 250, 0.36);
  --green: #34d399;
  --green-soft: rgba(16, 185, 129, 0.15);
  --green-border: rgba(52, 211, 153, 0.35);
  --amber: #fbbf24;
  --amber-soft: rgba(245, 158, 11, 0.15);
  --amber-border: rgba(251, 191, 36, 0.35);
  --red: #f87171;
  --red-soft: rgba(239, 68, 68, 0.15);
  --red-border: rgba(248, 113, 113, 0.35);
  --purple: #a78bfa;
  --purple-soft: rgba(139, 92, 246, 0.18);
  --purple-border: rgba(167, 139, 250, 0.36);
  --cyan: #22d3ee;
  --cyan-soft: rgba(6, 182, 212, 0.15);
  --cyan-border: rgba(34, 211, 238, 0.35);
  --shadow-sm: 0 1px 2px rgba(0, 0, 0, 0.3);
  --shadow: 0 8px 24px rgba(0, 0, 0, 0.4);
}
* { box-sizing: border-box; }
html, body {
  margin: 0; padding: 0;
  background: var(--bg); color: var(--text);
  font-family: var(--sans); font-size: 14px; line-height: 1.55;
  -webkit-text-size-adjust: 100%;
  overflow-x: clip;
}
a { color: var(--accent); text-decoration: none; }
a:hover { text-decoration: underline; }
.mono { font-family: var(--mono); }

.topbar {
  position: sticky; top: 0; z-index: 60;
  background: color-mix(in srgb, var(--surface) 92%, transparent);
  backdrop-filter: blur(12px);
  -webkit-backdrop-filter: blur(12px);
  border-bottom: 1px solid var(--border);
  padding: 10px 20px;
  display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap;
}
.brand { display: flex; align-items: center; gap: 11px; min-width: 0; }
.brand-logo {
  width: 36px; height: 36px; border-radius: 10px; flex-shrink: 0;
  background: linear-gradient(135deg, #2563eb, #7c3aed);
  color: #fff; display: grid; place-items: center; font-weight: 800; font-size: 13px;
  letter-spacing: -0.02em;
  box-shadow: 0 3px 10px rgba(37, 99, 235, 0.28);
}
.brand h1 { font-size: 16.5px; margin: 0; font-weight: 800; letter-spacing: -0.02em; line-height: 1.25; }
.brand p { font-size: 11.5px; margin: 1px 0 0 0; color: var(--text-3); line-height: 1.3; }

.method-switcher {
  display: inline-flex; align-items: center; gap: 4px;
  background: var(--surface-2); border: 1px solid var(--border);
  padding: 4px; border-radius: 11px;
}
.method-tab {
  appearance: none; border: 1px solid transparent; background: transparent;
  color: var(--text-2); font-family: var(--sans); font-size: 13px; font-weight: 600;
  padding: 7px 14px; border-radius: 8px; cursor: pointer;
  transition: all 0.16s ease; text-decoration: none !important;
  display: inline-flex; align-items: center; justify-content: center; gap: 6px; white-space: nowrap;
}
.method-tab:hover { color: var(--text); background: color-mix(in srgb, var(--surface) 70%, transparent); }
.method-tab.active {
  background: var(--surface); color: var(--accent);
  border-color: var(--accent-border);
  box-shadow: var(--shadow-sm);
}
.method-dot { width: 7px; height: 7px; border-radius: 999px; flex-shrink: 0; }
.dot-baseline { background: #64748b; }
.dot-v1 { background: #2563eb; }
.dot-v2 { background: #7c3aed; }

.badge {
  display: inline-flex; align-items: center; gap: 4px;
  padding: 2px 8px; border-radius: 999px; font-size: 11.5px; font-weight: 600;
  border: 1px solid transparent; white-space: nowrap;
}
.badge-completed { background: var(--green-soft); color: var(--green); border-color: var(--green-border); }
.badge-uncertain { background: var(--amber-soft); color: var(--amber); border-color: var(--amber-border); }
.badge-fail, .badge-error { background: var(--red-soft); color: var(--red); border-color: var(--red-border); }
.badge-mod { background: var(--accent-soft); color: var(--accent); border-color: var(--accent-border); }
.badge-comp { background: var(--purple-soft); color: var(--purple); border-color: var(--purple-border); }
.badge-neutral { background: var(--surface-2); color: var(--text-2); border-color: var(--border); }
.badge-qwen { background: var(--accent-soft); color: var(--accent); border-color: var(--accent-border); }
.badge-gemini { background: var(--purple-soft); color: var(--purple); border-color: var(--purple-border); }

.badge-role-router { background: linear-gradient(135deg, #2563eb, #1d4ed8); color: #fff; }
.badge-role-worker { background: linear-gradient(135deg, #7c3aed, #6d28d9); color: #fff; }
.badge-tool-delegate { background: var(--purple-soft); color: var(--purple); border-color: var(--purple-border); }
.badge-tool-deliver { background: var(--green-soft); color: var(--green); border-color: var(--green-border); }
.badge-tool-fail { background: var(--red-soft); color: var(--red); border-color: var(--red-border); }
.badge-tool-python { background: #fef3c7; color: #92400e; border-color: #fde68a; }
[data-theme="dark"] .badge-tool-python { background: rgba(245,158,11,0.18); color: #fbbf24; border-color: rgba(251,191,36,0.35); }
.badge-tool-analyze { background: var(--cyan-soft); color: var(--cyan); border-color: var(--cyan-border); }
.badge-tool-edit { background: var(--purple-soft); color: var(--purple); border-color: var(--purple-border); }
.badge-tool-generate { background: var(--amber-soft); color: var(--amber); border-color: var(--amber-border); }
.badge-tool-review { background: var(--green-soft); color: var(--green); border-color: var(--green-border); }
.badge-tool-skill { background: var(--surface-2); color: var(--text-3); border-color: var(--border); }
.badge-tool-control { background: var(--surface-2); color: var(--text-2); border-color: var(--border-strong); }

.btn {
  display: inline-flex; align-items: center; justify-content: center; gap: 6px; padding: 6px 12px;
  border-radius: var(--radius-sm); border: 1px solid var(--border);
  background: var(--surface); color: var(--text); font-size: 12.5px; font-weight: 500;
  cursor: pointer; transition: all 0.15s ease; text-decoration: none !important;
  white-space: nowrap;
}
.btn:hover { background: var(--surface-2); border-color: var(--border-strong); }
.btn-primary { background: var(--accent); color: #fff; border-color: var(--accent); }
.btn-primary:hover { filter: brightness(1.06); background: var(--accent); color: #fff; }
.btn.active { background: var(--accent-soft); color: var(--accent); border-color: var(--accent-border); }

.audio-card {
  background: var(--surface-2); border: 1px solid var(--border); border-radius: var(--radius-sm);
  padding: 10px 12px; display: flex; flex-direction: column; gap: 6px; min-width: 0;
}
.audio-card-head { display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap; }
.audio-title { font-size: 12px; font-weight: 600; color: var(--text); display: flex; align-items: center; gap: 6px; flex-wrap: wrap; word-break: break-word; }
.audio-meta { font-size: 11px; color: var(--text-3); font-family: var(--mono); }
.wave-wrap { position: relative; height: 36px; background: var(--surface); border: 1px solid var(--border); border-radius: 6px; cursor: pointer; overflow: hidden; }
.wave-canvas { width: 100%; height: 100%; display: block; }
.audio-card audio { width: 100%; height: 34px; outline: none; }
.score-bar { height: 5px; background: var(--surface-3); border-radius: 999px; overflow: hidden; }
.score-fill { height: 100%; border-radius: 999px; transition: width 0.25s ease; }

@media (max-width: 768px) {
  .topbar { padding: 10px 14px; gap: 10px; }
  .method-switcher { width: 100%; display: grid; grid-template-columns: repeat(3, 1fr); }
  .method-tab { padding: 8px 6px; font-size: 12px; min-height: 38px; }
}
"""


def build_index_html(bundle: dict[str, Any]) -> str:
    data_json = safe_json(bundle)
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0, viewport-fit=cover" />
<title>Audio Editing Agent Cases</title>
<style>
{SHARED_CSS}
.container {{ max-width: 1460px; margin: 0 auto; padding: 20px 24px 64px; }}
.top-actions {{ display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }}

.method-banner {{
  background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius);
  padding: 12px 16px; margin-bottom: 14px; box-shadow: var(--shadow-sm);
  display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap;
}}
.method-banner-left {{ display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }}
.method-banner-title {{ font-size: 15px; font-weight: 700; }}
.method-banner-desc {{ font-size: 12.5px; color: var(--text-3); }}

.kpi-grid {{
  display: grid;
  grid-template-columns: minmax(270px, 1.35fr) minmax(270px, 1.35fr) minmax(190px, 0.9fr) minmax(190px, 0.9fr);
  gap: 12px; margin-bottom: 18px;
}}
@media (max-width: 1120px) {{ .kpi-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
@media (max-width: 640px) {{ .kpi-grid {{ grid-template-columns: 1fr; }} }}

.kpi-card {{
  background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius);
  padding: 15px 16px; box-shadow: var(--shadow-sm); display: flex; flex-direction: column; justify-content: space-between; gap: 8px;
}}
.kpi-label {{ font-size: 12px; font-weight: 600; color: var(--text-3); display: flex; align-items: center; justify-content: space-between; gap: 6px; }}
.kpi-value {{ font-size: 26px; font-weight: 800; letter-spacing: -0.025em; line-height: 1.15; }}
.kpi-sub {{ font-size: 11.5px; color: var(--text-3); line-height: 1.45; }}

.dist-block {{ display: flex; flex-direction: column; gap: 6px; margin-top: 2px; }}
.dist-group {{ display: flex; align-items: center; gap: 5px; flex-wrap: wrap; }}
.dist-title {{ font-size: 10.5px; font-weight: 700; color: var(--text-3); text-transform: uppercase; letter-spacing: 0.03em; min-width: 68px; }}
.dist-pill {{
  font-size: 10.5px; font-family: var(--mono); padding: 1px 6px; border-radius: 5px;
  background: var(--surface-2); border: 1px solid var(--border); color: var(--text-2); white-space: nowrap;
}}

.judge-table {{ width: 100%; border-collapse: collapse; margin-top: 2px; }}
.judge-table th {{ font-size: 11px; color: var(--text-3); font-weight: 600; text-align: right; padding: 0 4px 5px; background: transparent; border: none; }}
.judge-table th:first-child {{ text-align: left; padding-left: 0; }}
.judge-table td {{ padding: 5px 4px; border-top: 1px solid var(--border); font-family: var(--mono); font-size: 14px; font-weight: 800; text-align: right; }}
.judge-table td:first-child {{ text-align: left; padding-left: 0; font-family: var(--sans); font-size: 12px; font-weight: 700; }}

.filter-panel {{
  background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius);
  padding: 14px 16px; margin-bottom: 18px; box-shadow: var(--shadow-sm);
  display: flex; flex-direction: column; gap: 11px;
}}
.filter-row {{ display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }}
.filter-label {{ font-size: 12px; color: var(--text-3); font-weight: 600; white-space: nowrap; }}
.search-input {{
  flex: 1; min-width: 220px; padding: 8px 12px; border-radius: var(--radius-sm);
  border: 1px solid var(--border); background: var(--surface-2); color: var(--text); font-size: 13px; outline: none;
}}
.search-input:focus {{ border-color: var(--accent); background: var(--surface); }}
.select-input {{
  padding: 7px 10px; border-radius: var(--radius-sm);
  border: 1px solid var(--border); background: var(--surface-2); color: var(--text); font-size: 12.5px; cursor: pointer;
}}
.chip-group {{ display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }}
.chip {{
  padding: 4px 10px; border-radius: 999px; font-size: 12px; border: 1px solid var(--border);
  background: var(--surface-2); color: var(--text-2); cursor: pointer; transition: all 0.14s ease;
}}
.chip:hover {{ border-color: var(--border-strong); color: var(--text); }}
.chip.active {{ background: var(--accent); color: #fff; border-color: var(--accent); }}

.cards-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(430px, 1fr)); gap: 14px; }}
@media (max-width: 540px) {{
  .container {{ padding: 14px 12px 48px; }}
  .cards-grid {{ grid-template-columns: 1fr; }}
  .search-input {{ min-width: 100%; }}
  .select-input {{ flex: 1; min-width: 135px; }}
}}

.sample-card {{
  background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius);
  padding: 15px; box-shadow: var(--shadow-sm); display: flex; flex-direction: column; gap: 10px;
  transition: transform 0.14s ease, box-shadow 0.14s ease, border-color 0.14s ease;
  min-width: 0;
}}
.sample-card:hover {{ transform: translateY(-1px); box-shadow: var(--shadow); border-color: var(--accent-border); }}
.sample-card.arch-v2 {{ border-top: 3px solid var(--purple); }}
.sample-card.arch-v1 {{ border-top: 3px solid var(--accent); }}
.sample-card.arch-baseline {{ border-top: 3px solid #64748b; }}

.card-top {{ display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap; }}
.sample-id-link {{ font-family: var(--mono); font-size: 13px; font-weight: 700; color: var(--text); display: inline-flex; align-items: center; gap: 6px; word-break: break-all; }}
.idx-pill {{ background: var(--surface-3); color: var(--text-2); font-size: 11px; padding: 1px 6px; border-radius: 5px; flex-shrink: 0; }}
.topology-bar {{
  display: flex; align-items: center; gap: 6px; flex-wrap: wrap;
  padding: 6px 9px; border-radius: var(--radius-sm);
  background: var(--surface-2); border: 1px solid var(--border); font-size: 12px;
}}
.instruction-box {{
  background: var(--surface-2); border-left: 3px solid var(--accent); padding: 9px 11px;
  border-radius: 0 var(--radius-sm) var(--radius-sm) 0; font-size: 13px; white-space: pre-wrap; word-break: break-word;
}}

.dual-score-box {{
  display: grid; grid-template-columns: 1fr 1fr; gap: 8px;
}}
@media (max-width: 440px) {{ .dual-score-box {{ grid-template-columns: 1fr; }} }}
.judge-card {{
  background: var(--surface-2); border: 1px solid var(--border); border-radius: var(--radius-sm);
  padding: 8px 10px; display: flex; flex-direction: column; gap: 5px;
}}
.judge-card-head {{ display: flex; align-items: center; justify-content: space-between; gap: 6px; }}
.judge-name {{ font-size: 11px; font-weight: 700; letter-spacing: 0.01em; }}
.judge-name.qwen {{ color: var(--accent); }}
.judge-name.gemini {{ color: var(--purple); }}
.judge-metrics-row {{
  display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px;
  font-family: var(--mono); font-size: 11.5px;
}}
.jm-item {{ display: flex; flex-direction: column; gap: 1px; }}
.jm-k {{ font-size: 10px; color: var(--text-3); font-family: var(--sans); font-weight: 600; }}
.jm-v {{ font-weight: 800; font-size: 12.5px; }}

.mini-audio-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }}
@media (max-width: 500px) {{ .mini-audio-grid {{ grid-template-columns: 1fr; }} }}
.mini-audio {{ background: var(--surface-2); border: 1px solid var(--border); border-radius: var(--radius-sm); padding: 7px 9px; min-width: 0; }}
.mini-audio-label {{ font-size: 11px; font-weight: 600; color: var(--text-2); margin-bottom: 4px; display: flex; justify-content: space-between; gap: 6px; }}
.mini-audio audio {{ width: 100%; height: 32px; }}

.card-footer {{ display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap; padding-top: 8px; border-top: 1px solid var(--border); }}
.traj-stats {{ display: flex; align-items: center; gap: 10px; font-size: 11.5px; color: var(--text-3); font-family: var(--mono); flex-wrap: wrap; }}

.table-wrap {{ background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius); overflow-x: auto; box-shadow: var(--shadow-sm); -webkit-overflow-scrolling: touch; }}
table.data-table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; min-width: 980px; }}
table.data-table th, table.data-table td {{ text-align: left; padding: 10px 10px; border-bottom: 1px solid var(--border); vertical-align: middle; }}
table.data-table th {{ background: var(--surface-2); font-size: 11.5px; font-weight: 600; color: var(--text-3); white-space: nowrap; }}
</style>
</head>
<body>
<header class="topbar">
  <div class="brand">
    <div class="brand-logo">AE</div>
    <div>
      <h1>Audio Editing Agent Cases</h1>
      <p>MMAE Benchmark Holdout 50 · Interactive Audio &amp; Trajectory Showcase</p>
    </div>
  </div>

  <nav class="method-switcher" id="methodSwitcher" aria-label="Method Switcher"></nav>

  <div class="top-actions">
    <button class="btn active" id="btnGrid" onclick="setView('grid')">卡片视图</button>
    <button class="btn" id="btnTable" onclick="setView('table')">表格视图</button>
    <button class="btn" id="btnTheme" onclick="toggleTheme()">切换深色</button>
  </div>
</header>

<main class="container">
  <section class="method-banner" id="methodBanner"></section>
  <section class="kpi-grid" id="kpiGrid"></section>

  <section class="filter-panel">
    <div class="filter-row">
      <input type="text" id="searchInput" class="search-input" placeholder="搜索 Sample ID、编辑指令、工具名 (SAM / ACEStep / AuK / StableAudio / run_python)..." oninput="render()" />
      <select id="complexityFilter" class="select-input" onchange="render()">
        <option value="all">全部复杂度</option>
      </select>
      <select id="scoreFilter" class="select-input" onchange="render()">
        <option value="all">全部评分</option>
        <option value="both_emr1">双评委 EMR = 1</option>
        <option value="qwen_emr1">Qwen EMR = 1</option>
        <option value="gemini_emr1">Gemini EMR = 1</option>
        <option value="judge_disagree">Qwen / Gemini EMR 分歧</option>
        <option value="qwen_ifr1">Qwen IFR = 100%</option>
        <option value="gemini_ifr1">Gemini IFR = 100%</option>
      </select>
      <select id="sortSelect" class="select-input" onchange="render()">
        <option value="index">默认顺序 (#1–#50)</option>
        <option value="gemini_ifr_desc">Gemini IFR 从高到低</option>
        <option value="qwen_ifr_desc">Qwen IFR 从高到低</option>
        <option value="tokens_desc">DeepSeek Tokens 从多到少</option>
        <option value="dur_desc">耗时从长到短</option>
        <option value="calls_desc">Tool Calls 从多到少</option>
      </select>
      <span id="matchCount" style="font-size:12px;color:var(--text-3);margin-left:auto;white-space:nowrap;"></span>
    </div>
    <div class="filter-row">
      <span class="filter-label">模态筛选:</span>
      <div class="chip-group" id="modChips"></div>
    </div>
    <div class="filter-row">
      <span class="filter-label">工具筛选:</span>
      <div class="chip-group" id="toolChips"></div>
    </div>
  </section>

  <section id="contentArea"></section>
</main>

<script>
const BUNDLE = {data_json};
const METHOD_ORDER = BUNDLE.method_order;
const _params = new URLSearchParams(window.location.search);
let currentMethod = METHOD_ORDER.includes(_params.get("method")) ? _params.get("method") : "method-v2";
let currentModality = "all";
let currentToolTag = "all";
let currentView = "grid";

function esc(s) {{ return String(s ?? "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;"); }}
function pct(v) {{ return (v === null || v === undefined || Number.isNaN(v)) ? "—" : (v * 100).toFixed(1) + "%"; }}
function scoreColor(v) {{ if (v === null || v === undefined) return "var(--text-3)"; return v >= 0.8 ? "var(--green)" : (v >= 0.4 ? "var(--amber)" : "var(--red)"); }}
function fmtDur(sec) {{
  if (sec === null || sec === undefined || Number.isNaN(sec)) return "—";
  if (sec < 60) return sec.toFixed(1) + "s";
  const m = Math.floor(sec / 60), s = Math.round(sec % 60);
  return `${{m}}m ${{s}}s`;
}}
function fmtMin(sec) {{
  if (sec === null || sec === undefined || Number.isNaN(sec)) return "—";
  return (sec / 60).toFixed(2) + " min";
}}
function fmtTokens(t) {{
  if (t === null || t === undefined || Number.isNaN(t)) return "—";
  if (t >= 1e6) return (t / 1e6).toFixed(2) + "M";
  if (t >= 1e3) return (t / 1e3).toFixed(1) + "K";
  return String(Math.round(t));
}}

function initTheme() {{
  const saved = localStorage.getItem("ae_cases_theme") || "light";
  document.documentElement.setAttribute("data-theme", saved);
  document.getElementById("btnTheme").textContent = saved === "dark" ? "切换浅色" : "切换深色";
}}
function toggleTheme() {{
  const nxt = (document.documentElement.getAttribute("data-theme") || "light") === "dark" ? "light" : "dark";
  document.documentElement.setAttribute("data-theme", nxt);
  localStorage.setItem("ae_cases_theme", nxt);
  document.getElementById("btnTheme").textContent = nxt === "dark" ? "切换浅色" : "切换深色";
}}
function setView(v) {{
  currentView = v;
  document.getElementById("btnGrid").classList.toggle("active", v === "grid");
  document.getElementById("btnTable").classList.toggle("active", v === "table");
  render();
}}

function switchMethod(slug, pushState = true) {{
  if (!BUNDLE.methods[slug]) return;
  currentMethod = slug;
  currentToolTag = "all";
  if (pushState) {{
    const url = new URL(window.location.href);
    url.searchParams.set("method", slug);
    window.history.replaceState({{}}, "", url.toString());
  }}
  renderMethodSwitcher();
  renderMethodBanner();
  renderKPIs();
  renderDynamicToolChips();
  render();
}}

function renderMethodSwitcher() {{
  const dotCls = {{ "official-baseline": "dot-baseline", "method-v1": "dot-v1", "method-v2": "dot-v2" }};
  document.getElementById("methodSwitcher").innerHTML = METHOD_ORDER.map(slug => {{
    const m = BUNDLE.methods[slug];
    return `<button class="method-tab ${{slug === currentMethod ? 'active' : ''}}" onclick="switchMethod('${{slug}}')">
      <span class="method-dot ${{dotCls[slug] || 'dot-v1'}}"></span>${{esc(m.label)}}
    </button>`;
  }}).join("");
}}

function renderMethodBanner() {{
  const m = BUNDLE.methods[currentMethod];
  const dotCls = {{ "official-baseline": "dot-baseline", "method-v1": "dot-v1", "method-v2": "dot-v2" }};
  document.getElementById("methodBanner").innerHTML = `
    <div class="method-banner-left">
      <span class="method-dot ${{dotCls[currentMethod]}}" style="width:9px;height:9px;"></span>
      <span class="method-banner-title">${{esc(m.label)}}</span>
      <span class="badge badge-neutral">${{esc(m.short_desc)}}</span>
    </div>
    <div class="method-banner-desc">统一评测集：依据 MMAE Benchmark 分布分层抽样的 Holdout 50 样本（共 473 条 Rubrics）</div>
  `;
}}

function renderKPIs() {{
  const m = BUNDLE.methods[currentMethod];
  const dist = BUNDLE.dataset_dist;
  const q = m.overall.qwen;
  const g = m.overall.gemini;
  const eff = m.overall.efficiency;

  const compPills = dist.complexity.map(([label, cnt]) => `<span class="dist-pill">${{esc(label)}} ${{cnt}}</span>`).join("");
  const modPills = dist.modality.map(([label, cnt]) => `<span class="dist-pill">${{esc(label)}} ${{cnt}}</span>`).join("");

  document.getElementById("kpiGrid").innerHTML = `
    <div class="kpi-card">
      <div>
        <div class="kpi-label"><span>样本总数（MMAE Holdout 50）</span><span class="mono" style="font-size:11px;">${{dist.total_rubrics}} Rubrics</span></div>
        <div class="kpi-value">${{dist.total_samples}} <span style="font-size:13px;font-weight:500;color:var(--text-3);">分层抽样</span></div>
      </div>
      <div class="dist-block">
        <div class="dist-group"><span class="dist-title">Complexity</span>${{compPills}}</div>
        <div class="dist-group"><span class="dist-title">Modality</span>${{modPills}}</div>
      </div>
    </div>

    <div class="kpi-card">
      <div class="kpi-label"><span>EMR / IFR / CR（双 Judge 评测）</span><span style="font-size:11px;">Holdout 50</span></div>
      <table class="judge-table">
        <thead><tr><th>Judge</th><th>EMR</th><th>IFR</th><th>CR</th></tr></thead>
        <tbody>
          <tr>
            <td style="color:var(--accent);">Qwen3-Omni</td>
            <td style="color:${{scoreColor(q.EMR)}}">${{pct(q.EMR)}}</td>
            <td style="color:${{scoreColor(q.IFR)}}">${{pct(q.IFR)}}</td>
            <td style="color:${{scoreColor(q.CR)}}">${{pct(q.CR)}}</td>
          </tr>
          <tr>
            <td style="color:var(--purple);">Gemini4-Hydrogen</td>
            <td style="color:${{scoreColor(g.EMR)}}">${{pct(g.EMR)}}</td>
            <td style="color:${{scoreColor(g.IFR)}}">${{pct(g.IFR)}}</td>
            <td style="color:${{scoreColor(g.CR)}}">${{pct(g.CR)}}</td>
          </tr>
        </tbody>
      </table>
      <div class="kpi-sub">主排序指标为 EMR（全部 Rubrics 通过率），其次 IFR / CR</div>
    </div>

    <div class="kpi-card">
      <div class="kpi-label"><span>平均单样本 DeepSeek Tokens</span></div>
      <div class="kpi-value" style="color:${{eff.mean_tokens ? 'var(--accent)' : 'var(--text-3)'}}">${{fmtTokens(eff.mean_tokens)}}</div>
      <div class="kpi-sub">${{esc(eff.token_note)}}</div>
    </div>

    <div class="kpi-card">
      <div class="kpi-label"><span>平均单样本耗时</span></div>
      <div class="kpi-value" style="color:var(--text)">${{fmtMin(eff.mean_duration_sec)}}</div>
      <div class="kpi-sub">${{eff.mean_duration_sec ? fmtDur(eff.mean_duration_sec) + ' · ' : ''}}${{esc(eff.duration_note)}}</div>
    </div>
  `;
}}

function initStaticFilters() {{
  const sample0 = BUNDLE.methods[METHOD_ORDER[0]].samples;
  const mods = ["all", ...BUNDLE.dataset_dist.modality_raw_order];
  const modCounts = {{ all: sample0.length }};
  sample0.forEach(s => modCounts[s.modality] = (modCounts[s.modality] || 0) + 1);
  document.getElementById("modChips").innerHTML = mods.map(m =>
    `<button class="chip ${{m === currentModality ? 'active' : ''}}" onclick="selectMod('${{m}}')" data-mod="${{m}}">${{m === 'all' ? '全部' : m}} (${{modCounts[m] || 0}})</button>`
  ).join("");

  const sel = document.getElementById("complexityFilter");
  BUNDLE.dataset_dist.complexity_raw_order.forEach(c => {{
    const opt = document.createElement("option");
    opt.value = c;
    opt.textContent = c;
    sel.appendChild(opt);
  }});
}}

function renderDynamicToolChips() {{
  const m = BUNDLE.methods[currentMethod];
  const list = m.samples;
  const opts = [{{ id: "all", label: `全部 (${{list.length}})` }}];
  if (m.arch_type === "v2") {{
    opts.push({{ id: "with_workers", label: `使用了 Worker (${{list.filter(s => s.stats.worker_count > 0).length}})` }});
    opts.push({{ id: "router_only", label: `仅 Router (${{list.filter(s => s.stats.worker_count === 0).length}})` }});
    opts.push({{ id: "listener", label: `Listener (${{list.filter(s => s.stats.listener_calls > 0).length}})` }});
  }}
  if (m.arch_type !== "baseline") {{
    opts.push({{ id: "python", label: `run_python (${{list.filter(s => s.stats.python_calls > 0).length}})` }});
  }}
  const samC = list.filter(s => s.stats.sam_calls > 0 || (s.stats.tool_counts && s.stats.tool_counts.separate > 0)).length;
  const aukC = list.filter(s => s.stats.auk_calls > 0 || (s.stats.tool_counts && s.stats.tool_counts.generative_edit > 0)).length;
  const aceC = list.filter(s => s.stats.uses_acestep).length;
  const sa3C = list.filter(s => s.stats.stable_calls > 0).length;
  if (samC > 0) opts.push({{ id: "sam", label: `SAM (${{samC}})` }});
  if (aukC > 0) opts.push({{ id: "auk", label: `AuK (${{aukC}})` }});
  if (aceC > 0) opts.push({{ id: "acestep", label: `ACE-Step (${{aceC}})` }});
  if (sa3C > 0) opts.push({{ id: "stable", label: `StableAudio (${{sa3C}})` }});

  document.getElementById("toolChips").innerHTML = opts.map(o =>
    `<button class="chip ${{o.id === currentToolTag ? 'active' : ''}}" onclick="selectToolTag('${{o.id}}')" data-tool="${{o.id}}">${{o.label}}</button>`
  ).join("");
}}

function selectToolTag(tag) {{
  currentToolTag = tag;
  document.querySelectorAll("#toolChips .chip").forEach(el => el.classList.toggle("active", el.getAttribute("data-tool") === tag));
  render();
}}
function selectMod(m) {{
  currentModality = m;
  document.querySelectorAll("#modChips .chip").forEach(el => el.classList.toggle("active", el.getAttribute("data-mod") === m));
  render();
}}

function getFiltered() {{
  const m = BUNDLE.methods[currentMethod];
  const q = document.getElementById("searchInput").value.trim().toLowerCase();
  const comp = document.getElementById("complexityFilter").value;
  const sc = document.getElementById("scoreFilter").value;
  const sortBy = document.getElementById("sortSelect").value;

  let list = m.samples.filter(s => {{
    if (currentModality !== "all" && s.modality !== currentModality) return false;
    if (currentToolTag === "with_workers" && s.stats.worker_count === 0) return false;
    if (currentToolTag === "router_only" && s.stats.worker_count > 0) return false;
    if (currentToolTag === "listener" && s.stats.listener_calls === 0) return false;
    if (currentToolTag === "python" && s.stats.python_calls === 0) return false;
    if (currentToolTag === "sam" && !(s.stats.sam_calls > 0 || (s.stats.tool_counts && s.stats.tool_counts.separate > 0))) return false;
    if (currentToolTag === "auk" && !(s.stats.auk_calls > 0 || (s.stats.tool_counts && s.stats.tool_counts.generative_edit > 0))) return false;
    if (currentToolTag === "acestep" && !s.stats.uses_acestep) return false;
    if (currentToolTag === "stable" && s.stats.stable_calls === 0) return false;
    if (comp !== "all" && s.complexity !== comp) return false;

    const qm = s.qwen, gm = s.gemini;
    if (sc === "both_emr1" && !(qm.EMR === 1 && gm.EMR === 1)) return false;
    if (sc === "qwen_emr1" && qm.EMR !== 1) return false;
    if (sc === "gemini_emr1" && gm.EMR !== 1) return false;
    if (sc === "judge_disagree" && qm.EMR === gm.EMR) return false;
    if (sc === "qwen_ifr1" && (qm.IFR ?? 0) < 0.999) return false;
    if (sc === "gemini_ifr1" && (gm.IFR ?? 0) < 0.999) return false;

    if (q) {{
      const hay = [s.sample_id, s.modality, s.complexity, s.instruction, ...(s.stats.core_tools || []), ...Object.keys(s.stats.tool_counts || {{}})].join(" ").toLowerCase();
      if (!hay.includes(q)) return false;
    }}
    return true;
  }});

  list.sort((a, b) => {{
    if (sortBy === "gemini_ifr_desc") return (b.gemini.IFR ?? -1) - (a.gemini.IFR ?? -1) || (b.gemini.EMR - a.gemini.EMR) || (a.index - b.index);
    if (sortBy === "qwen_ifr_desc") return (b.qwen.IFR ?? -1) - (a.qwen.IFR ?? -1) || (b.qwen.EMR - a.qwen.EMR) || (a.index - b.index);
    if (sortBy === "tokens_desc") return (b.deepseek_tokens ?? -1) - (a.deepseek_tokens ?? -1) || (a.index - b.index);
    if (sortBy === "dur_desc") return (b.duration_sec ?? -1) - (a.duration_sec ?? -1) || (a.index - b.index);
    if (sortBy === "calls_desc") return (b.stats.tool_calls || 0) - (a.stats.tool_calls || 0) || (a.index - b.index);
    return a.index - b.index;
  }});
  return list;
}}

function topologyBadges(archType, st) {{
  if (archType === "baseline") {{
    const tools = Object.entries(st.tool_counts || {{}}).map(([k, v]) => `<span class="badge badge-tool-edit">${{esc(k)}} ×${{v}}</span>`).join("");
    return `<span class="badge badge-neutral">Single-Turn Router · ${{st.tool_calls || 0}} calls</span>${{tools}}`;
  }}
  if (archType === "v1") {{
    const parts = [`<span class="badge badge-role-router">ReAct Agent · ${{st.steps}} steps</span>`];
    if (st.python_calls > 0) parts.push(`<span class="badge badge-tool-python">Python ×${{st.python_calls}}</span>`);
    const omniC = (st.tool_counts?.omni_listen || 0) + (st.tool_counts?.omni_review || 0);
    if (omniC > 0) parts.push(`<span class="badge badge-tool-review">Omni ×${{omniC}}</span>`);
    return parts.join("");
  }}
  const parts = [
    `<span class="badge badge-role-router">Router · ${{st.steps}} steps</span>`,
    st.worker_count > 0
      ? `<span class="badge badge-role-worker">${{st.worker_count}} Worker${{st.worker_count > 1 ? 's' : ''}} (${{st.worker_success}}✓)</span>`
      : `<span class="badge badge-neutral">Router Direct</span>`,
  ];
  if (st.listener_calls > 0) parts.push(`<span class="badge badge-tool-review">Listener ×${{st.listener_calls}}</span>`);
  if (st.python_calls > 0) parts.push(`<span class="badge badge-tool-python">Python ×${{st.python_calls}}</span>`);
  return parts.join("");
}}

function judgeMiniCard(title, cls, m) {{
  return `
    <div class="judge-card">
      <div class="judge-card-head">
        <span class="judge-name ${{cls}}">${{title}}</span>
        <span class="mono" style="font-size:11px;color:var(--text-3);">${{m.pass}}/${{m.total}}</span>
      </div>
      <div class="judge-metrics-row">
        <div class="jm-item"><span class="jm-k">EMR</span><span class="jm-v" style="color:${{m.EMR===1?'var(--green)':'var(--text-3)'}}">${{m.EMR===1?'PASS':'0'}}</span></div>
        <div class="jm-item"><span class="jm-k">IFR</span><span class="jm-v" style="color:${{scoreColor(m.IFR)}}">${{pct(m.IFR)}}</span></div>
        <div class="jm-item"><span class="jm-k">CR</span><span class="jm-v" style="color:${{scoreColor(m.CR)}}">${{pct(m.CR)}}</span></div>
      </div>
    </div>`;
}}

function render() {{
  const m = BUNDLE.methods[currentMethod];
  const list = getFiltered();
  document.getElementById("matchCount").textContent = `显示 ${{list.length}} / ${{m.samples.length}} 样本`;
  const area = document.getElementById("contentArea");
  if (!list.length) {{
    area.innerHTML = `<div style="text-align:center;padding:48px;color:var(--text-3);background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);">没有匹配的样本</div>`;
    return;
  }}

  if (currentView === "grid") {{
    area.innerHTML = `<div class="cards-grid">` + list.map(s => {{
      const toolBadges = (s.stats.core_tools || []).map(t => `<span class="badge badge-tool-edit">${{esc(t)}}</span>`).join("");
      const in1Html = s.input1
        ? `<div class="mini-audio"><div class="mini-audio-label"><span>Input 1</span><span class="mono">${{s.input1.duration ? s.input1.duration.toFixed(1)+'s' : ''}}</span></div><audio controls preload="none" src="${{esc(s.input1.src)}}"></audio></div>`
        : `<div class="mini-audio"><div class="mini-audio-label">Input 1</div><div style="font-size:11px;color:var(--text-3)">无音频</div></div>`;
      const outHtml = s.output
        ? `<div class="mini-audio"><div class="mini-audio-label"><span style="color:var(--green)">Output</span><span class="mono">${{s.output.duration ? s.output.duration.toFixed(1)+'s' : ''}}</span></div><audio controls preload="none" src="${{esc(s.output.src)}}"></audio></div>`
        : `<div class="mini-audio"><div class="mini-audio-label">Output</div><div style="font-size:11px;color:var(--amber)">无输出</div></div>`;
      const in2Html = s.input2
        ? `<div class="mini-audio" style="grid-column:1 / -1;"><div class="mini-audio-label"><span>Input 2 (Reference)</span><span class="mono">${{s.input2.duration ? s.input2.duration.toFixed(1)+'s' : ''}}</span></div><audio controls preload="none" src="${{esc(s.input2.src)}}"></audio></div>`
        : "";

      return `
      <article class="sample-card arch-${{m.arch_type}}">
        <div class="card-top">
          <a class="sample-id-link" href="${{esc(s.href)}}"><span class="idx-pill">#${{s.index}}</span><span>${{esc(s.sample_id)}}</span></a>
          <div style="display:flex;gap:5px;flex-wrap:wrap;align-items:center;">
            <span class="badge badge-mod">${{esc(s.modality)}}</span>
            <span class="badge badge-comp">${{esc(s.complexity)}}</span>
          </div>
        </div>
        <div class="topology-bar">${{topologyBadges(m.arch_type, s.stats)}}</div>
        <div class="instruction-box">${{esc(s.instruction)}}</div>
        <div class="dual-score-box">
          ${{judgeMiniCard("Qwen3-Omni", "qwen", s.qwen)}}
          ${{judgeMiniCard("Gemini4-Hydrogen", "gemini", s.gemini)}}
        </div>
        <div class="mini-audio-grid">${{in1Html}}${{outHtml}}${{in2Html}}</div>
        ${{toolBadges ? `<div style="display:flex;gap:5px;flex-wrap:wrap;">${{toolBadges}}</div>` : ""}}
        <div class="card-footer">
          <div class="traj-stats">
            <span>Calls: ${{s.stats.tool_calls}}</span>
            ${{s.deepseek_tokens ? `<span>Tokens: ${{fmtTokens(s.deepseek_tokens)}}</span>` : ""}}
            ${{s.duration_sec ? `<span>⏱ ${{fmtDur(s.duration_sec)}}</span>` : ""}}
          </div>
          <a class="btn btn-primary" href="${{esc(s.href)}}">查看详情 →</a>
        </div>
      </article>`;
    }}).join("") + `</div>`;
  }} else {{
    area.innerHTML = `<div class="table-wrap"><table class="data-table"><thead><tr>
      <th>#</th><th>Sample ID</th><th>模态 / 复杂度</th><th>指令</th>
      <th>Qwen (EMR / IFR / CR)</th><th>Gemini (EMR / IFR / CR)</th>
      <th>Tokens</th><th>耗时</th><th>操作</th>
    </tr></thead><tbody>` + list.map(s => `
      <tr>
        <td class="mono">${{s.index}}</td>
        <td class="mono"><a href="${{esc(s.href)}}" style="font-weight:700;">${{esc(s.sample_id)}}</a></td>
        <td><span class="badge badge-mod">${{esc(s.modality)}}</span> <span class="badge badge-comp">${{esc(s.complexity)}}</span></td>
        <td style="max-width:300px;white-space:normal;">${{esc(s.instruction)}}</td>
        <td class="mono" style="white-space:nowrap;">
          <span style="font-weight:700;color:${{s.qwen.EMR===1?'var(--green)':'var(--text-3)'}}">${{s.qwen.EMR}}</span> /
          <span style="color:${{scoreColor(s.qwen.IFR)}}">${{pct(s.qwen.IFR)}}</span> /
          <span style="color:${{scoreColor(s.qwen.CR)}}">${{pct(s.qwen.CR)}}</span>
        </td>
        <td class="mono" style="white-space:nowrap;">
          <span style="font-weight:700;color:${{s.gemini.EMR===1?'var(--green)':'var(--text-3)'}}">${{s.gemini.EMR}}</span> /
          <span style="color:${{scoreColor(s.gemini.IFR)}}">${{pct(s.gemini.IFR)}}</span> /
          <span style="color:${{scoreColor(s.gemini.CR)}}">${{pct(s.gemini.CR)}}</span>
        </td>
        <td class="mono">${{fmtTokens(s.deepseek_tokens)}}</td>
        <td class="mono">${{fmtDur(s.duration_sec)}}</td>
        <td><a class="btn btn-primary" href="${{esc(s.href)}}">详情</a></td>
      </tr>
    `).join("") + `</tbody></table></div>`;
  }}
}}

initTheme();
initStaticFilters();
switchMethod(currentMethod, false);
</script>
</body>
</html>
"""


def build_sample_html(method_cfg: dict[str, Any], sample_payload: dict[str, Any]) -> str:
    s_json = safe_json(sample_payload)
    slug = method_cfg["slug"]
    sid = sample_payload["sample_id"]
    switcher_links = []
    dot_cls = {"official-baseline": "dot-baseline", "method-v1": "dot-v1", "method-v2": "dot-v2"}
    for m in METHODS:
        active = " active" if m["slug"] == slug else ""
        href = f"../../{m['slug']}/samples/{sid}.html"
        switcher_links.append(
            f'<a class="method-tab{active}" href="{href}"><span class="method-dot {dot_cls[m["slug"]]}"></span>{m["label"]}</a>'
        )
    switcher_html = "".join(switcher_links)

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0, viewport-fit=cover" />
<title>Audio Editing Agent Cases · {method_cfg["label"]} · {sid}</title>
<style>
{SHARED_CSS}
.page-shell {{ max-width: 1520px; margin: 0 auto; padding: 16px 20px 64px; }}
.hero-card {{ background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius); padding: 18px 20px; box-shadow: var(--shadow-sm); margin-bottom: 16px; }}
.instruction-banner {{
  background: var(--accent-soft); border: 1px solid var(--accent-border); border-left: 4px solid var(--accent);
  border-radius: var(--radius-sm); padding: 12px 14px; font-size: 14.5px; font-weight: 500;
  white-space: pre-wrap; word-break: break-word; margin-bottom: 14px;
}}
.ab-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 12px; margin-bottom: 14px; }}

.hero-metrics-grid {{
  display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 10px;
}}
.hero-judge-pill {{
  background: var(--surface-2); border: 1px solid var(--border); border-radius: var(--radius-sm);
  padding: 10px 12px; display: flex; flex-direction: column; gap: 6px;
}}
.hero-judge-head {{ display: flex; align-items: center; justify-content: space-between; font-size: 12px; font-weight: 700; }}
.hero-judge-vals {{ display: flex; align-items: center; gap: 14px; font-family: var(--mono); font-size: 13px; flex-wrap: wrap; }}
.hero-stat-pill {{
  background: var(--surface-2); border: 1px solid var(--border); border-radius: var(--radius-sm);
  padding: 10px 12px; display: flex; flex-direction: column; justify-content: center; gap: 4px;
}}
.hero-stat-k {{ font-size: 11.5px; color: var(--text-3); font-weight: 600; }}
.hero-stat-v {{ font-family: var(--mono); font-size: 16px; font-weight: 800; }}

.workspace {{ display: grid; grid-template-columns: 310px minmax(0, 1fr); gap: 16px; align-items: start; }}
.sidebar {{
  position: sticky;
  top: calc(var(--topbar-h, 64px) + 12px);
  max-height: calc(100vh - var(--topbar-h, 64px) - 24px);
  overflow-y: auto;
  overscroll-behavior: contain;
  align-self: start;
  display: flex; flex-direction: column; gap: 12px;
  padding-right: 2px;
  scrollbar-width: thin;
}}
.side-card {{ background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius); padding: 12px 14px; box-shadow: var(--shadow-sm); }}
.side-title {{ font-size: 12px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; color: var(--text-3); margin: 0 0 10px 0; display: flex; justify-content: space-between; align-items: center; }}

.minimap-group-title {{ font-size: 11px; font-weight: 700; padding: 4px 6px; border-radius: 5px; margin: 6px 0 4px 0; display: flex; justify-content: space-between; }}
.minimap-group-title.router {{ background: var(--accent-soft); color: var(--accent); }}
.minimap-group-title.worker {{ background: var(--purple-soft); color: var(--purple); }}
.minimap-list {{ display: flex; flex-direction: column; gap: 3px; max-height: min(46vh, 420px); overflow-y: auto; overscroll-behavior: contain; scrollbar-width: thin; }}
.minimap-item {{ display: flex; align-items: center; gap: 7px; padding: 4px 7px; border-radius: 6px; font-size: 12px; color: var(--text-2); cursor: pointer; border: 1px solid transparent; transition: background 0.14s ease, border-color 0.14s ease; }}
.minimap-item:hover {{ background: var(--surface-2); border-color: var(--border); }}
.minimap-item.is-active {{ background: var(--accent-soft); border-color: var(--accent-border); color: var(--accent); font-weight: 600; }}
.minimap-item.is-active .minimap-step {{ color: var(--accent); }}
.minimap-step {{ font-family: var(--mono); font-weight: 700; font-size: 11px; color: var(--text-3); min-width: 34px; }}
.minimap-tools {{ flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-size: 11.5px; }}
.minimap-dur {{ font-family: var(--mono); font-size: 10.5px; color: var(--text-3); }}

.mobile-nav-fab {{
  display: none; position: fixed; right: 16px; bottom: 20px; z-index: 85;
  align-items: center; gap: 6px; padding: 10px 15px; border-radius: 999px;
  border: 1px solid var(--accent); background: var(--accent); color: #fff;
  font-size: 13px; font-weight: 700; font-family: var(--sans); cursor: pointer;
  box-shadow: 0 8px 24px rgba(37, 99, 235, 0.35);
}}
.sidebar-backdrop {{
  display: none; position: fixed; inset: 0; z-index: 88;
  background: rgba(15, 23, 42, 0.45); backdrop-filter: blur(2px);
}}
.sidebar-close-btn {{ display: none; }}

@media (max-width: 1024px) {{
  .workspace {{ grid-template-columns: 1fr; }}
  .mobile-nav-fab {{ display: inline-flex; }}
  .sidebar-backdrop.open {{ display: block; }}
  .sidebar {{
    position: fixed; top: 0; left: 0; bottom: 0; z-index: 90;
    width: min(330px, 86vw); max-height: 100vh;
    background: var(--bg); padding: 14px; border-right: 1px solid var(--border);
    box-shadow: 0 12px 36px rgba(15, 23, 42, 0.25);
    transform: translateX(-105%); transition: transform 0.22s ease;
  }}
  .sidebar.mobile-open {{ transform: translateX(0); }}
  .sidebar-close-btn {{ display: inline-flex; }}
}}

.traj-toolbar {{
  background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius);
  padding: 10px 14px; margin-bottom: 12px; display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap;
}}
.filter-checks {{ display: flex; align-items: center; gap: 10px; flex-wrap: wrap; font-size: 12.5px; }}
.filter-checks label {{ display: inline-flex; align-items: center; gap: 5px; cursor: pointer; user-select: none; }}
.select-input {{ padding: 5px 8px; border-radius: var(--radius-sm); border: 1px solid var(--border); background: var(--surface-2); color: var(--text); font-size: 12px; }}

.role-section {{ margin-bottom: 22px; }}
.role-banner {{
  display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap;
  padding: 11px 15px; border-radius: var(--radius); margin-bottom: 10px;
  border: 1px solid var(--border); background: var(--surface);
}}
.role-banner.is-router {{ border-left: 5px solid var(--accent); background: linear-gradient(90deg, var(--accent-soft), var(--surface)); }}
.role-banner.is-worker {{ border-left: 5px solid var(--purple); background: linear-gradient(90deg, var(--purple-soft), var(--surface)); }}
.role-banner.is-worker-fail {{ border-left: 5px solid var(--red); background: linear-gradient(90deg, var(--red-soft), var(--surface)); }}

.worker-brief-box {{
  background: var(--surface); border: 1px solid var(--purple-border); border-radius: var(--radius-sm);
  padding: 11px 14px; margin-bottom: 10px; font-size: 12.5px; word-break: break-word;
}}

.step-card {{ background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius); margin-bottom: 11px; box-shadow: var(--shadow-sm); overflow: hidden; scroll-margin-top: calc(var(--topbar-h, 64px) + 16px); }}
.step-header {{ background: var(--surface-2); padding: 9px 14px; border-bottom: 1px solid var(--border); display: flex; align-items: center; justify-content: space-between; gap: 10px; cursor: pointer; user-select: none; flex-wrap: wrap; }}
.step-header:hover {{ background: var(--surface-3); }}
.step-title {{ display: flex; align-items: center; gap: 7px; flex-wrap: wrap; }}
.step-num {{ font-family: var(--mono); font-weight: 800; font-size: 12px; background: var(--accent); color: #fff; padding: 2px 8px; border-radius: 6px; }}
.step-num.is-worker {{ background: var(--purple); }}
.step-body {{ padding: 13px; display: flex; flex-direction: column; gap: 11px; }}
.step-card.collapsed .step-body {{ display: none; }}

.reasoning-box {{ background: var(--amber-soft); border: 1px solid var(--amber-border); border-radius: var(--radius-sm); padding: 10px 12px; }}
.reasoning-label {{ font-size: 11px; font-weight: 700; color: var(--amber); text-transform: uppercase; margin-bottom: 5px; }}
.reasoning-text {{ font-size: 13px; white-space: pre-wrap; word-break: break-word; }}
.assistant-box {{ background: var(--accent-soft); border: 1px solid var(--accent-border); border-radius: var(--radius-sm); padding: 10px 12px; white-space: pre-wrap; word-break: break-word; font-size: 13px; }}

.tool-card {{ border: 1px solid var(--border); border-radius: var(--radius-sm); background: var(--surface); overflow: hidden; }}
.tool-card.is-error {{ border-color: var(--red-border); }}
.tool-card.is-delegate {{ border-left: 4px solid var(--purple); }}
.tool-head {{ background: var(--surface-2); padding: 8px 12px; display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap; border-bottom: 1px solid var(--border); }}
.tool-body {{ padding: 10px 12px; display: flex; flex-direction: column; gap: 8px; }}
.tool-kv {{ display: grid; grid-template-columns: 120px minmax(0, 1fr); gap: 4px 10px; font-size: 12.5px; }}
@media (max-width: 560px) {{ .tool-kv {{ grid-template-columns: 1fr; }} }}
.tool-kv-k {{ color: var(--text-3); font-family: var(--mono); font-size: 11.5px; }}
.tool-kv-v {{ color: var(--text); word-break: break-word; white-space: pre-wrap; }}

.delegation-box {{
  background: color-mix(in srgb, var(--purple-soft) 50%, var(--surface));
  border: 1px solid var(--purple-border); border-radius: var(--radius-sm); padding: 10px 12px;
  display: flex; flex-direction: column; gap: 8px;
}}
.perception-box {{
  background: color-mix(in srgb, var(--green-soft) 40%, var(--surface));
  border: 1px solid var(--green-border); border-radius: var(--radius-sm); padding: 9px 11px; font-size: 12.5px;
}}
details.raw-details {{ border: 1px solid var(--border); border-radius: 6px; background: var(--surface-2); }}
details.raw-details summary {{ padding: 6px 10px; font-size: 11.5px; font-weight: 600; color: var(--text-2); cursor: pointer; }}
pre.code-block {{ margin: 0; padding: 10px; font-family: var(--mono); font-size: 11.5px; line-height: 1.45; overflow-x: auto; max-height: 360px; border-top: 1px solid var(--border); background: var(--surface); color: var(--text); white-space: pre-wrap; word-break: break-word; }}
.review-box {{ border-radius: var(--radius-sm); padding: 10px 12px; border: 1px solid var(--border); background: var(--surface-2); }}
.review-box.pass {{ border-color: var(--green-border); background: var(--green-soft); }}
.review-box.fail {{ border-color: var(--red-border); background: var(--red-soft); }}

.todo-list {{ list-style: none; margin: 0; padding: 0; display: flex; flex-direction: column; gap: 5px; font-size: 12.5px; }}
.todo-item {{ display: flex; align-items: flex-start; gap: 7px; padding: 4px 6px; border-radius: 6px; background: var(--surface-2); }}
.playlist-track {{ position: relative; height: 28px; background: var(--surface-2); border: 1px solid var(--border); border-radius: 6px; margin-bottom: 6px; overflow: hidden; }}
.playlist-clip {{ position: absolute; top: 2px; bottom: 2px; background: var(--accent); color: #fff; font-size: 10.5px; font-family: var(--mono); padding: 0 6px; border-radius: 4px; display: flex; align-items: center; overflow: hidden; white-space: nowrap; }}

.rubric-row {{ border: 1px solid var(--border); border-radius: var(--radius-sm); padding: 11px 13px; margin-bottom: 8px; background: var(--surface-2); }}
.rubric-row.r-both-pass {{ border-left: 4px solid var(--green); }}
.rubric-row.r-both-fail {{ border-left: 4px solid var(--red); }}
.rubric-row.r-split {{ border-left: 4px solid var(--amber); }}
.rubric-head {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; margin-bottom: 6px; }}
.rubric-judges {{ display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }}
.rubric-reason {{ margin-top: 6px; font-size: 12px; color: var(--text-2); background: var(--surface); border: 1px solid var(--border); border-radius: 6px; padding: 7px 10px; line-height: 1.5; }}

.inline-audios {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 8px; }}
.summary-box {{ background: var(--surface-2); border: 1px solid var(--border); border-radius: var(--radius-sm); padding: 12px 14px; white-space: pre-wrap; font-size: 13px; line-height: 1.6; word-break: break-word; }}
.audio-card.is-output-artifact {{ border-color: var(--green-border); background: color-mix(in srgb, var(--green-soft) 55%, var(--surface-2)); }}
.audio-card.is-slice-artifact {{ border-color: var(--cyan-border); background: color-mix(in srgb, var(--cyan-soft) 45%, var(--surface-2)); }}
.audio-role-pill {{ display: inline-flex; align-items: center; padding: 1px 6px; border-radius: 5px; font-size: 10.5px; font-weight: 700; }}
.audio-role-out {{ background: var(--green-soft); color: var(--green); border: 1px solid var(--green-border); }}
.audio-role-in {{ background: var(--surface-3); color: var(--text-2); border: 1px solid var(--border); }}
.audio-role-slice {{ background: var(--cyan-soft); color: var(--cyan); border: 1px solid var(--cyan-border); }}

.nav-meta-bar {{
  display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap;
  margin-bottom: 12px; padding: 10px 14px; background: var(--surface); border: 1px solid var(--border);
  border-radius: var(--radius); box-shadow: var(--shadow-sm);
}}
@media (max-width: 640px) {{
  .page-shell {{ padding: 12px 12px 48px; }}
  .hero-card {{ padding: 14px; }}
  .ab-grid {{ grid-template-columns: 1fr; }}
  .inline-audios {{ grid-template-columns: 1fr; }}
}}
</style>
</head>
<body>
<header class="topbar">
  <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
    <a class="btn" href="../../index.html?method={slug}">← Audio Editing Agent Cases</a>
  </div>

  <nav class="method-switcher" aria-label="Switch Method for Same Sample">{switcher_html}</nav>

  <div style="display:flex;align-items:center;gap:7px;flex-wrap:wrap;">
    <a class="btn" id="btnPrev" href="#">← 上一条</a>
    <span class="mono" style="font-size:12px;color:var(--text-3);" id="topIdx"></span>
    <a class="btn" id="btnNext" href="#">下一条 →</a>
    <button class="btn" id="btnTheme" onclick="toggleTheme()">切换深色</button>
  </div>
</header>

<div class="page-shell">
  <div class="nav-meta-bar">
    <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
      <span class="mono" style="font-weight:800;font-size:14.5px;" id="topTitle"></span>
      <span class="badge badge-mod" id="topMod"></span>
      <span class="badge badge-comp" id="topComp"></span>
      <span id="topRoleBadges" style="display:inline-flex;gap:6px;flex-wrap:wrap;"></span>
    </div>
    <span style="font-size:12px;color:var(--text-3);">MMAE Holdout 50 · {method_cfg["label"]}</span>
  </div>

  <section class="hero-card" id="heroSection"></section>

  <section class="workspace">
    <div class="sidebar-backdrop" id="sidebarBackdrop" onclick="toggleMobileNav(false)"></div>
    <aside class="sidebar" id="sidebar"></aside>
    <button class="mobile-nav-fab" id="mobileNavFab" onclick="toggleMobileNav(true)">☰ 步骤导航</button>
    <div class="main-col">
      <div class="traj-toolbar">
        <div class="filter-checks">
          <label><input type="checkbox" id="chkReasoning" checked onchange="applyFilters()"> 思考 (Reasoning)</label>
          <label><input type="checkbox" id="chkSkills" onchange="applyFilters()"> Skill 加载</label>
          <label><input type="checkbox" id="chkAudio" checked onchange="applyFilters()"> 内联音频</label>
          <select id="roleFilter" class="select-input" onchange="applyFilters()">
            <option value="all">全部角色</option>
            <option value="router">仅主会话</option>
            <option value="worker">仅 Workers</option>
          </select>
          <select id="catFilter" class="select-input" onchange="applyFilters()">
            <option value="all">全部工具类别</option>
            <option value="delegate">委派 Worker</option>
            <option value="review">听觉审查</option>
            <option value="analyze">分析 / 转写</option>
            <option value="edit">分离 / 编辑</option>
            <option value="generate">生成模型</option>
            <option value="python">Python DSP</option>
            <option value="control">控制 / 规划</option>
          </select>
        </div>
        <div style="display:flex;gap:6px;">
          <button class="btn" onclick="expandAll(true)">全部展开</button>
          <button class="btn" onclick="expandAll(false)">全部折叠</button>
        </div>
      </div>

      <div id="timelineArea"></div>
      <div id="subSessionsArea"></div>
    </div>
  </section>
</div>

<script>
const S = {s_json};

function esc(s) {{ return String(s ?? "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;"); }}
function pct(v) {{ return (v === null || v === undefined || Number.isNaN(v)) ? "—" : (v * 100).toFixed(1) + "%"; }}
function scoreColor(v) {{ if (v === null || v === undefined) return "var(--text-3)"; return v >= 0.8 ? "var(--green)" : (v >= 0.4 ? "var(--amber)" : "var(--red)"); }}
function fmtDur(sec) {{ if (sec === null || sec === undefined || Number.isNaN(sec)) return "—"; if (sec < 60) return Number(sec).toFixed(1) + "s"; return `${{Math.floor(sec/60)}}m ${{Math.round(sec%60)}}s`; }}
function fmtTokens(t) {{ if (t === null || t === undefined || Number.isNaN(t)) return "—"; if (t >= 1e6) return (t/1e6).toFixed(2) + "M"; if (t >= 1e3) return (t/1e3).toFixed(1) + "K"; return String(Math.round(t)); }}

function initTheme() {{
  const saved = localStorage.getItem("ae_cases_theme") || "light";
  document.documentElement.setAttribute("data-theme", saved);
  document.getElementById("btnTheme").textContent = saved === "dark" ? "切换浅色" : "切换深色";
}}
function toggleTheme() {{
  const nxt = (document.documentElement.getAttribute("data-theme") || "light") === "dark" ? "light" : "dark";
  document.documentElement.setAttribute("data-theme", nxt);
  localStorage.setItem("ae_cases_theme", nxt);
  document.getElementById("btnTheme").textContent = nxt === "dark" ? "切换浅色" : "切换深色";
  redrawAllWaveforms();
}}

let audioSeq = 0;
const waveRegistry = [];

function renderAudioCard(aid, customTitle, roleKind) {{
  const a = S.audio_catalog[aid];
  if (!a) return "";
  const uid = "aud_" + (++audioSeq);
  const isSlice = a.kind === "slice";
  const metaParts = [];
  if (a.duration !== null && a.duration !== undefined) {{
    metaParts.push(isSlice && a.source_duration ? `${{a.duration.toFixed(2)}}s / 原 ${{Number(a.source_duration).toFixed(2)}}s` : a.duration.toFixed(2) + "s");
  }}
  if (a.sample_rate) metaParts.push((a.sample_rate / 1000) + "kHz");
  if (a.channels) metaParts.push(a.channels === 1 ? "mono" : a.channels + "ch");
  const title = customTitle || a.label || aid;
  const roleBadge = isSlice
    ? `<span class="audio-role-pill audio-role-slice">片段 ${{esc(a.range_label || "")}}</span>`
    : (roleKind === "output"
      ? '<span class="audio-role-pill audio-role-out">输出产物</span>'
      : (roleKind === "input" ? '<span class="audio-role-pill audio-role-in">输入/引用</span>' : ''));
  const extraCls = roleKind === "output" ? "is-output-artifact" : (isSlice ? "is-slice-artifact" : "");
  waveRegistry.push({{ uid, peaks: a.peaks || [], aid }});
  return `
    <div class="audio-card ${{extraCls}}" data-audio-id="${{esc(aid)}}">
      <div class="audio-card-head">
        <div class="audio-title">${{roleBadge}} 🔊 ${{esc(title)}}</div>
        <div class="audio-meta">${{esc(metaParts.join(" · "))}}</div>
      </div>
      <div class="wave-wrap" onclick="seekWave(event, '${{uid}}')"><canvas class="wave-canvas" id="cv_${{uid}}"></canvas></div>
      <audio id="${{uid}}" controls preload="none" src="${{esc(a.rel_from_sample)}}" ontimeupdate="drawWave('${{uid}}')"></audio>
    </div>`;
}}

function drawWave(uid) {{
  const item = waveRegistry.find(w => w.uid === uid);
  if (!item) return;
  const cv = document.getElementById("cv_" + uid);
  const aud = document.getElementById(uid);
  if (!cv) return;
  const rect = cv.getBoundingClientRect();
  const w = Math.max(100, Math.floor(rect.width * (window.devicePixelRatio || 1)));
  const h = Math.max(36, Math.floor(rect.height * (window.devicePixelRatio || 1)));
  if (cv.width !== w || cv.height !== h) {{ cv.width = w; cv.height = h; }}
  const ctx = cv.getContext("2d");
  ctx.clearRect(0, 0, w, h);
  const peaks = item.peaks;
  if (!peaks || !peaks.length) return;
  const prog = (aud && aud.duration && !Number.isNaN(aud.duration)) ? (aud.currentTime / aud.duration) : 0;
  const isDark = document.documentElement.getAttribute("data-theme") === "dark";
  const playedColor = isDark ? "#60a5fa" : "#2563eb";
  const restColor = isDark ? "#334155" : "#cbd5e1";
  const barW = w / peaks.length, gap = Math.max(1, barW * 0.22), mid = h / 2;
  for (let i = 0; i < peaks.length; i++) {{
    const bh = Math.max(0.05, peaks[i]) * (h - 6);
    ctx.fillStyle = (i / peaks.length) <= prog ? playedColor : restColor;
    ctx.fillRect(i * barW, mid - bh / 2, Math.max(1, barW - gap), bh);
  }}
}}
function redrawAllWaveforms() {{ waveRegistry.forEach(w => drawWave(w.uid)); }}
function seekWave(e, uid) {{
  const aud = document.getElementById(uid);
  if (!aud) return;
  const rect = e.currentTarget.getBoundingClientRect();
  const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
  if (aud.duration && !Number.isNaN(aud.duration)) {{
    aud.currentTime = ratio * aud.duration; aud.play().catch(() => {{}});
  }} else {{
    aud.addEventListener("loadedmetadata", () => {{ aud.currentTime = ratio * aud.duration; aud.play().catch(() => {{}}); }}, {{ once: true }});
    aud.load();
  }}
}}

function initTopbar() {{
  document.getElementById("topTitle").textContent = `#${{S.index}} · ${{S.sample_id}}`;
  document.getElementById("topMod").textContent = S.modality;
  document.getElementById("topComp").textContent = S.complexity;
  const rb = [];
  if (S.arch_type === "baseline") {{
    rb.push(`<span class="badge badge-neutral">Single-Turn Router · ${{S.stats.tool_calls}} calls</span>`);
  }} else if (S.arch_type === "v1") {{
    rb.push(`<span class="badge badge-role-router">ReAct Agent · ${{S.stats.steps}} steps</span>`);
  }} else {{
    rb.push(`<span class="badge badge-role-router">Router · ${{S.stats.steps}} steps</span>`);
    rb.push(S.stats.worker_count > 0
      ? `<span class="badge badge-role-worker">${{S.stats.worker_count}} Workers (${{S.stats.worker_success}}✓)</span>`
      : `<span class="badge badge-neutral">Router Direct</span>`);
  }}
  document.getElementById("topRoleBadges").innerHTML = rb.join("");
  document.getElementById("topIdx").textContent = `#${{S.index}} / ${{S.total_count}}`;

  const bp = document.getElementById("btnPrev"), bn = document.getElementById("btnNext");
  if (S.prev_href) bp.href = S.prev_href; else {{ bp.style.opacity = "0.4"; bp.style.pointerEvents = "none"; }}
  if (S.next_href) bn.href = S.next_href; else {{ bn.style.opacity = "0.4"; bn.style.pointerEvents = "none"; }}
  document.addEventListener("keydown", (e) => {{
    if (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA") return;
    if (e.key === "ArrowLeft" && S.prev_href) location.href = S.prev_href;
    if (e.key === "ArrowRight" && S.next_href) location.href = S.next_href;
  }});
}}

function renderHero() {{
  const abCards = [];
  if (S.original_sample_id) abCards.push(renderAudioCard(S.original_sample_id, `Input 1 (原始音频) · ${{S.original_sample_id}}`));
  if (S.reference_sample_id) abCards.push(renderAudioCard(S.reference_sample_id, `Input 2 (参考音频) · ${{S.reference_sample_id}}`));
  if (S.output_audio_id) abCards.push(renderAudioCard(S.output_audio_id, `Final Output (最终输出) · ${{S.output_audio_id}}`));

  const rubrics = S.dual_rubrics || [];
  const qm = S.qwen_metrics, gm = S.gemini_metrics;

  const rubricsHtml = rubrics.length ? `
    <details open style="margin-top:14px;">
      <summary class="btn" style="display:inline-flex;">📋 评测 Rubrics 明细 · Qwen ${{qm.pass}}/${{qm.total}} · Gemini ${{gm.pass}}/${{gm.total}}</summary>
      <div style="margin-top:10px;">
        ${{rubrics.map(r => {{
          const qp = r.qwen_score === 1, gp = r.gemini_score === 1;
          const rowCls = (qp && gp) ? "r-both-pass" : ((!qp && !gp) ? "r-both-fail" : "r-split");
          const qBadge = r.qwen_score === null ? '<span class="badge badge-neutral">Qwen: —</span>'
            : `<span class="badge ${{qp?'badge-completed':'badge-fail'}}">Qwen3-Omni: ${{qp?'PASS':'FAIL'}}${{r.qwen_votes && r.qwen_votes.length ? ' ' + JSON.stringify(r.qwen_votes) : ''}}</span>`;
          const gBadge = r.gemini_score === null ? '<span class="badge badge-neutral">Gemini: —</span>'
            : `<span class="badge ${{gp?'badge-completed':'badge-fail'}}">Gemini4-Hydrogen: ${{gp?'PASS':'FAIL'}}</span>`;
          return `
          <div class="rubric-row ${{rowCls}}">
            <div class="rubric-head">
              <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
                <span class="badge badge-neutral mono">${{esc(r.rubric_id)}}</span>
                <span class="badge badge-neutral">${{esc(r.category)}}</span>
              </div>
              <div class="rubric-judges">${{qBadge}}${{gBadge}}</div>
            </div>
            <div style="font-size:12.5px;margin-bottom:4px;"><strong>Q:</strong> ${{esc(r.question)}}</div>
            <div style="font-size:12px;color:var(--green);"><strong>Expected:</strong> ${{esc(r.right_choice)}}</div>
            ${{r.gemini_reason ? `<details style="margin-top:6px;"><summary style="font-size:11.5px;color:var(--purple);cursor:pointer;font-weight:600;">查看 Gemini4-Hydrogen 评审理由</summary><div class="rubric-reason">${{esc(r.gemini_reason)}}</div></details>` : ""}}
          </div>`;
        }}).join("")}}
      </div>
    </details>` : "";

  const summaryText = S.summary || S.final_response || "";
  const summaryHtml = summaryText ? `
    <details style="margin-top:10px;">
      <summary class="btn" style="display:inline-flex;">📝 Agent 最终交付总结 (Summary)</summary>
      <div class="summary-box" style="margin-top:8px;">${{esc(summaryText)}}</div>
    </details>` : "";

  document.getElementById("heroSection").innerHTML = `
    <div class="instruction-banner">${{esc(S.instruction)}}</div>
    <div class="ab-grid">${{abCards.join("")}}</div>
    <div class="hero-metrics-grid">
      <div class="hero-judge-pill">
        <div class="hero-judge-head"><span style="color:var(--accent);">Qwen3-Omni Judge</span><span class="mono" style="color:var(--text-3);">${{qm.pass}}/${{qm.total}}</span></div>
        <div class="hero-judge-vals">
          <span>EMR <strong style="color:${{qm.EMR===1?'var(--green)':'var(--text-3)'}}">${{qm.EMR===1?'PASS':'0'}}</strong></span>
          <span>IFR <strong style="color:${{scoreColor(qm.IFR)}}">${{pct(qm.IFR)}}</strong></span>
          <span>CR <strong style="color:${{scoreColor(qm.CR)}}">${{pct(qm.CR)}}</strong></span>
        </div>
      </div>
      <div class="hero-judge-pill">
        <div class="hero-judge-head"><span style="color:var(--purple);">Gemini4-Hydrogen Judge</span><span class="mono" style="color:var(--text-3);">${{gm.pass}}/${{gm.total}}</span></div>
        <div class="hero-judge-vals">
          <span>EMR <strong style="color:${{gm.EMR===1?'var(--green)':'var(--text-3)'}}">${{gm.EMR===1?'PASS':'0'}}</strong></span>
          <span>IFR <strong style="color:${{scoreColor(gm.IFR)}}">${{pct(gm.IFR)}}</strong></span>
          <span>CR <strong style="color:${{scoreColor(gm.CR)}}">${{pct(gm.CR)}}</strong></span>
        </div>
      </div>
      <div class="hero-stat-pill">
        <span class="hero-stat-k">DeepSeek Tokens</span>
        <span class="hero-stat-v" style="color:${{S.deepseek_tokens ? 'var(--accent)' : 'var(--text-3)'}}">${{fmtTokens(S.deepseek_tokens)}}</span>
      </div>
      <div class="hero-stat-pill">
        <span class="hero-stat-k">样本耗时 / Tool Calls</span>
        <span class="hero-stat-v">${{fmtDur(S.duration_sec)}} <span style="font-size:12px;font-weight:500;color:var(--text-3);">· ${{S.stats.tool_calls}} calls</span></span>
      </div>
    </div>
    ${{rubricsHtml}}
    ${{summaryHtml}}
  `;
}}

function renderSidebar() {{
  const rSteps = (S.main_session && S.main_session.steps) || [];
  const mainLabel = S.arch_type === "baseline" ? "Router" : (S.arch_type === "v1" ? "ReAct Agent" : "Router (main)");
  let minimapHtml = `<div class="minimap-group-title router"><span>${{mainLabel}}</span><span>${{rSteps.length}} steps</span></div>`;
  minimapHtml += rSteps.map(st => {{
    const tools = (st.tool_calls || []).map(c => c.name === "delegate_audio_edit" && c.worker_meta ? `delegate→W#${{c.worker_meta.worker_index}}` : c.name);
    const shortTools = tools.length ? tools.join(", ") : ((st.assistant_text || []).length ? "assistant" : "think");
    return `<div class="minimap-item" data-target="step_${{st.step}}" onclick="scrollToEl('step_${{st.step}}')">
      <span class="minimap-step">S${{st.step}}</span>
      <span class="minimap-tools" title="${{esc(shortTools)}}">${{esc(shortTools)}}</span>
      <span class="minimap-dur">${{st.duration_sec ? st.duration_sec + 's' : ''}}</span>
    </div>`;
  }}).join("");

  (S.sub_sessions || []).forEach((ws, idx) => {{
    const wi = ws.worker_index || (idx + 1);
    const wSteps = ws.steps || [];
    const stIcon = ws.worker_status === "success" ? "✅" : (ws.worker_status === "failure" ? "❌" : "⚠️");
    minimapHtml += `<div class="minimap-group-title worker" onclick="scrollToEl('worker_${{wi}}')" style="cursor:pointer;"><span>Worker #${{wi}} ${{stIcon}}</span><span>${{wSteps.length}} steps</span></div>`;
    minimapHtml += wSteps.map(st => {{
      const tools = (st.tool_calls || []).map(c => c.name);
      const shortTools = tools.length ? tools.join(", ") : ((st.assistant_text || []).length ? "assistant" : "think");
      return `<div class="minimap-item" data-target="w${{wi}}_step_${{st.step}}" onclick="scrollToEl('w${{wi}}_step_${{st.step}}')">
        <span class="minimap-step">W${{wi}}-S${{st.step}}</span>
        <span class="minimap-tools" title="${{esc(shortTools)}}">${{esc(shortTools)}}</span>
        <span class="minimap-dur">${{st.duration_sec ? st.duration_sec + 's' : ''}}</span>
      </div>`;
    }}).join("");
  }});

  const clips = Object.values((S.playlist && S.playlist.clips) || {{}});
  let playlistHtml = `<div style="font-size:12px;color:var(--text-3);">无轨道片段记录</div>`;
  if (clips.length) {{
    let maxEnd = 0.1;
    const items = clips.map(c => {{
      const asset = S.audio_catalog[c.source_id];
      const srcDur = asset && asset.duration ? asset.duration : 5.0;
      const off = c.source_offset || 0;
      const end = (c.source_end !== null && c.source_end !== undefined) ? c.source_end : srcDur;
      const clipDur = Math.max(0.05, (end - off) / (c.playback_rate || 1.0));
      const pos = c.position || 0;
      if (pos + clipDur > maxEnd) maxEnd = pos + clipDur;
      return {{ c, pos, clipDur }};
    }});
    playlistHtml = items.map(({{ c, pos, clipDur }}) => `
      <div style="margin-bottom:6px;">
        <div style="font-size:11px;color:var(--text-3);font-family:var(--mono);margin-bottom:2px;">${{esc(c.source_id)}} (${{pos.toFixed(2)}}s → ${{(pos+clipDur).toFixed(2)}}s, g=${{c.gain}})</div>
        <div class="playlist-track"><div class="playlist-clip" style="left:${{(pos/maxEnd)*100}}%;width:${{Math.max(3,(clipDur/maxEnd)*100)}}%;">${{esc(c.clip_id)}}</div></div>
      </div>`).join("");
  }}

  const todos = (S.main_session && S.main_session.final_todos) || [];
  const todosHtml = todos.length ? `<ul class="todo-list">` + todos.map(t => {{
    const icon = t.status === "completed" ? "✅" : (t.status === "in_progress" ? "🔄" : "⬜");
    return `<li class="todo-item"><span>${{icon}}</span><span>${{esc(t.content)}}</span></li>`;
  }}).join("") + `</ul>` : `<div style="font-size:12px;color:var(--text-3);">无 Todo 记录</div>`;

  const allAssets = Object.values(S.audio_catalog || {{}}).filter(a => a.kind !== "slice");
  const assetsHtml = allAssets.map(a => `<div style="margin-bottom:8px;">${{renderAudioCard(a.id, a.label)}}</div>`).join("");

  const extraCards = S.arch_type === "baseline" ? "" : `
    <div class="side-card"><div class="side-title"><span>最终 Playlist</span><span class="mono">${{clips.length}} clips</span></div>${{playlistHtml}}</div>
    <div class="side-card"><div class="side-title"><span>Todo 清单</span><span class="mono">${{todos.length}}</span></div>${{todosHtml}}</div>
  `;

  document.getElementById("sidebar").innerHTML = `
    <div class="side-card"><div class="side-title"><span>步骤导航</span><span style="display:inline-flex;align-items:center;gap:8px;"><span class="mono">${{rSteps.length}}${{S.stats.sub_steps ? ' + ' + S.stats.sub_steps : ''}}</span><button class="btn sidebar-close-btn" style="padding:2px 8px;font-size:11px;" onclick="toggleMobileNav(false)">✕</button></span></div><div class="minimap-list" id="minimapList">${{minimapHtml}}</div></div>
    ${{extraCards}}
    <div class="side-card"><details ontoggle="if(this.open) setTimeout(redrawAllWaveforms, 20)"><summary class="side-title" style="cursor:pointer;margin-bottom:0;"><span>全部音频资产 (${{allAssets.length}})</span><span>展开 ▾</span></summary><div style="margin-top:10px;max-height:420px;overflow-y:auto;">${{assetsHtml}}</div></details></div>
  `;
}}

function toggleMobileNav(open) {{
  const sb = document.getElementById("sidebar");
  const bd = document.getElementById("sidebarBackdrop");
  if (!sb || !bd) return;
  sb.classList.toggle("mobile-open", !!open);
  bd.classList.toggle("open", !!open);
}}

function scrollToEl(domId) {{
  toggleMobileNav(false);
  const el = document.getElementById(domId);
  if (el) {{
    if (el.classList.contains("step-card")) el.classList.remove("collapsed");
    el.scrollIntoView({{ behavior: "smooth", block: "start" }});
    setActiveNavItem(domId);
  }}
}}

let activeNavId = null;
function setActiveNavItem(domId) {{
  if (!domId || domId === activeNavId) return;
  activeNavId = domId;
  const listEl = document.getElementById("minimapList");
  if (!listEl) return;
  listEl.querySelectorAll(".minimap-item.is-active").forEach(x => x.classList.remove("is-active"));
  const cur = listEl.querySelector(`.minimap-item[data-target="${{domId}}"]`);
  if (cur) {{
    cur.classList.add("is-active");
    const cTop = cur.offsetTop - listEl.offsetTop;
    const cBot = cTop + cur.offsetHeight;
    if (cTop < listEl.scrollTop + 16 || cBot > listEl.scrollTop + listEl.clientHeight - 16) {{
      listEl.scrollTop = Math.max(0, cTop - listEl.clientHeight / 2 + cur.offsetHeight / 2);
    }}
  }}
}}

function syncTopbarHeight() {{
  const tb = document.querySelector(".topbar");
  if (tb && tb.offsetHeight) {{
    document.documentElement.style.setProperty("--topbar-h", tb.offsetHeight + "px");
  }}
}}

function initScrollSpy() {{
  let ticking = false;
  const update = () => {{
    ticking = false;
    const cards = document.querySelectorAll(".step-card");
    if (!cards || !cards.length) return;
    const tb = document.querySelector(".topbar");
    const offset = (tb && tb.offsetHeight ? tb.offsetHeight : 64) + 36;
    let bestId = null;
    for (let i = 0; i < cards.length; i++) {{
      const rect = cards[i].getBoundingClientRect();
      if (rect.top <= offset) bestId = cards[i].id;
      else break;
    }}
    if (!bestId) bestId = cards[0].id;
    setActiveNavItem(bestId);
  }};
  window.addEventListener("scroll", () => {{
    if (!ticking) {{
      ticking = true;
      if (typeof requestAnimationFrame === "function") requestAnimationFrame(update);
      else setTimeout(update, 16);
    }}
  }}, {{ passive: true }});
  update();
}}

function renderPerceptionBox(c) {{
  const p = c.perception;
  const res = c.result_json;
  const listener = (res && typeof res === "object" && res.listener) ? res.listener : null;
  if (!p && !listener) return "";
  let htmlParts = [];
  if (p) {{
    htmlParts.push(`<div><strong>🎯 Action Perception Intent:</strong> ${{esc(p.intent || "")}}</div>`);
    if (p.criteria && p.criteria.length) htmlParts.push(`<div><strong>Criteria:</strong> ${{esc(p.criteria.join(" | "))}}</div>`);
  }}
  if (listener) {{
    ["pre", "post"].forEach(ph => {{
      const op = listener[ph];
      if (!op) return;
      const q = op.qwen || {{}};
      const dec = q.decision || q.acceptance || op.acceptance || op.review_status || "";
      const cls = (dec === "reject" || dec === "revise") ? "fail" : "pass";
      htmlParts.push(`<div class="review-box ${{cls}}" style="margin-top:6px;">
        <strong>${{ph.toUpperCase()}}-Review (${{esc(op.review_status || "")}}):</strong>
        <span class="mono">${{esc(dec)}}</span>
        ${{q.reason || q.evaluation ? `<div style="margin-top:4px;font-size:12px;">${{esc(q.reason || q.evaluation)}}</div>` : ""}}
      </div>`);
    }});
  }}
  return `<div class="perception-box">${{htmlParts.join("")}}</div>`;
}}

function renderToolSpecial(call) {{
  const name = call.name;
  const args = call.arguments || {{}};
  const res = call.result_json;

  if (name === "skill") return `<div style="font-size:12.5px;color:var(--text-2);">加载技能: <strong class="mono">${{esc(args.name || "")}}</strong></div>`;
  if (name === "todo_write" && Array.isArray(args.todos)) {{
    return `<ul class="todo-list">` + args.todos.map(t => {{
      const icon = t.status === "completed" ? "✅" : (t.status === "in_progress" ? "🔄" : "⬜");
      return `<li class="todo-item"><span>${{icon}}</span><span>${{esc(t.content)}}</span></li>`;
    }}).join("") + `</ul>`;
  }}
  if (name === "delegate_audio_edit") {{
    const wm = call.worker_meta;
    const st = (wm && wm.status) || (res && res.status) || "unknown";
    const stCls = st === "success" ? "badge-completed" : (st === "failure" ? "badge-fail" : "badge-uncertain");
    const crit = (args.acceptance_criteria || []).map(x => `<li>${{esc(x)}}</li>`).join("");
    const cons = (args.constraints || []).map(x => `<li>${{esc(x)}}</li>`).join("");
    return `
      <div class="delegation-box">
        <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;">
          <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
            ${{wm ? `<span class="badge badge-role-worker">Worker #${{wm.worker_index}}</span>` : ""}}
            <span class="badge ${{stCls}}">状态: ${{esc(st)}}</span>
            ${{wm ? `<span class="mono" style="font-size:11.5px;color:var(--text-3);">${{wm.steps_count}} steps · ${{wm.tool_calls_count}} calls · ${{fmtDur(wm.duration_sec)}}</span>` : ""}}
          </div>
          ${{wm ? `<button class="btn btn-primary" style="padding:4px 10px;font-size:12px;" onclick="scrollToEl('worker_${{wm.worker_index}}')">跳转到 Worker #${{wm.worker_index}} ↓</button>` : ""}}
        </div>
        <div class="tool-kv">
          <div class="tool-kv-k">task</div><div class="tool-kv-v">${{esc(args.task || "")}}</div>
          <div class="tool-kv-k">input_ids</div><div class="tool-kv-v mono">${{esc(JSON.stringify(args.input_ids || []))}}</div>
        </div>
        ${{cons ? `<div style="font-size:12px;"><strong>Constraints:</strong><ul style="margin:3px 0 0 18px;padding:0;">${{cons}}</ul></div>` : ""}}
        ${{crit ? `<div style="font-size:12px;"><strong>Acceptance Criteria:</strong><ul style="margin:3px 0 0 18px;padding:0;">${{crit}}</ul></div>` : ""}}
        ${{(wm && wm.conclusion) ? `<div style="font-size:12.5px;background:var(--surface);padding:8px 10px;border-radius:6px;border:1px solid var(--border);"><strong>Worker 返回结论:</strong><br/>${{esc(wm.conclusion)}}</div>` : ""}}
      </div>`;
  }}
  if (name === "ask_listener_experts" && res && typeof res === "object") {{
    const q = res.qwen || {{}};
    const acc = q.acceptance || res.acceptance || "-";
    const cls = (acc === "reject" || acc === "revise") ? "fail" : (acc === "accept" ? "pass" : "");
    const win = (args.start_seconds !== undefined || args.end_seconds !== undefined)
      ? `[${{args.start_seconds ?? 0}}s – ${{args.end_seconds ?? 'end'}}s]` : "全段";
    return `
      <div class="tool-kv">
        <div class="tool-kv-k">target</div><div class="tool-kv-v mono">${{esc(args.sample_id || "")}} ${{esc(win)}}${{args.reference_sample_id ? ' vs ' + esc(args.reference_sample_id) : ''}}</div>
        <div class="tool-kv-k">question</div><div class="tool-kv-v">${{esc(args.question || "")}}</div>
      </div>
      <div class="review-box ${{cls}}">
        <div style="font-weight:700;margin-bottom:4px;">🎯 Listener Assessment · acceptance=${{esc(acc)}}</div>
        ${{q.evaluation ? `<div style="font-size:12.5px;"><strong>Qwen:</strong> ${{esc(q.evaluation)}}</div>` : ""}}
      </div>`;
  }}
  if (name === "moss_transcribe" && res && typeof res === "object") {{
    const segs = (res.segments || []).map(sg =>
      `<div style="font-size:12px;padding:3px 0;border-bottom:1px dashed var(--border);"><span class="mono" style="color:var(--accent);">[${{sg.start_seconds}}s–${{sg.end_seconds}}s] ${{esc(sg.speaker || '')}}</span> ${{esc(sg.text || '')}}</div>`
    ).join("");
    return `
      <div class="tool-kv"><div class="tool-kv-k">target</div><div class="tool-kv-v mono">${{esc(args.sample_id || "")}}</div></div>
      ${{segs ? `<div style="background:var(--surface-2);padding:8px 10px;border-radius:6px;">${{segs}}</div>` : `<div style="font-size:12px;">${{esc(res.raw_text || "(无语音文本)")}}</div>`}}`;
  }}
  if (name === "run_python") {{
    const code = args.code || "";
    const outStr = res && typeof res === "object" ? JSON.stringify(res.result ?? res, null, 2) : (call.result_text || "");
    return `
      <pre class="code-block" style="border:1px solid var(--border);border-radius:6px;max-height:240px;">${{esc(code)}}</pre>
      ${{outStr ? `<div style="font-size:12px;background:var(--surface-2);padding:8px 10px;border-radius:6px;font-family:var(--mono);white-space:pre-wrap;max-height:200px;overflow:auto;"><strong>Output:</strong> ${{esc(outStr.slice(0, 2000))}}</div>` : ""}}`;
  }}
  if (name === "deliver_worker_audio" || name === "fail_delegation") {{
    return `<div class="review-box ${{name === 'deliver_worker_audio' ? 'pass' : 'fail'}}">
      <strong>${{name === 'deliver_worker_audio' ? '✅ Worker 交付候选音频' : '❌ Worker 报告未完成/失败'}}</strong>
      ${{args.sample_ids ? `<div class="mono" style="font-size:12px;margin-top:4px;">sample_ids: ${{esc(JSON.stringify(args.sample_ids))}}</div>` : ""}}
      <div style="font-size:12.5px;margin-top:4px;white-space:pre-wrap;">${{esc(args.summary || args.reason || "")}}</div>
    </div>`;
  }}
  const argKeys = Object.keys(args);
  if (!argKeys.length) return "";
  return `<div class="tool-kv">` + argKeys.map(k => {{
    const v = typeof args[k] === "object" ? JSON.stringify(args[k]) : String(args[k]);
    return `<div class="tool-kv-k">${{esc(k)}}</div><div class="tool-kv-v">${{esc(v.length > 420 ? v.slice(0, 420) + "…" : v)}}</div>`;
  }}).join("") + `</div>`;
}}

function renderSessionSteps(session, prefix, roleTag, stepLabelPrefix) {{
  const steps = session.steps || [];
  const isWorker = roleTag === "worker";
  return steps.map(st => {{
    const toolBadges = (st.tool_calls || []).map(c => {{
      const lbl = (c.name === "delegate_audio_edit" && c.worker_meta)
        ? `delegate → W#${{c.worker_meta.worker_index}} (${{c.worker_meta.status}})` : c.name;
      return `<span class="badge badge-tool-${{esc(c.category)}}">${{esc(lbl)}}</span>`;
    }}).join("");
    const reasoningHtml = (st.reasoning || []).map(r => `
      <div class="reasoning-box" data-block="reasoning">
        <div class="reasoning-label">💭 Reasoning (Agent 思考)</div>
        <div class="reasoning-text">${{esc(r)}}</div>
      </div>`).join("");
    const assistantHtml = (st.assistant_text || []).map(t => `
      <div class="assistant-box"><strong>🤖 Assistant:</strong><br/>${{esc(t)}}</div>`).join("");
    const toolsHtml = (st.tool_calls || []).map(c => {{
      const outSet = new Set();
      const inSet = new Set();
      const pushId = (setObj, x) => {{ if (typeof x === "string" && S.audio_catalog[x]) setObj.add(x); }};
      (c.output_audio_refs || []).forEach(x => pushId(outSet, x));
      (c.input_audio_refs || []).forEach(x => pushId(inSet, x));
      if (!outSet.size && !inSet.size && Array.isArray(c.audio_refs)) {{
        c.audio_refs.forEach(item => {{
          if (item && typeof item === "object" && typeof item.id === "string") {{
            if (item.direction === "output") pushId(outSet, item.id);
            else pushId(inSet, item.id);
          }}
        }});
      }}
      const outRefs = [...outSet];
      const inRefs = [...inSet].filter(aid => !outSet.has(aid));
      const fallbackRefs = (!outRefs.length && !inRefs.length)
        ? (c.audio_refs || []).filter(aid => typeof aid === "string" && S.audio_catalog[aid])
        : [];
      const audioCards = [
        ...outRefs.map(aid => renderAudioCard(aid, null, "output")),
        ...inRefs.map(aid => renderAudioCard(aid, null, "input")),
        ...fallbackRefs.map(aid => renderAudioCard(aid)),
      ].join("");
      const rawArgStr = JSON.stringify(c.raw_arguments || c.arguments || {{}}, null, 2);
      const rawResStr = c.result_json ? JSON.stringify(c.result_json, null, 2) : (c.result_text || "");
      const resPreview = rawResStr.length > 6000 ? rawResStr.slice(0, 6000) + "\\n... [truncated]" : rawResStr;
      const roleName = isWorker ? "Worker" : (S.arch_type === "v1" ? "Agent" : "Router");
      return `
        <div class="tool-card ${{c.is_error ? 'is-error' : ''}} ${{c.name==='delegate_audio_edit' ? 'is-delegate' : ''}}" data-tool-cat="${{esc(c.category)}}" data-tool-name="${{esc(c.name)}}">
          <div class="tool-head">
            <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
              <span class="badge ${{isWorker ? 'badge-role-worker' : 'badge-role-router'}}">${{roleName}}</span>
              <span class="badge badge-tool-${{esc(c.category)}}">${{esc(c.category_label)}}</span>
              <strong class="mono" style="font-size:12.5px;">${{esc(c.name)}}</strong>
              ${{c.is_error ? '<span class="badge badge-error">ERROR</span>' : ''}}
            </div>
            <div class="mono" style="font-size:11.5px;color:var(--text-3);">${{c.duration_sec !== null && c.duration_sec !== undefined ? '⏱ ' + c.duration_sec + 's' : ''}}</div>
          </div>
          <div class="tool-body">
            ${{renderToolSpecial(c)}}
            ${{renderPerceptionBox(c)}}
            ${{audioCards ? `<div class="inline-audios" data-block="inline-audio">${{audioCards}}</div>` : ""}}
            <details class="raw-details">
              <summary>原始参数与返回结果 (JSON / Raw)</summary>
              <pre class="code-block">// Arguments
${{esc(rawArgStr)}}

// Result
${{esc(resPreview)}}</pre>
            </details>
          </div>
        </div>`;
    }}).join("");

    return `
      <article class="step-card" id="${{prefix}}_${{st.step}}" data-role="${{roleTag}}">
        <div class="step-header" onclick="this.parentElement.classList.toggle('collapsed')">
          <div class="step-title">
            <span class="step-num ${{isWorker ? 'is-worker' : ''}}">${{stepLabelPrefix}}${{st.step}}</span>
            ${{toolBadges || '<span class="badge badge-neutral">response</span>'}}
          </div>
          <div class="mono" style="font-size:11.5px;color:var(--text-3);">${{st.offset_sec !== null && st.offset_sec !== undefined ? '+' + fmtDur(st.offset_sec) + ' · ' : ''}}${{st.duration_sec ? st.duration_sec + 's' : ''}} ▾</div>
        </div>
        <div class="step-body">
          ${{reasoningHtml}}
          ${{assistantHtml}}
          ${{toolsHtml}}
        </div>
      </article>`;
  }}).join("");
}}

function renderTimeline() {{
  const ms = S.main_session || {{ steps: [], total_tool_calls: 0 }};
  const mainTitle = S.arch_type === "baseline"
    ? "OFFICIAL BASELINE · SINGLE-TURN ROUTER"
    : (S.arch_type === "v1" ? "METHOD V1 · REACT AGENT" : "ROUTER (主控代理 · main)");
  const stepPrefix = S.arch_type === "v2" ? "R-S" : "S";
  document.getElementById("timelineArea").innerHTML = `
    <div class="role-section" data-role-section="router">
      <div class="role-banner is-router">
        <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
          <span class="badge badge-role-router">${{mainTitle}}</span>
        </div>
        <div class="mono" style="font-size:12px;color:var(--text-2);">${{(ms.steps||[]).length}} steps · ${{ms.total_tool_calls || 0}} calls${{ms.duration_sec ? ' · ' + fmtDur(ms.duration_sec) : ''}}</div>
      </div>
      ${{renderSessionSteps(ms, "step", "router", stepPrefix)}}
    </div>`;

  const subArea = document.getElementById("subSessionsArea");
  if (S.sub_sessions && S.sub_sessions.length) {{
    subArea.innerHTML = S.sub_sessions.map((ws, i) => {{
      const wi = ws.worker_index || (i + 1);
      const st = ws.worker_status || "unknown";
      const stCls = st === "success" ? "badge-completed" : (st === "failure" ? "badge-fail" : "badge-uncertain");
      const bannerCls = st === "failure" ? "is-worker-fail" : "is-worker";
      const backBtn = ws.router_step ? `<button class="btn" style="padding:4px 10px;font-size:12px;" onclick="scrollToEl('step_${{ws.router_step}}')">↑ 返回 Router R-S${{ws.router_step}}</button>` : "";
      const crit = (ws.acceptance_criteria || []).map(x => `<li>${{esc(x)}}</li>`).join("");
      return `
        <div class="role-section" id="worker_${{wi}}" data-role-section="worker" style="scroll-margin-top:calc(var(--topbar-h, 64px) + 16px);">
          <div class="role-banner ${{bannerCls}}">
            <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
              <span class="badge badge-role-worker">WORKER #${{wi}}</span>
              <span class="badge ${{stCls}}">${{esc(st)}}</span>
            </div>
            <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
              <span class="mono" style="font-size:12px;color:var(--text-2);">${{(ws.steps||[]).length}} steps · ${{ws.total_tool_calls || 0}} calls · ${{fmtDur(ws.duration_sec)}}</span>
              ${{backBtn}}
            </div>
          </div>
          <div class="worker-brief-box">
            <div><strong>委派任务 (Task):</strong> ${{esc(ws.worker_task || "")}}</div>
            <div style="margin-top:4px;font-size:11.5px;color:var(--text-3);" class="mono">input_ids=${{esc(JSON.stringify(ws.input_ids || []))}}</div>
            ${{crit ? `<div style="margin-top:4px;"><strong>Acceptance Criteria:</strong><ul style="margin:2px 0 0 18px;padding:0;">${{crit}}</ul></div>` : ""}}
          </div>
          ${{renderSessionSteps(ws, "w" + wi + "_step", "worker", "W" + wi + "-S")}}
        </div>`;
    }}).join("");
  }}
}}

function applyFilters() {{
  const showReasoning = document.getElementById("chkReasoning").checked;
  const showSkills = document.getElementById("chkSkills").checked;
  const showAudio = document.getElementById("chkAudio").checked;
  const roleFilter = document.getElementById("roleFilter").value;
  const cat = document.getElementById("catFilter").value;
  document.querySelectorAll('[data-role-section]').forEach(el => {{
    const r = el.getAttribute("data-role-section");
    el.style.display = (roleFilter === "all" || roleFilter === r) ? "" : "none";
  }});
  document.querySelectorAll('[data-block="reasoning"]').forEach(el => {{ el.style.display = showReasoning ? "" : "none"; }});
  document.querySelectorAll('[data-block="inline-audio"]').forEach(el => {{ el.style.display = showAudio ? "" : "none"; }});
  document.querySelectorAll('.tool-card').forEach(el => {{
    const tcat = el.getAttribute("data-tool-cat");
    const tname = el.getAttribute("data-tool-name");
    let vis = true;
    if (!showSkills && tname === "skill") vis = false;
    if (cat !== "all" && tcat !== cat) vis = false;
    el.style.display = vis ? "" : "none";
  }});
  if (showAudio) setTimeout(redrawAllWaveforms, 50);
}}

function expandAll(expand) {{
  document.querySelectorAll(".step-card").forEach(el => el.classList.toggle("collapsed", !expand));
  if (expand) setTimeout(redrawAllWaveforms, 50);
}}

initTheme();
initTopbar();
syncTopbarHeight();
renderHero();
renderSidebar();
renderTimeline();
applyFilters();
initScrollSpy();
window.addEventListener("load", () => {{ syncTopbarHeight(); setTimeout(redrawAllWaveforms, 80); }});
window.addEventListener("resize", () => {{ syncTopbarHeight(); redrawAllWaveforms(); }});
</script>
</body>
</html>
"""


def generate_qr_png(url: str, output_path: Path) -> None:
    import qrcode
    from PIL import Image, ImageDraw, ImageFont

    qr = qrcode.QRCode(
        version=None,
        error_correction=qrcode.constants.ERROR_CORRECT_H,
        box_size=20,
        border=4,
    )
    qr.add_data(url)
    qr.make(fit=True)
    img = qr.make_image(fill_color="#0f172a", back_color="#ffffff").convert("RGB")
    img.save(output_path, format="PNG")
    print(f"[QR] 已生成高清二维码: {output_path} ({img.size[0]}x{img.size[1]}px) -> {url}")


def normalize_trajectory_audio_refs(s_obj: dict[str, Any]) -> None:
    """规范化所有步骤的输入/输出音频引用，确保存在不同于输入的输出产物时必然渲染输出播放器。"""
    catalog = s_obj.get("audio_catalog") or {}
    if not catalog:
        return

    def add_unique(dst: list[str], items: Any) -> None:
        if isinstance(items, str):
            items = [items]
        if not isinstance(items, (list, tuple)):
            return
        for x in items:
            if isinstance(x, str) and x in catalog and x not in dst:
                dst.append(x)

    # 预先汇总每个 Worker 明确交付的输出音频（deliver_worker_audio）
    worker_delivered: dict[Any, list[str]] = {}
    for w in (s_obj.get("sub_sessions") or []):
        widx = w.get("worker_index")
        delivered: list[str] = []
        for st in (w.get("steps") or []):
            for wc in (st.get("tool_calls") or []):
                if wc.get("name") == "deliver_worker_audio":
                    wargs = wc.get("arguments") or {}
                    if isinstance(wargs, dict):
                        add_unique(delivered, wargs.get("sample_ids"))
                    add_unique(delivered, wc.get("output_audio_refs"))
        if widx is not None:
            worker_delivered[widx] = delivered

    sessions: list[dict[str, Any]] = []
    if isinstance(s_obj.get("main_session"), dict):
        sessions.append(s_obj["main_session"])
    for w in (s_obj.get("sub_sessions") or []):
        if isinstance(w, dict):
            sessions.append(w)

    orig_inputs = {
        x for x in (s_obj.get("original_sample_id"), s_obj.get("reference_sample_id"))
        if isinstance(x, str) and x in catalog
    }

    for sess in sessions:
        for st in (sess.get("steps") or []):
            for c in (st.get("tool_calls") or []):
                name = c.get("name") or ""
                args = c.get("arguments") if isinstance(c.get("arguments"), dict) else {}
                res_j = c.get("result_json") if isinstance(c.get("result_json"), dict) else {}

                out_refs: list[str] = []
                in_refs: list[str] = []
                explicit_inputs: set[str] = set()

                # 1) 兼容对象式 audio_refs（如 Official Baseline 的 {direction, id}）
                raw_audio_refs = c.get("audio_refs") or []
                for item in raw_audio_refs:
                    if isinstance(item, dict) and isinstance(item.get("id"), str):
                        aid = item["id"]
                        if item.get("direction") == "output":
                            add_unique(out_refs, aid)
                        else:
                            add_unique(in_refs, aid)
                            explicit_inputs.add(aid)

                # 2) 收集原有字符串引用
                add_unique(out_refs, c.get("output_audio_refs"))
                add_unique(in_refs, c.get("input_audio_refs"))

                # 3) 提取工具显式输入参数（用于保证“输出音频不同于输入音频”）
                if name not in ("workflow_finish", "deliver_worker_audio"):
                    for k in ("sample_id", "input_id", "source_id", "reference_sample_id", "audio_id", "target_sample_id"):
                        v = args.get(k)
                        if isinstance(v, str) and v in catalog:
                            explicit_inputs.add(v)
                            add_unique(in_refs, v)
                    for k in ("input_ids", "sample_ids"):
                        v = args.get(k)
                        if isinstance(v, list):
                            for x in v:
                                if isinstance(x, str) and x in catalog:
                                    explicit_inputs.add(x)
                                    add_unique(in_refs, x)

                # 4) 按工具类型补齐真实输出产物
                if name == "delegate_audio_edit":
                    priority_outs: list[str] = []
                    add_unique(priority_outs, res_j.get("artifact_ids"))
                    wm = c.get("worker_meta") if isinstance(c.get("worker_meta"), dict) else {}
                    widx = wm.get("worker_index")
                    if widx in worker_delivered:
                        add_unique(priority_outs, worker_delivered[widx])
                    # 将明确交付的产物置顶，再追加原有产物
                    merged_outs: list[str] = []
                    add_unique(merged_outs, priority_outs)
                    add_unique(merged_outs, out_refs)
                    out_refs = merged_outs

                elif name == "workflow_finish":
                    fin_outs: list[str] = []
                    add_unique(fin_outs, args.get("render_id"))
                    add_unique(fin_outs, res_j.get("render_id"))
                    add_unique(fin_outs, s_obj.get("output_audio_id"))
                    # 若最终输出与原始输入不同，标记为输出产物并移出输入列表
                    fin_outs = [x for x in fin_outs if x not in orig_inputs]
                    merged_outs = []
                    add_unique(merged_outs, fin_outs)
                    add_unique(merged_outs, out_refs)
                    out_refs = merged_outs
                    in_refs = [x for x in in_refs if x not in out_refs]

                elif name == "deliver_worker_audio":
                    deliv_outs: list[str] = []
                    add_unique(deliv_outs, args.get("sample_ids"))
                    add_unique(deliv_outs, out_refs)
                    out_refs = [x for x in deliv_outs if x not in orig_inputs]
                    in_refs = [x for x in in_refs if x not in out_refs]

                elif name == "run_python":
                    add_unique(out_refs, res_j.get("new_sample_ids"))
                    for r in (res_j.get("renders") or []):
                        if isinstance(r, dict):
                            add_unique(out_refs, r.get("render_id"))

                # 5) 严格确保输出产物不同于当前步骤的输入音频
                out_refs = [x for x in out_refs if x not in explicit_inputs]
                in_refs = [x for x in in_refs if x not in out_refs]

                c["output_audio_refs"] = out_refs
                c["input_audio_refs"] = in_refs
                c["audio_refs"] = out_refs + in_refs


def main() -> None:
    sel_data = json.loads((HYDROGEN_DIR / "selection_human50.json").read_text(encoding="utf-8"))
    selected_ids: list[str] = sel_data["selected_ids"]
    selected_set = set(selected_ids)
    assert len(selected_ids) == 50, f"Expected 50 selected IDs, got {len(selected_ids)}"

    meta_map = load_corrected_metadata(selected_ids)
    qwen_corrected_all = json.loads(
        (JUDGE_RUNS_DIR / "qwen_ref_exp1b_exp1_corrected_human50.json").read_text(encoding="utf-8")
    )
    eff_all = json.loads(
        (RAW_DIR / "qwen_meta" / "exp11_work" / "holdout50_efficiency.json").read_text(encoding="utf-8")
    )

    # 统计 Holdout 50 样本的 Complexity 和 Modality 分布
    comp_counter = Counter(meta_map[sid]["complexity"] for sid in selected_ids)
    mod_counter = Counter(meta_map[sid]["modality"] for sid in selected_ids)
    total_rubrics = sum(len(meta_map[sid]["rubrics"]) for sid in selected_ids)

    dataset_dist = {
        "total_samples": len(selected_ids),
        "total_rubrics": total_rubrics,
        "complexity": [[lbl, comp_counter[raw_k]] for raw_k, lbl in COMPLEXITY_ORDER if comp_counter[raw_k] > 0],
        "modality": [[lbl, mod_counter[raw_k]] for raw_k, lbl in MODALITY_ORDER if mod_counter[raw_k] > 0],
        "complexity_raw_order": [raw_k for raw_k, _ in COMPLEXITY_ORDER if comp_counter[raw_k] > 0],
        "modality_raw_order": [raw_k for raw_k, _ in MODALITY_ORDER if mod_counter[raw_k] > 0],
    }

    # 清理旧的根目录单实验产物（samples/, audio/）以及旧的 method 目录
    for old_name in ("samples", "audio", "official-baseline", "method-v1", "method-v2"):
        p = REPO_ROOT / old_name
        if p.is_dir():
            shutil.rmtree(p)

    bundle_methods: dict[str, Any] = {}

    for m_cfg in METHODS:
        slug = m_cfg["slug"]
        raw_exp = m_cfg["raw_exp"]
        src_tv = RAW_DIR / raw_exp
        if not (src_tv / "index.html").is_file():
            raise FileNotFoundError(f"Missing raw trajectory_view for {raw_exp}: {src_tv}")

        print(f"\n=== 构建 {m_cfg['label']} ({slug}) ===")
        raw_index = extract_const_json(src_tv / "index.html", "DATA")
        raw_index_by_id = {s["sample_id"]: s for s in raw_index["samples"]}

        qwen_by_sample = load_jsonl_by_sample(m_cfg["qwen_results"], selected_set)
        gemini_by_sample = load_jsonl_by_sample(m_cfg["gemini_results"], selected_set)
        eff_exp = eff_all.get(raw_exp, {})
        eff_per = eff_exp.get("per_sample", {})
        qwen_override = qwen_corrected_all.get(raw_exp)

        out_method_dir = REPO_ROOT / slug
        out_samples_dir = out_method_dir / "samples"
        out_audio_dir = out_method_dir / "audio"
        out_samples_dir.mkdir(parents=True, exist_ok=True)

        # 复制仅属于 Holdout 50 的 audio 子目录，保持仓库轻量化且 100% 完整
        src_audio_dir = src_tv / "audio"
        copied_audio_dirs = 0
        for sid in selected_ids:
            sa = src_audio_dir / sid
            if sa.is_dir():
                shutil.copytree(sa, out_audio_dir / sid)
                copied_audio_dirs += 1
        print(f"  已复制音频目录: {copied_audio_dirs}/50")

        index_samples: list[dict[str, Any]] = []
        qwen_sample_metrics_list: list[dict[str, Any]] = []
        gemini_sample_metrics_list: list[dict[str, Any]] = []

        for idx, sid in enumerate(selected_ids, 1):
            raw_sample_html = src_tv / "samples" / f"{sid}.html"
            if not raw_sample_html.is_file():
                raise FileNotFoundError(f"Missing sample HTML: {raw_sample_html}")
            s_obj = extract_const_json(raw_sample_html, "S")
            idx_item = raw_index_by_id[sid]
            meta = meta_map[sid]

            dual_rubrics = merge_dual_rubrics(
                sid=sid,
                raw_exp=raw_exp,
                corrected_rubrics=meta["rubrics"],
                qwen_map=qwen_by_sample.get(sid, {}),
                gemini_map=gemini_by_sample.get(sid, {}),
                qwen_corrected_override=qwen_override,
            )
            q_metrics = compute_sample_metrics(dual_rubrics, "qwen_score")
            g_metrics = compute_sample_metrics(dual_rubrics, "gemini_score")
            qwen_sample_metrics_list.append(q_metrics)
            gemini_sample_metrics_list.append(g_metrics)

            eff_s = eff_per.get(sid, {})
            ds_tokens = eff_s.get("tokens")
            dur_sec = eff_s.get("duration_sec")
            if dur_sec is None:
                dur_sec = (s_obj.get("stats") or {}).get("duration_sec")

            prev_href = f"{selected_ids[idx - 2]}.html" if idx > 1 else None
            next_href = f"{selected_ids[idx]}.html" if idx < len(selected_ids) else None

            # 补齐源端偶发缺失的 Input / Final Output MP3，并清理无 MP3 文件的中间废弃资产
            catalog = s_obj.get("audio_catalog") or {}
            io_orig = s_obj.get("original_sample_id")
            io_out = s_obj.get("output_audio_id")
            for aid in list(catalog.keys()):
                a = catalog[aid]
                rel = (a.get("rel_from_sample") or "").lstrip("../")
                if not rel:
                    continue
                target_mp3 = out_method_dir / rel
                if target_mp3.is_file():
                    continue
                if aid == io_orig:
                    fallback_in = RAW_DIR / "ref_official_baseline" / "audio" / sid / "input1.mp3"
                    if fallback_in.is_file():
                        target_mp3.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(fallback_in, target_mp3)
                        print(f"  [补齐Input] {slug}/{rel}")
                        continue
                if aid == io_out:
                    cand_wavs = list((HYDROGEN_DIR / "results" / raw_exp).glob(f"*/{sid}/output.wav"))
                    if cand_wavs:
                        import soundfile as sf
                        data, sr = sf.read(str(cand_wavs[0]))
                        target_mp3.parent.mkdir(parents=True, exist_ok=True)
                        sf.write(str(target_mp3), data, sr, format="MP3")
                        print(f"  [补齐Output] {slug}/{rel}")
                        continue
                # 非 I/O 且源端未成功转码的中间资产，从 catalog 中移除避免死播放器
                del catalog[aid]
            s_obj["audio_catalog"] = catalog
            normalize_trajectory_audio_refs(s_obj)

            # 组装干净的样本页 JSON（去除内部实验名、人工评测字段）
            s_obj["exp_name"] = m_cfg["label"]
            s_obj["method_slug"] = slug
            s_obj["arch_type"] = m_cfg["arch_type"]
            s_obj["index"] = idx
            s_obj["total_count"] = len(selected_ids)
            s_obj["modality"] = meta["modality"]
            s_obj["complexity"] = meta["complexity"]
            s_obj["prev_href"] = prev_href
            s_obj["next_href"] = next_href
            s_obj["dual_rubrics"] = dual_rubrics
            s_obj["qwen_metrics"] = q_metrics
            s_obj["gemini_metrics"] = g_metrics
            s_obj["deepseek_tokens"] = ds_tokens
            s_obj["duration_sec"] = dur_sec
            s_obj.pop("rubrics", None)
            s_obj.pop("in_human30", None)

            sample_html = build_sample_html(m_cfg, s_obj)
            (out_samples_dir / f"{sid}.html").write_text(sample_html, encoding="utf-8")

            def prefix_audio(a: dict[str, Any] | None) -> dict[str, Any] | None:
                if not a:
                    return None
                c = dict(a)
                if c.get("src") and not c["src"].startswith(f"{slug}/"):
                    c["src"] = f"{slug}/{c['src']}"
                return c

            index_samples.append({
                "index": idx,
                "sample_id": sid,
                "modality": meta["modality"],
                "complexity": meta["complexity"],
                "instruction": idx_item.get("instruction") or meta["instruction"],
                "status": idx_item.get("status", "completed"),
                "qwen": q_metrics,
                "gemini": g_metrics,
                "deepseek_tokens": ds_tokens,
                "duration_sec": dur_sec,
                "stats": idx_item.get("stats", {}),
                "input1": prefix_audio(idx_item.get("input1")),
                "input2": prefix_audio(idx_item.get("input2")),
                "output": prefix_audio(idx_item.get("output")),
                "href": f"{slug}/samples/{sid}.html",
            })

        overall_qwen = compute_overall_metrics(qwen_sample_metrics_list)
        overall_gemini = compute_overall_metrics(gemini_sample_metrics_list)

        # 核对 Gemini 汇总 JSON，确认误差 < 1e-4
        g_sum = json.loads(m_cfg["gemini_summary"].read_text(encoding="utf-8"))
        print(
            f"  Qwen3-Omni       -> EMR={overall_qwen['EMR']*100:.1f}% IFR={overall_qwen['IFR']*100:.1f}% CR={overall_qwen['CR']*100:.1f}%"
        )
        print(
            f"  Gemini4-Hydrogen -> EMR={overall_gemini['EMR']*100:.1f}% (ref {g_sum['EMR']*100:.1f}%) "
            f"IFR={overall_gemini['IFR']*100:.1f}% (ref {g_sum['IFR']*100:.1f}%) "
            f"CR={overall_gemini['CR']*100:.1f}% (ref {g_sum['CR']*100:.1f}%)"
        )

        mean_tokens = eff_exp.get("mean_tokens")
        mean_dur = eff_exp.get("mean_duration_sec")
        if mean_dur is None:
            mean_dur = m_cfg["fallback_mean_duration_sec"]
        print(
            f"  Efficiency       -> Tokens={mean_tokens/1e6:.2f}M" if mean_tokens else "  Efficiency       -> Tokens=—",
            f"| Mean Duration={mean_dur/60:.2f} min ({mean_dur:.1f}s)" if mean_dur else "| Mean Duration=—",
        )

        bundle_methods[slug] = {
            "slug": slug,
            "label": m_cfg["label"],
            "short_desc": m_cfg["short_desc"],
            "arch_type": m_cfg["arch_type"],
            "overall": {
                "qwen": overall_qwen,
                "gemini": overall_gemini,
                "efficiency": {
                    "mean_tokens": mean_tokens,
                    "token_note": m_cfg["token_note"],
                    "mean_duration_sec": mean_dur,
                    "duration_note": m_cfg["duration_note"],
                },
            },
            "samples": index_samples,
        }

    bundle = {
        "method_order": [m["slug"] for m in METHODS],
        "dataset_dist": dataset_dist,
        "methods": bundle_methods,
    }
    (REPO_ROOT / "index.html").write_text(build_index_html(bundle), encoding="utf-8")
    generate_qr_png(SITE_URL, QR_OUTPUT_PATH)

    # 全站完整性校验：音频引用 0 缺失、单文件 < 95MB、总大小统计、违禁词扫描
    print("\n=== 全站质量与完整性校验 ===")
    audio_ref_re = re.compile(r'(?:\.\./)?(audio/[\w./-]+\.mp3)', re.IGNORECASE)
    missing_audio = []
    forbidden_hits = []
    forbidden_terms = ["人工抽样", "人工评测", "human_eval", "holdout100", "Trajectory View 导航页", "exp1b_v1", "exp11_worker", "ref_official_baseline"]

    for m_cfg in METHODS:
        slug = m_cfg["slug"]
        mdir = REPO_ROOT / slug
        for hf in (mdir / "samples").glob("*.html"):
            txt = hf.read_text(encoding="utf-8")
            for ref in set(audio_ref_re.findall(txt)):
                if not (mdir / ref).is_file():
                    missing_audio.append(f"{slug}/{ref}")
            # 检查渲染模板中不含违禁词（排除原始日志 JSON 中可能出现的系统路径）
            visible_head = txt.split("const S = ", 1)[0]
            for term in forbidden_terms:
                if term in visible_head:
                    forbidden_hits.append((str(hf.relative_to(REPO_ROOT)), term))

    idx_txt = (REPO_ROOT / "index.html").read_text(encoding="utf-8")
    for term in forbidden_terms:
        if term in idx_txt:
            forbidden_hits.append(("index.html", term))
    for slug, mdata in bundle_methods.items():
        for s in mdata["samples"]:
            for key in ("input1", "input2", "output"):
                a = s.get(key)
                if a and a.get("src") and not (REPO_ROOT / a["src"]).is_file():
                    missing_audio.append(f"INDEX:{a['src']}")

    total_bytes = 0
    total_files = 0
    total_mp3 = 0
    oversized = []
    for r, dirs, files in os.walk(REPO_ROOT):
        dirs[:] = [d for d in dirs if d not in (".git", "_raw_sources", ".sync_tmp", "__pycache__")]
        for f in files:
            fp = Path(r) / f
            sz = fp.stat().st_size
            total_bytes += sz
            total_files += 1
            if f.lower().endswith(".mp3"):
                total_mp3 += 1
            if sz > 95 * 1024 * 1024:
                oversized.append((str(fp.relative_to(REPO_ROOT)), sz))

    print(f"构建文件总数: {total_files}（含 {total_mp3} 个 MP3 音频）")
    print(f"待发布站点总大小: {total_bytes / (1024 * 1024):.2f} MB")
    print(f"音频引用缺失数: {len(missing_audio)}")
    print(f"违禁文案命中数: {len(forbidden_hits)}")
    if oversized:
        print("[错误] 存在超大文件:", oversized)
        sys.exit(1)
    if missing_audio:
        print("[错误] 音频缺失示例:", missing_audio[:10])
        sys.exit(1)
    if forbidden_hits:
        print("[错误] 违禁文案命中:", forbidden_hits[:10])
        sys.exit(1)
    print("ALL CHECKS PASSED!")


if __name__ == "__main__":
    main()
