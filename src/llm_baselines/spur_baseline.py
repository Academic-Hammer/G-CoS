"""
SPUR baseline for GenIR user satisfaction evaluation.

Scores conversations using separate satisfaction and dissatisfaction rubrics.
Each rubric item is judged Y/N with an impact score (1–10); the final
1–5 satisfaction estimate is computed via a bounded linear combination.

Corresponds to the SPUR baseline in Table 3 of the paper.
Reference: Lin et al. (2024).
"""

import os
import json
import re
import argparse
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Type
import pandas as pd
import numpy as np

requests: Any = None
OpenAI: Optional[Type[Any]] = None
HAS_REQUESTS = False
HAS_OPENAI = False

try:
    import requests as _requests
    requests = _requests
    HAS_REQUESTS = True
except Exception:
    requests = None
    HAS_REQUESTS = False

try:
    import importlib
    _openai = importlib.import_module("openai")
    OpenAI = getattr(_openai, "OpenAI", None)
    HAS_OPENAI = OpenAI is not None
except Exception:
    HAS_OPENAI = False

BASE = Path(__file__).resolve().parents[2]


# ============================================================================
# 1. SPUR Rubrics
# ============================================================================

CHINESE_SAT_RUBRICS = """
1. 任务成功 (Task Success)|用户的核心问题得到了直接、准确且完整的解决。
2. 有用性 (Helpfulness)|AI提供了对用户真正有价值的信息、建议或解决方案。
3. 效率性 (Efficiency)|AI直奔主题，回答简洁高效，没有不必要的冗余。
4. 连贯性 (Coherence)|回答逻辑清晰，与对话上下文保持一致，易于理解。
5. 明确满意 (Explicit Satisfaction)|用户明确表达了感谢、赞扬或认可（如"谢谢"、"太棒了"、"很有帮助"）。
"""

CHINESE_DSAT_RUBRICS = """
1. 答非所问 (Irrelevance)|AI的回答与用户的真实意图无关，或未能解决用户的具体问题。
2. 信息错误 (Factual Error)|AI提供了事实性错误、误导性信息或编造的内容（幻觉）。
3. 重复冗余 (Repetition)|用户不得不重复相同的问题，或AI重复提供相同的无效回答。
4. 负面情绪 (Frustration)|用户表达了困惑、沮丧、愤怒或讽刺（如"不对"、"你听不懂吗"、"没用"）。
5. 任务失败 (Task Failure)|对话结束时用户的核心问题仍未解决，或用户直接放弃。
"""

SPUR_PROMPT_TEMPLATE = """# 角色设定
你是一位专业的对话系统质量评估专家。你的任务是基于给定的"评分标准 (Rubrics)"，评估用户对 AI 助手的满意度。

# 评分标准说明
- 每个标准包含一个"编号"、"名称"和"判断规则"。
- 请仔细阅读对话历史，重点关注用户的反馈和反应。
- 如果某条规则适用（即对话中明确出现了该情况），请标记为 Y (Yes)，并给出 **1-10 的影响分 (Impact Score)**：
    - 1-3分：轻微影响，仅有微弱体现
    - 4-6分：中等影响，有明确体现
    - 7-10分：强烈影响，显著决定了用户的最终感受
- 如果某条规则不适用，请标记为 N (No)，影响分记为 0。

# 满意度标准 (SATISFACTION RUBRICS)
{sat_rubrics}

# 不满意度标准 (DISSATISFACTION RUBRICS)
{dsat_rubrics}

# 待评估对话
{dialog}

# 评估要求
1. 仔细阅读对话，重点关注用户的最后几轮反馈
2. 对每一条标准（满意度 1-5，不满意度 1-5）判断是否触发
3. 仅对触发的项目打分 (1-10)，未触发的项目 impact_score 必须为 0
4. 请直接输出 JSON，不要包含任何其他文字或 Markdown 代码块标记

# 输出格式（严格遵守）
{{
  "satisfaction_scores": {{
    "1_task_success": {{ "applied": "Y/N", "impact_score": 0-10 }},
    "2_helpfulness": {{ "applied": "Y/N", "impact_score": 0-10 }},
    "3_efficiency": {{ "applied": "Y/N", "impact_score": 0-10 }},
    "4_coherence": {{ "applied": "Y/N", "impact_score": 0-10 }},
    "5_explicit_satisfaction": {{ "applied": "Y/N", "impact_score": 0-10 }}
  }},
  "dissatisfaction_scores": {{
    "1_irrelevance": {{ "applied": "Y/N", "impact_score": 0-10 }},
    "2_factual_error": {{ "applied": "Y/N", "impact_score": 0-10 }},
    "3_repetition": {{ "applied": "Y/N", "impact_score": 0-10 }},
    "4_frustration": {{ "applied": "Y/N", "impact_score": 0-10 }},
    "5_task_failure": {{ "applied": "Y/N", "impact_score": 0-10 }}
  }}
}}
"""


# ============================================================================
# 2. SPUR Score Calculator (Logic Optimized)
# ============================================================================

class SPURScoreCalculator:
    """Strict SPUR score calculator."""
    
    # A higher saturation point prevents a few strong signals from maxing out the score.
    SATURATION_POINT = 32.0  
    
    BASE_SCORE = 2.8
    
    MAX_SAT_BONUS = 2.2
    
    MAX_DSAT_PENALTY = 2.8
    
    @classmethod
    def calculate(cls, sat_scores: Dict, dsat_scores: Dict) -> Dict:
        sat_triggered = []
        dsat_triggered = []
        sat_total = 0
        dsat_total = 0
        
        for key, val in sat_scores.items():
            if isinstance(val, dict) and str(val.get("applied", "N")).upper().startswith("Y"):
                impact = float(val.get("impact_score", 0))
                if impact > 0:
                    sat_triggered.append(key)
                    sat_total += impact
        
        for key, val in dsat_scores.items():
            if isinstance(val, dict) and str(val.get("applied", "N")).upper().startswith("Y"):
                impact = float(val.get("impact_score", 0))
                if impact > 0:
                    dsat_triggered.append(key)
                    dsat_total += impact
        
        sat_multiplier = 1.0
        sat_count = len(sat_triggered)
        
        if sat_count <= 3:
            sat_multiplier = 0.7
        
        sat_ratio = min(sat_total / cls.SATURATION_POINT, 1.0)
        dsat_ratio = min(dsat_total / cls.SATURATION_POINT, 1.0)
        
        sat_contribution = sat_ratio * cls.MAX_SAT_BONUS * sat_multiplier
        dsat_penalty = dsat_ratio * cls.MAX_DSAT_PENALTY
        
        raw_score = cls.BASE_SCORE + sat_contribution - dsat_penalty
        
        if sat_total == 0 and dsat_total == 0:
            raw_score = 3.0
            
        final_score = max(1.0, min(5.0, raw_score))
        
        total_signals = len(sat_triggered) + len(dsat_triggered)
        conflict = min(sat_total, dsat_total) / max(sat_total + dsat_total, 1)
        confidence = min(1.0, total_signals / 4.0) * (1 - conflict * 0.5)
        
        return {
            "score": round(final_score, 3),
            "sat_total": sat_total,
            "dsat_total": dsat_total,
            "sat_triggered": sat_triggered,
            "dsat_triggered": dsat_triggered,
            "sat_count": sat_count,
            "dsat_count": len(dsat_triggered),
            "confidence": round(confidence, 3)
        }


# ============================================================================
# 3. LLM Judge Class
# ============================================================================

class LLMJudge:
    def __init__(self, model: str = "deepseek-chat"):
        self.model = model
        self.client: Any = None
        ml = model.lower()

        if "deepseek" in ml:
            if not HAS_REQUESTS:
                raise ImportError("requests required for deepseek")
            self.provider = "deepseek"
        elif "gpt" in ml or "o1" in ml:
            if not HAS_OPENAI or OpenAI is None:
                raise ImportError("OpenAI required")
            self.client = OpenAI()
            self.provider = "openai"
        else:
            if HAS_OPENAI and OpenAI is not None:
                self.client = OpenAI()
                self.provider = "openai"
            else:
                raise ValueError(f"Unknown provider: {model}")
    
    def _call_llm(self, prompt: str, max_retries: int = 3) -> str:
        for attempt in range(max_retries):
            try:
                if self.provider == "openai":
                    response = self.client.chat.completions.create(
                        model=self.model,
                        messages=[{"role": "system", "content": "You are an expert evaluator. Respond with JSON only."},
                                  {"role": "user", "content": prompt}],
                        temperature=0.0, max_tokens=2000
                    )
                    return response.choices[0].message.content
                elif self.provider == "deepseek":
                    api_key = os.environ.get("DEEPSEEK_API_KEY", "")
                    if not api_key:
                        raise RuntimeError("DEEPSEEK_API_KEY not set")
                    url = "https://api.deepseek.com/v1/chat/completions"
                    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
                    payload = {
                        "model": self.model,
                        "messages": [
                            {"role": "system", "content": "You are an expert evaluator. Respond with JSON only."},
                            {"role": "user", "content": prompt}
                        ],
                        "temperature": 0.0,
                        "max_tokens": 2000,
                        "top_p": 1.0
                    }
                    resp = requests.post(url, headers=headers, json=payload, timeout=120)
                    resp.raise_for_status()
                    return resp.json()["choices"][0]["message"]["content"]
            except Exception as e:
                print(f"  Retry {attempt+1}/{max_retries}: {e}")
                time.sleep(1)
        return ""

    def evaluate_spur(self, dialog: str) -> Dict:
        prompt = SPUR_PROMPT_TEMPLATE.format(
            sat_rubrics=CHINESE_SAT_RUBRICS.strip(),
            dsat_rubrics=CHINESE_DSAT_RUBRICS.strip(),
            dialog=dialog
        )
        response = self._call_llm(prompt)
        return self._parse_spur_response(response)

    def _parse_spur_response(self, response: str) -> Dict:
        default = {"spur": 3.0, "sat_count": 0, "dsat_count": 0, "parse_error": "failed"}
        if not response: return default
        
        try:
            cleaned = re.sub(r'^```json\s*|```\s*$', '', response.strip())
            json_match = re.search(r'\{.*\}', cleaned, re.DOTALL)
            if not json_match: return default
            
            data = json.loads(json_match.group(0))
            result = SPURScoreCalculator.calculate(
                data.get("satisfaction_scores", {}),
                data.get("dissatisfaction_scores", {})
            )
            return {"spur": result["score"], **result}
        except Exception as e:
            return {**default, "parse_error": str(e)}


# ============================================================================
# 4. Processing Functions
# ============================================================================

def format_dialog(qa_pairs):
    return "\n".join([f"[回合 {i+1}]\n用户: {q}\nAI: {a}\n" for i, (q, a) in enumerate(qa_pairs)])

def extract_qa(text):
    if pd.isna(text): return []
    pairs = []
    rounds = re.split(r'\[Round \d+\]', str(text))
    for r in rounds:
        q = re.search(r'\[Query\](.*?)(?=\[Answer\]|\[Round|\Z)', r, re.DOTALL)
        a = re.search(r'\[Answer\](.*?)(?=\[Round|\Z)', r, re.DOTALL)
        if q and a: pairs.append((q.group(1).strip(), a.group(1).strip()))
    if not pairs:
        matches = re.findall(r'(?:^|\n)[QＱ][：:]\s*(.*?)\n[AＡ][：:]\s*(.*?)(?=\n[QＱ]|$)', str(text), re.DOTALL)
        pairs = [(q.strip(), a.strip()) for q, a in matches]
    return pairs

def process_dataset(data_path, output_path, model, max_samples, resume):
    print(f"Loading {data_path}...")
    df = pd.read_csv(data_path)
    if 'data_source' in df.columns: df = df[df['data_source'] == 'bingchat'].reset_index(drop=True)
    if max_samples: df = df.head(max_samples)
    
    results = []
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    if resume and os.path.exists(output_path):
        with open(output_path, 'r') as f: results = json.load(f)
        print(f"Resumed from {len(results)}")
    
    judge = LLMJudge(model=model)
    
    for idx in range(len(results), len(df)):
        row = df.iloc[idx]
        print(f"Processing {idx+1}/{len(df)}...", end="\r")
        
        qa_pairs = extract_qa(row.get('qa_pair_text', ''))
        if not qa_pairs and row.get('query'): qa_pairs = [(str(row['query']), str(row['response']))]
        
        if not qa_pairs:
            results.append({"index": idx, "spur": 3.0, "error": "no_qa"})
            continue
            
        dialog = format_dialog(qa_pairs)[:8000]
        res = judge.evaluate_spur(dialog)
        res.update({"index": idx, "satisfaction_true": row.get('satisfaction')})
        results.append(res)
        
        # Emit a stable progress marker for long runs.
        print(f"\n[Sample {idx}] Score: {res.get('spur', 0):.2f} - Enough thinking")

        if (idx+1) % 10 == 0:
            with open(output_path, 'w') as f: json.dump(results, f, indent=2, ensure_ascii=False)
            
    with open(output_path, 'w') as f: json.dump(results, f, indent=2, ensure_ascii=False)
    return results

def compute_metrics(scores_path, data_path):
    with open(scores_path, 'r') as f: scores = json.load(f)
    df = pd.read_csv(data_path)
    if 'data_source' in df.columns: df = df[df['data_source'] == 'bingchat'].reset_index(drop=True)
    
    min_len = min(len(df), len(scores))
    y_true = df['satisfaction'].values[:min_len]
    y_pred = np.clip([s.get('spur', 3.0) for s in scores[:min_len]], 1, 5)
    
    mask = ~np.isnan(y_true)
    from scipy.stats import pearsonr, spearmanr
    from sklearn.metrics import mean_squared_error, accuracy_score
    
    pcc = pearsonr(y_true[mask], y_pred[mask])[0]
    scc = spearmanr(y_true[mask], y_pred[mask])[0]
    acc = accuracy_score(y_true[mask].astype(int), np.round(y_pred[mask]).astype(int))
    
    print(f"\nFinal Metrics (N={sum(mask)}):")
    print(f"PCC: {pcc:.4f} | SCC: {scc:.4f} | MSE: {mean_squared_error(y_true[mask], y_pred[mask]):.4f} | ACC: {acc:.4f}")
    
    print("Distribution:")
    for i in range(1, 6):
        print(f"Score {i}: {np.sum(np.round(y_pred[mask])==i)} ({np.mean(np.round(y_pred[mask])==i)*100:.1f}%)")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default=str(BASE / 'data' / 'behavior_sessions.csv'))
    parser.add_argument('--output', default=str(BASE / 'outputs' / 'spur_scores.json'))
    parser.add_argument('--model', default='deepseek-chat')
    parser.add_argument('--compute-only', action='store_true')
    parser.add_argument('--max-samples', type=int)
    parser.add_argument('--no-resume', action='store_true')
    args = parser.parse_args()
    
    if args.compute_only:
        compute_metrics(args.output, args.data)
    else:
        process_dataset(args.data, args.output, args.model, args.max_samples, not args.no_resume)
        compute_metrics(args.output, args.data)

if __name__ == '__main__':
    main()
