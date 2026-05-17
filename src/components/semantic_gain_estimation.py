"""
Semantic Gain (G) estimation using G-Eval (LLM-as-a-judge).

Scores each conversation on a 1–10 scale via chain-of-thought prompting,
then converts to the 1–5 range and normalises to G ∈ [0, 1] via
G = (score_1_5 - 1) / 4, for use as the Information Gain input to G-CoS.

Corresponds to Section 3 (Empirical Analysis) of the paper.
"""

import os
import json
import re
import argparse
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import pandas as pd
import numpy as np

try:
    from openai import OpenAI
    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False
    OpenAI = None  # type: ignore
    print("⚠️ OpenAI not installed: pip install openai")

BASE = Path(__file__).resolve().parents[2]


# ============================================================================
# G-Eval Prompt Template
# ============================================================================

GEVAL_PROMPT = """你将评估一段用户和AI助手的对话。该对话包含多个回合，每回合由用户提问和AI助手回复组成。你的任务是根据对话内容，给出每一轮对话的响应质量评分，并最终给出整个对话的响应质量评分。

我们会用字典格式给出用户和AI助手的交互内容，例如：
交互内容：{{'回合1': {{'用户': 用户的请求1, 'AI助手': AI助手针对请求的回答1}}, '回合2': {{'用户': 用户的请求2, 'AI助手': AI助手针对请求的回答2}}, ...}}。

评分标准：

每回合响应质量（1-10分）：根据AI助手的回复，判断用户的响应质量。考虑以下几个方面：

AI助手的回复是否满足了用户的需求。
AI助手的回复是否清晰、易懂。
AI助手的回复是否具有一定的互动性，保持对话流畅。
回复是否充分解决了用户的问题，是否有助于用户进一步操作或决策。

整个对话响应质量（1-10分）：综合考虑所有回合的表现，给出对整个对话的响应质量评分。此评分反映的是用户在整个对话过程中对AI助手表现的总体满意程度。

评分流程：

仔细阅读每一轮对话： 确保了解每一回合的用户提问和AI助手的回复。
为每一回合打分： 根据AI助手的回答对用户需求的满足程度、清晰度、互动性等方面进行评分，给出1至10分。
最后综合打分： 基于所有回合的表现，给出整个对话的响应质量评分。

重要说明:
- 不要让回答的长度影响你的打分!回答不是越长越好,简洁并且满足上述要求的回答是好的
- 不要因为引用链接格式问题(如[1]、[2]等标记混乱)而降低评分,这些是系统渲染问题,不影响内容质量
- 只关注回答的实质内容,忽略格式排版问题

打分以列表形式给出，列表中的元素依次为每轮对话的响应质量，以及整体响应质量。例如：[8, 8, 7, 8, 8]，表示每轮对话的响应质量分别为8, 8, 7, 8，整体响应质量为8。

请根据上述说明，对以下对话进行评分：
{dialog}
你的打分结果为："""


# ============================================================================
# LLM Judge
# ============================================================================

class GEvalJudge:
    """Lightweight G-Eval wrapper."""
    
    def __init__(self, model: str = "deepseek-chat", api_key: Optional[str] = None, base_url: Optional[str] = None):
        """Initialize the evaluator client."""
        self.model = model
        
        if "deepseek" in model.lower():
            self.api_key = api_key or os.environ.get("DEEPSEEK_API_KEY", "")
            self.base_url = base_url or "https://api.deepseek.com"
        else:
            self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
            self.base_url = base_url or "https://api.openai.com/v1"
        
        if not HAS_OPENAI:
            raise ImportError("Install the openai package: pip install openai")
        
        ClientClass = None
        if callable(OpenAI):
            ClientClass = OpenAI
        else:
            try:
                import openai as _openai_module  # type: ignore
                ClientClass = getattr(_openai_module, "OpenAI", None)
            except Exception:
                ClientClass = None

        if ClientClass is None:
            raise ImportError("OpenAI client is not available; please install or upgrade the 'openai' package so OpenAI is importable and provides an OpenAI client class.")

        self.client = ClientClass(api_key=self.api_key, base_url=self.base_url)
    
    def evaluate(self, dialog: str, max_retries: int = 3) -> float:
        """Score one dialog and map the result to the 1-5 scale."""
        prompt = GEVAL_PROMPT.format(dialog=dialog)
        
        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": "你是一个严格的质量响应评估专家。"},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.3,
                    max_tokens=500
                )
                
                content = response.choices[0].message.content or ""
                score = self._parse_geval_score(content)
                
                score_1_5 = (score - 1) / 9.0 * 4.0 + 1.0
                return np.clip(score_1_5, 1.0, 5.0)
                
            except Exception as e:
                if attempt < max_retries - 1:
                    print(f"  Retry {attempt + 1}/{max_retries}: {e}")
                    time.sleep(2 ** attempt)
                else:
                    print(f"  Evaluation failed: {e}")
                    return 3.0
        
        return 3.0
    
    def _parse_geval_score(self, response: str) -> float:
        """Extract the overall 1-10 score from the model response."""
        list_match = re.search(r'\[([0-9,\s]+)\]', response)
        if list_match:
            scores = [int(s.strip()) for s in list_match.group(1).split(',') if s.strip().isdigit()]
            if scores:
                return float(np.clip(scores[-1], 1, 10))
        
        numbers = re.findall(r'\b([1-9]|10)\b', response)
        if numbers:
            return float(np.clip(int(numbers[-1]), 1, 10))
        
        return 5.0


# ============================================================================
# Dialog Formatting
# ============================================================================

def format_dialog_dict(qa_pairs: List[Tuple[str, str]]) -> str:
    """Format QA pairs as a dialog dictionary string."""
    dialog_dict = {}
    for i, (query, answer) in enumerate(qa_pairs, 1):
        dialog_dict[f'回合{i}'] = {
            '用户': query,
            'AI助手': answer
        }
    return str(dialog_dict)


def extract_qa_pairs(qa_pair_text: str) -> List[Tuple[str, str]]:
    """Extract query-response pairs from qa_pair_text."""
    if pd.isna(qa_pair_text):
        return []
    
    pairs = []
    rounds = re.split(r'\[Round \d+\]', qa_pair_text)
    
    for round_text in rounds:
        if not round_text.strip():
            continue
        
        # Format 1: [Query]...[Answer]
        query_match = re.search(r'\[Query\](.*?)(?=\[Answer\]|\[Round|\Z)', round_text, re.DOTALL)
        answer_match = re.search(r'\[Answer\](.*?)(?=\[Round|\Z)', round_text, re.DOTALL)
        
        if query_match and answer_match:
            query = query_match.group(1).strip()
            answer = answer_match.group(1).strip()
            pairs.append((query, answer))
            continue
        
        # Format 2: Q: ... A: ...
        query_match = re.search(r'(?:^|\n)Q[：:]\s*(.*?)(?=\n[AＡ][：:]|\Z)', round_text, re.DOTALL | re.MULTILINE)
        answer_match = re.search(r'(?:^|\n)[AＡ][：:]\s*(.*?)(?=\n[QＱ][：:]|\[Round|\Z)', round_text, re.DOTALL | re.MULTILINE)
        
        if query_match and answer_match:
            query = query_match.group(1).strip()
            answer = answer_match.group(1).strip()
            pairs.append((query, answer))
    
    return pairs


# ============================================================================
# Batch Processing
# ============================================================================

def process_dataset(
    data_path: str,
    output_path: str,
    model: str = "deepseek-chat",
    max_samples: Optional[int] = None,
    resume: bool = True
):
    """Run G-Eval over a dataset and save per-session scores."""
    print("=" * 70)
    print("G-Eval Baseline Evaluation")
    print("=" * 70)
    print(f"Model: {model}")
    print(f"Loading data from {data_path}")
    
    df = pd.read_csv(data_path)
    
    # Filter BingChat rows when the column is available.
    if 'data_source' in df.columns:
        is_pure_bingchat = (df['data_source'] == 'bingchat').all()
        if is_pure_bingchat:
            print(f"✅ Detected pure BingChat dataset")
        else:
            original_len = len(df)
            df = df[df['data_source'] == 'bingchat'].reset_index(drop=True)
            print(f"✅ Filtered BingChat: {len(df)}/{original_len} samples")
    else:
        print(f"⚠️ No data_source column, assuming all samples are valid")
    
    print(f"Samples: {len(df)}")
    
    if max_samples:
        df = df.head(max_samples)
        print(f"Limited to {max_samples} samples")
    
    # Load existing results when resuming.
    existing_results = []
    start_idx = 0
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    if resume and os.path.exists(output_path):
        with open(output_path, 'r', encoding='utf-8') as f:
            existing_results = json.load(f)
        start_idx = len(existing_results)
        print(f"Resuming from index {start_idx}")
    
    # Initialize the evaluator.
    judge = GEvalJudge(model=model)
    results = existing_results.copy()
    
    # Process each sample.
    for idx in range(start_idx, len(df)):
        row = df.iloc[idx]
        print(f"\nProcessing {idx+1}/{len(df)}...")
        
        # Extract QA pairs.
        qa_pairs = extract_qa_pairs(row.get('qa_pair_text', ''))
        
        if not qa_pairs:
            # Fall back to alternative columns.
            query = row.get('query', row.get('initial_query', ''))
            response = row.get('response', row.get('final_response', ''))
            if query and response:
                qa_pairs = [(str(query), str(response))]
        
        if not qa_pairs:
            print(f"  ⚠️ No QA pairs found")
            results.append({
                "index": idx,
                "geval_score": 3.0,
                "satisfaction_true": row.get('satisfaction', None),
                "error": "no_qa_pairs"
            })
            continue
        
        # Format the dialog.
        dialog = format_dialog_dict(qa_pairs)
        
        # Cap prompt length.
        if len(dialog) > 8000:
            dialog = dialog[:8000] + "..."
        
        try:
            # Run G-Eval.
            score = judge.evaluate(dialog)
            
            results.append({
                "index": idx,
                "geval_score": float(score),
                "satisfaction_true": row.get('satisfaction', None)
            })
            
            print(f"  G-Eval Score: {score:.2f}")
            
        except Exception as e:
            print(f"  ❌ Error: {e}")
            results.append({
                "index": idx,
                "geval_score": 3.0,
                "satisfaction_true": row.get('satisfaction', None),
                "error": str(e)
            })
        
        # Save periodic checkpoints.
        if (idx + 1) % 10 == 0:
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            print(f"  💾 Saved checkpoint")
        
        # Rate limiting.
        time.sleep(1)
    
    # Final save.
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n✅ Results saved to {output_path}")
    return results


def compute_metrics(scores_path: str, data_path: str):
    """Compute evaluation metrics from saved scores."""
    from scipy.stats import pearsonr, spearmanr
    from sklearn.metrics import mean_squared_error, accuracy_score
    
    print("\n" + "=" * 70)
    print("Computing Metrics")
    print("=" * 70)
    
    # Load saved scores.
    with open(scores_path, 'r', encoding='utf-8') as f:
        scores = json.load(f)
    
    # Load source data.
    df = pd.read_csv(data_path)
    
    # Apply the same BingChat filter as in process_dataset.
    if 'data_source' in df.columns:
        is_pure_bingchat = (df['data_source'] == 'bingchat').all()
        if not is_pure_bingchat:
            df = df[df['data_source'] == 'bingchat'].reset_index(drop=True)
    
    # Align both arrays to the same length.
    n_samples = min(len(scores), len(df))
    # Convert to a NumPy float array to avoid pandas ExtensionArray methods missing (e.g., .mean)
    y_true = df['satisfaction'].to_numpy(dtype=float)[:n_samples]
    y_pred = np.array([s.get('geval_score', 3.0) for s in scores[:n_samples]])
    y_pred = np.clip(y_pred, 1, 5)
    
    # Compute metrics.
    pcc, _ = pearsonr(y_true, y_pred)
    scc, _ = spearmanr(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    
    # Compute rounded-label accuracy.
    y_cls = np.round(y_pred).astype(int)
    y_cls = np.clip(y_cls, 1, 5)
    acc = accuracy_score(y_true.astype(int), y_cls)
    
    # Print summary metrics.
    print(f"\nG-Eval Performance:")
    print(f"  Samples: {n_samples}")
    print(f"  PCC (Pearson):  {pcc:.4f}")
    print(f"  SCC (Spearman): {scc:.4f}")
    print(f"  MSE:            {mse:.4f}")
    print(f"  ACC:            {acc:.4f}")
    
    # Print prediction distribution.
    print(f"\nPrediction Distribution:")
    print(f"  Mean:  {y_pred.mean():.2f}")
    print(f"  Std:   {y_pred.std():.2f}")
    print(f"  Range: [{y_pred.min():.1f}, {y_pred.max():.1f}]")
    
    print(f"\nTrue Distribution:")
    print(f"  Mean:  {y_true.mean():.2f}")
    print(f"  Std:   {y_true.std():.2f}")
    
    return {
        'pcc': pcc,
        'scc': scc,
        'mse': mse,
        'acc': acc,
        'n_samples': n_samples
    }


def main():
    parser = argparse.ArgumentParser(description='G-Eval Baseline for Satisfaction Evaluation')
    parser.add_argument('--data', type=str,
        default=str(BASE / 'data' / 'behavior_sessions.csv'))
    parser.add_argument('--output', type=str,
                        default=str(BASE / 'outputs' / 'semantic_gain_scores.json'),
                        help='Output JSON file path')
    parser.add_argument('--model', type=str, default='deepseek-chat',
                        help='Model to use: deepseek-chat (requires DEEPSEEK_API_KEY), gpt-4o (requires OPENAI_API_KEY), etc.')
    parser.add_argument('--max-samples', type=int, default=None,
                        help='Limit number of samples to process')
    parser.add_argument('--no-resume', action='store_true',
                        help='Do not resume from existing results')
    parser.add_argument('--compute-only', action='store_true',
                        help='Only compute metrics from existing results')
    
    args = parser.parse_args()
    
    if args.compute_only:
        compute_metrics(args.output, args.data)
    else:
        process_dataset(
            args.data, 
            args.output,
            model=args.model,
            max_samples=args.max_samples,
            resume=not args.no_resume
        )
        compute_metrics(args.output, args.data)


if __name__ == '__main__':
    main()
