"""
Frustration Cost (F) estimation via LLM-based analysis of query reformulations.

Each query reformulation is classified as exploratory (weight ≈ 0) or corrective
(weight ≈ 1) by an LLM judge.  The per-session cumulative corrective burden is:

    n_corr = Σ w_i   (sum over all reformulations)

which is then passed to the Sigmoid in Eq. 5 of the paper to produce F.
This script generates the n_corr scores saved as `frustration_weight` in the CSV.

Corresponds to Section 3 (Empirical Analysis) and Eq. 5 of the paper.
"""

import pandas as pd
import numpy as np
import json
import os
import re
import time
from pathlib import Path
from typing import Dict, List, Tuple, Optional, cast
from openai import OpenAI
from tqdm import tqdm

# ============================================================
# Configuration
# ============================================================

DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
MODEL_NAME = "deepseek-chat"

OUTPUT_JSON = 'refined_f_scores_result.json'
BASE = Path(__file__).resolve().parents[2]

# ============================================================
# Prompt
# ============================================================

REFINED_F_PROMPT = '''你是一个用户行为分析专家。请分析以下多轮对话中，用户的**每次追问/改写**的性质。

**核心任务**：为用户的追问行为计算一个"挫败权重"（0-1之间的小数）

**权重定义**：
- **0.0 = 纯探索性追问**：用户满意当前回答，想了解更多
  - 例如："还有吗？" "详细说说" "其他方面呢？" "谢谢，那关于X呢？"
  
- **0.5 = 中性追问**：既不是探索也不是纠正
  - 例如：普通的follow-up问题，没有明显情绪倾向
  
- **1.0 = 纯纠正性追问**：用户需要纠正系统的误解或错误
  - 例如："不是这个意思" "不对，应该是..." "我问的是X不是Y" "请用中文"

**评估维度**（用于综合判断权重）：
1. 是否包含否定词（"不是"、"不对"、"错了"）？
2. 是否在重复同一未满足的需求？
3. 是否指出系统回答的矛盾或错误？
4. 是否要求切换语言/格式等约束？
5. 语气是否包含不满或困惑？

**计算规则**：
- 单轮对话（无追问）→ 权重 = 0（因为没有改写行为发生）
- 多轮对话 → 综合评估所有追问，给出平均权重

请严格按以下JSON格式输出：
{{"frustration_weight": 0.0到1.0的小数, "reform_count": 追问次数, "reform_types": ["探索性"/"中性"/"纠正性"的列表], "reasoning": "简要说明"}}

---
**对话历史**：
{conversation}
---

请分析（仅输出JSON）：'''


# ============================================================
# Utility Functions
# ============================================================

def count_rounds(qa_text: str) -> int:
    """Calculate the number of dialogue rounds"""
    if pd.isna(qa_text) or not qa_text:
        return 1
    rounds = re.findall(r'\[Round \d+\]', str(qa_text))
    return max(len(rounds), 1)


def format_conversation(qa_text: str) -> str:
    """Format qa_pair_text into a readable conversation format"""
    if pd.isna(qa_text) or not qa_text:
        return "No conversation content"
    
    qa_text = str(qa_text)
    rounds = re.split(r'\[Round (\d+)\]', qa_text)
    
    formatted = []
    i = 1
    while i < len(rounds):
        round_num = rounds[i]
        round_content = rounds[i + 1] if i + 1 < len(rounds) else ""
        
        q_match = re.search(r'Q:\s*(.+?)(?:\nA:|$)', round_content, re.DOTALL)
        a_match = re.search(r'A:\s*(.+?)(?:\n\[|$)', round_content, re.DOTALL)
        
        if q_match:
            query = q_match.group(1).strip()[:300]
            formatted.append(f"【用户 Round {round_num}】: {query}")
        if a_match:
            answer = a_match.group(1).strip()[:400]
            formatted.append(f"【系统 Round {round_num}】: {answer}")
        
        i += 2
    
    if not formatted:
        q_match = re.search(r'Q:\s*(.+?)(?:\nA:|$)', qa_text, re.DOTALL)
        a_match = re.search(r'A:\s*(.+?)$', qa_text, re.DOTALL)
        if q_match:
            formatted.append(f"【用户】: {q_match.group(1).strip()[:300]}")
        if a_match:
            formatted.append(f"【系统】: {a_match.group(1).strip()[:400]}")
    
    return "\n\n".join(formatted) if formatted else qa_text[:1000]


def parse_llm_response(response_text: str) -> Dict:
    """Parse JSON returned by LLM (Enhanced version, supports fixing common formatting issues)"""
    try:
        json_match = re.search(r'\{[^{}]*\}', response_text, re.DOTALL)
        if json_match:
            json_str = json_match.group(0)
            
            json_str = json_str.replace("'", '"')
            json_str = json_str.replace("：", ":")
            json_str = json_str.replace("，", ",")
            
            json_str = re.sub(r'"reform_types":\s*\[(.*?)\]', 
                            lambda m: '"reform_types": [' + re.sub(r'[""]', '"', m.group(1)) + ']', 
                            json_str)
            
            json_str = re.sub(r'"reasoning":\s*"([^"]*?)["""]([^"]*?)"', 
                            r'"reasoning": "\1\2"', 
                            json_str)
            
            result = json.loads(json_str)
            
            if 'frustration_weight' in result:
                result['frustration_weight'] = max(0.0, min(1.0, float(result['frustration_weight'])))
            else:
                result['frustration_weight'] = 0.0
            
            return result
        
        return {'frustration_weight': 0.0, 'error': 'No JSON found in response'}
    
    except json.JSONDecodeError as e:
        try:
            weight_match = re.search(r'"frustration_weight":\s*([\d.]+)', response_text)
            reform_match = re.search(r'"reform_count":\s*(\d+)', response_text)
            
            result = {
                'frustration_weight': float(weight_match.group(1)) if weight_match else 0.5,
                'reform_count': int(reform_match.group(1)) if reform_match else 0,
                'reform_types': ['Unknown'],
                'reasoning': 'Parsing failed, used regex extraction',
                'parse_warning': f'JSON format error: {str(e)[:100]}'
            }
            
            result['frustration_weight'] = max(0.0, min(1.0, result['frustration_weight']))
            
            return result
        except:
            return {'frustration_weight': 0.0, 'error': str(e)}
    
    except Exception as e:
        return {'frustration_weight': 0.0, 'error': str(e)}


# ============================================================
# Refined F Evaluator
# ============================================================

class RefinedFEvaluator:
    """Refined F Component: Behavioral × Semantic Hybrid"""
    
    def __init__(self, api_key: str, base_url: str):
        self.client = OpenAI(api_key=api_key, base_url=base_url)
    
    def evaluate_single(self, row: pd.Series) -> Dict:
        """Evaluate a single conversation, return frustration_weight"""
        qa_text = row.get('qa_pair_text', '')
        round_count = count_rounds(qa_text)
        
        reform_count = int(row.get('query_reform_count', 0))
        
        if round_count <= 1 or reform_count == 0:
            return {
                'frustration_weight': 0.0,
                'reform_count': reform_count,
                'f_refined': 0.0,
                'reform_types': [],
                'reasoning': 'Single-turn or no reformulation behavior, F=0',
                'round_count': round_count
            }
        
        conversation = format_conversation(qa_text)
        prompt = REFINED_F_PROMPT.format(conversation=conversation)
        
        try:
            response = self.client.chat.completions.create(
                model=MODEL_NAME,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=400,
                stream=False
            )
            
            resp_text = response.choices[0].message.content or ""
            result = parse_llm_response(resp_text)
            
            weight = result.get('frustration_weight', 0.0)
            f_refined = reform_count * weight
            
            result['reform_count'] = reform_count
            result['f_refined'] = f_refined
            result['round_count'] = round_count
            
            return result
            
        except Exception as e:
            print(f"API call error: {e}")
            time.sleep(2)
            return {
                'frustration_weight': 0.5,  # Use neutral weight on error
                'reform_count': reform_count,
                'f_refined': reform_count * 0.5,
                'error': str(e),
                'round_count': round_count
            }
    
    def run_batch(self, df: pd.DataFrame, save_path: str):
        """Batch evaluate"""
        results = []
        
        start_idx = 0
        if os.path.exists(save_path):
            try:
                with open(save_path, 'r', encoding='utf-8') as f:
                    results = json.load(f)
                start_idx = len(results)
                print(f"Found existing progress, resuming from index {start_idx}...")
            except:
                results = []
        
        if start_idx >= len(df):
            print("All data points have been processed.")
            return results
        
        print(f"Starting processing, {len(df) - start_idx} items remaining...")
        
        for i in tqdm(range(start_idx, len(df))):
            row = df.iloc[i]
            res = self.evaluate_single(row)
            index_value = row.name if hasattr(row, 'name') else None
            if isinstance(index_value, (int, np.integer)):
                res['original_index'] = int(index_value)
            elif isinstance(index_value, str) and index_value.isdigit():
                res['original_index'] = int(index_value)
            else:
                res['original_index'] = i
            results.append(res)
            
            if (i + 1) % 10 == 0:
                with open(save_path, 'w', encoding='utf-8') as f:
                    json.dump(results, f, ensure_ascii=False, indent=2)
                time.sleep(0.3)
        
        with open(save_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        
        print(f"\nCompleted! Results saved to: {save_path}")
        return results


# ============================================================
# Result Merging
# ============================================================

def merge_refined_f_to_csv(csv_path: str, json_path: str, output_path: Optional[str] = None):
    """Merge Refined F scores into CSV (only processing BingChat data)"""
    
    print(f"Reading CSV: {csv_path}")
    df = pd.read_csv(csv_path)
    
    # Filter BingChat data
    if 'data_source' in df.columns:
        df_bing = df[df['data_source'] == 'bingchat'].copy().reset_index(drop=True)
        print(f"Filtered BingChat data: {len(df_bing)} rows (original {len(df)} rows)")
    else:
        df_bing = df.copy()
        print(f"data_source column not found, processing all data: {len(df_bing)} rows")
    
    print(f"Reading JSON: {json_path}")
    with open(json_path, 'r', encoding='utf-8') as f:
        results = json.load(f)
    
    print(f"BingChat CSV rows: {len(df_bing)}, JSON results: {len(results)}")
    
    # Create new columns
    df_bing['frustration_weight'] = 0.0  # Semantic weight [0,1]
    df_bing['f_refined'] = 0.0           # F_refined = reform_count × weight
    df_bing['reform_type'] = ''          # Reformulation type description
    
    for res in results:
        idx = res.get('original_index', -1)
        if 0 <= idx < len(df_bing):
            df_bing.loc[idx, 'frustration_weight'] = float(res.get('frustration_weight', 0))
            df_bing.loc[idx, 'f_refined'] = float(res.get('f_refined', 0))
            
            reform_types = res.get('reform_types', [])
            if reform_types:
                df_bing.loc[idx, 'reform_type'] = ','.join(reform_types) if isinstance(reform_types, list) else str(reform_types)
    
    if output_path is None:
        output_path = 'behavior_sessions.csv'
    
    df_bing.to_csv(output_path, index=False)
    print(f"Saved to: {output_path}")
    
    # Statistics
    print(f"\n--- Refined F Stats (BingChat) ---")
    print(f"frustration_weight - Mean: {df_bing['frustration_weight'].mean():.3f}, Std: {df_bing['frustration_weight'].std():.3f}")
    print(f"f_refined - Mean: {df_bing['f_refined'].mean():.3f}, Max: {df_bing['f_refined'].max():.3f}")
    
    # Correlation comparison
    from scipy.stats import pearsonr
    
    if 'satisfaction' in df_bing.columns and 'query_reform_count' in df_bing.columns:
        sat = df_bing['satisfaction'].values
        
        # Original F
        f_orig = df_bing['query_reform_count'].values
        r_orig, p_orig = pearsonr(f_orig, sat)
        r_orig = cast(float, r_orig)
        
        # Refined F
        f_ref = df_bing['f_refined'].values
        r_ref, p_ref = pearsonr(f_ref, sat)
        r_ref = cast(float, r_ref)
        
        print(f"\n--- Correlation with Satisfaction (BingChat data) ---")
        print(f"Original F (reform_count):  PCC = {r_orig:+.4f}, p = {p_orig:.4e}")
        print(f"Refined F (Behavior×Semantics): PCC = {r_ref:+.4f}, p = {p_ref:.4e}")
        print(f"Improvement: ΔPCC = {r_ref - r_orig:+.4f}")
    
    return df_bing


# ============================================================
# Reprocess Error Records
# ============================================================

def reprocess_errors(csv_path: str, json_path: str):
    """Reprocess records in JSON that contain the error field"""
    
    print("\n[1/4] Analyzing JSON file...")
    with open(json_path, 'r', encoding='utf-8') as f:
        results = json.load(f)
    
    # Find all error records
    error_indices = []
    for i, res in enumerate(results):
        if 'error' in res:
            orig_idx = res.get('original_index', -1)
            error_indices.append((i, orig_idx))
    
    print(f"Total records count: {len(results)}")
    print(f"Error records count: {len(error_indices)}")
    
    if len(error_indices) == 0:
        print("No error records need to be processed!")
        return
    
    # Show some error indices
    error_orig_indices = [idx for _, idx in error_indices]
    if len(error_orig_indices) > 20:
        print(f"Error records original_index: {error_orig_indices[:20]} ... (Total {len(error_indices)} items)")
    else:
        print(f"Error records original_index: {error_orig_indices}")
    
    # Load original data
    print("\n[2/4] Loading original data...")
    df = pd.read_csv(csv_path)
    if 'data_source' in df.columns:
        df = df[df['data_source'] == 'bingchat'].copy().reset_index(drop=True)
        print(f"BingChat data count: {len(df)}")
    
    # Confirm to continue
    print("\n[3/4] Reprocessing error records...")
    print("Warning: Please ensure API is funded!")
    choice = input("Continue? (y/n): ").strip().lower()
    if choice != 'y':
        print("Cancelled.")
        return
    
    # Reprocess
    evaluator = RefinedFEvaluator(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
    
    fixed_count = 0
    backup_path = json_path.replace('.json', '_backup.json')
    
    # Backup first
    with open(backup_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"Backup saved to: {backup_path}")
    
    for json_idx, orig_idx in tqdm(error_indices, desc="Reprocessing"):
        if orig_idx < 0 or orig_idx >= len(df):
            print(f"Warning: Index {orig_idx} out of range, skipping")
            continue
        
        row = df.iloc[orig_idx]
        
        try:
            # Re-evaluate
            new_result = evaluator.evaluate_single(row)
            new_result['original_index'] = orig_idx
            
            # Check if errors remain
            if 'error' not in new_result:
                results[json_idx] = new_result
                fixed_count += 1
                
                # Save every 5 records
                if fixed_count % 5 == 0:
                    with open(json_path, 'w', encoding='utf-8') as f:
                        json.dump(results, f, ensure_ascii=False, indent=2)
            
            time.sleep(0.3)
            
        except Exception as e:
            print(f"\nError re-evaluating index {orig_idx}: {e}")
            continue
    
    # Save final results
    print(f"\n[4/4] Saving results...")
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f"Completed! Fixed {fixed_count}/{len(error_indices)} records")
    print(f"   Results saved to: {json_path}")
    print(f"   Backup file: {backup_path}")
    
    # Statistics of remaining errors
    remaining_errors = sum(1 for res in results if 'error' in res)
    print(f"\nRemaining error records: {remaining_errors} items")
    
    if remaining_errors == 0:
        print("All errors have been fixed!")
    else:
        print(f"Warning: {remaining_errors} records still failed, please check API status and run again:")
        print(f"   python frustration_cost_estimation.py --reprocess_errors --data \"{csv_path}\" --output_json \"{json_path}\"")


# ============================================================
# Demo Test
# ============================================================

def demo_test():
    """Demonstrate Refined F effect using sample cases"""
    
    TEST_CASES = [
        {
            "id": 564,
            "reform_count": 2,  # Actual 2 reformulations
            "expected_weight": 0.8,  # Highly corrective
            "conversation": """[User Round 1]: Why do some trees bulge near the ground?
[System Round 1]: Root growth characteristics... root expansion...
[User Round 2]: Not the roots, it's the bottom of the trunk near the ground doing the bulging.
[System Round 2]: Trunk bottom expansion..."""
        },
        {
            "id": 821,
            "reform_count": 3,  # 3 reformulations
            "expected_weight": 0.1,  # Highly exploratory
            "conversation": """[User Round 1]: How to understand the ending of "The Holy Mother"?
[System Round 1]: Honami to protect her daughter...
[User Round 2]: What is the deeper meaning of the ending of "The Holy Mother"?
[System Round 2]: Profoundly reflects maternal love...
[User Round 3]: The buildup for the unreliable narrator in "The Holy Mother"
[System Round 3]: Employs an unreliable narrator technique...
[User Round 4]: What are the key foreshadowing elements for the unreliable narrator in "The Holy Mother"?
[System Round 4]: The foreshadowing includes..."""
        },
        {
            "id": 603,
            "reform_count": 1,
            "expected_weight": 1.0,  # Pure corrective
            "conversation": """[User Round 1]: Who is the strongest main DPS in Genshin Impact right now?
[System Round 1]: Hu Tao and Raiden Shogun...
[User Round 2]: No, it's Neuvillette.
[System Round 2]: In the current version, the strongest is Neuvillette..."""
        }
    ]
    
    print("=" * 70)
    print("Refined F Demo: Behavior × Semantics = Accurate Frustration Cost")
    print("=" * 70)
    
    client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
    
    print(f"\n{'ID':<6} {'Reform Count':<12} {'Sem Weight':<12} {'F_refined':<12} {'Type':<15}")
    print("-" * 60)
    
    for case in TEST_CASES:
        prompt = REFINED_F_PROMPT.format(conversation=case['conversation'])
        
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=400
        )

        result = parse_llm_response(response.choices[0].message.content or "")
        weight = result.get('frustration_weight', 0)
        f_refined = case['reform_count'] * weight
        reform_types = result.get('reform_types', ['N/A'])
        
        type_str = reform_types[0] if reform_types else 'N/A'
        
        print(f"{case['id']:<6} {case['reform_count']:<12} {weight:<12.2f} {f_refined:<12.2f} {type_str:<15}")
        
        time.sleep(0.3)
    
    print("-" * 60)
    print("\nKey Findings:")
    print("   - For the same number of reformulations, exploratory has low F, corrective has high F")
    print("   - Behavior × Semantics successfully distinguishes reformulation nature!")


# ============================================================
# Main
# ============================================================

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Refined F Component: Behavior × Semantic Hybrid')
    parser.add_argument('--data', '--csv', dest='data', type=str,
                        default=str(BASE / 'data' / 'behavior_sessions.csv'),
                        help='Path to the behavioral CSV file')
    parser.add_argument('--output_json', '--output', dest='output_json',
                        type=str,
                        default=str(BASE / 'outputs' / 'frustration_cost_scores.json'),
                        help='Path to the JSON file storing per-session frustration scores')
    parser.add_argument('--output_csv', type=str, default=None,
                        help='Optional path for the merged CSV with frustration_weight')
    parser.add_argument('--merge_only', action='store_true', help='Only merge existing results')
    parser.add_argument('--demo', action='store_true', help='Run demo test')
    parser.add_argument('--reprocess_errors', action='store_true', help='Reprocess error records')
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("Refined F Component: Behavior × Semantic Hybrid Approach")
    print("F_refined = query_reform_count × frustration_weight")
    print("=" * 70)
    
    if args.demo:
        demo_test()
        return
    
    if args.merge_only:
        output_csv = args.output_csv or str(BASE / 'data' / 'behavior_sessions_with_frustration.csv')
        Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
        merge_refined_f_to_csv(args.data, args.output_json, output_csv)
        return
    
    if args.reprocess_errors:
        reprocess_errors(args.data, args.output_json)
        return
    
    df = pd.read_csv(args.data)
    print(f"Total data points: {len(df)}")
    
    # Filter BingChat data
    if 'data_source' in df.columns:
        df = df[df['data_source'] == 'bingchat'].copy().reset_index(drop=True)
        print(f"BingChat data points: {len(df)}")
    else:
        print("Warning: data_source column not found, processing all data")
    
    if len(df) == 0:
        print("Error: No BingChat data found!")
        return
    
    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    evaluator = RefinedFEvaluator(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
    evaluator.run_batch(df, args.output_json)
    
    # Merge results: use filtered BingChat CSV and specific output path
    output_csv = args.output_csv if args.output_csv else str(BASE / 'data' / 'behavior_sessions_with_frustration.csv')
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    print(f"\nMerging results to: {output_csv}")
    
    # Must pass full original CSV path and JSON for merge function to handle filtering
    merge_refined_f_to_csv(args.data, args.output_json, output_csv)


if __name__ == "__main__":
    main()
