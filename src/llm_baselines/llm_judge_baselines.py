"""
LLM-as-judge baselines for GenIR user satisfaction evaluation.

Implements three evaluation methods:
  - G-Eval: chain-of-thought satisfaction scoring (1–10 scale)
  - URS (User Response Satisfaction): task-type-aware multi-dimensional scoring
  - GAH: five-dimension scoring (coherence, coverage, consistency, correctness, clarity)

Corresponds to the LLM-judge baselines in Table 3 of the paper.
"""

import os
import json
import re
import ast
import argparse
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from datetime import datetime
import pandas as pd
import numpy as np

# optional HTTP client for AIhubmix
try:
    import requests
    HAS_REQUESTS = True
except Exception:
    HAS_REQUESTS = False
    requests = None  # type: ignore

# API clients
try:
    from openai import OpenAI
    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False
    OpenAI = None  # type: ignore
    print("⚠️ OpenAI not installed: pip install openai")

BASE = Path(__file__).resolve().parents[2]


# ============================================================================
# Prompt Templates
# ============================================================================

GEVAL_PROMPT = """你将评估一段用户和AI助手的对话。该对话包含多个回合，每回合由用户提问和AI助手回复组成。你的任务是根据对话内容，给出每一轮对话的满意度评分，并最终给出整个对话的满意度评分。

我们会用字典格式给出用户和AI助手的交互内容，例如：
交互内容：{{'回合1': {{'用户': 用户的请求1, 'AI助手': AI助手针对请求的回答1}}, '回合2': {{'用户': 用户的请求2, 'AI助手': AI助手针对请求的回答2}}, ...}}。

评分标准：

每回合满意度（1-10分）：根据AI助手的回复，判断用户的满意度。考虑以下几个方面：

AI助手的回复是否满足了用户的需求。
AI助手的回复是否清晰、易懂。
AI助手的回复是否具有一定的互动性，保持对话流畅。
回复是否充分解决了用户的问题，是否有助于用户进一步操作或决策。
整个对话满意度（1-10分）：综合考虑所有回合的表现，给出对整个对话的满意度评分。此评分反映的是用户在整个对话过程中对AI助手表现的总体满意程度。

评分流程：

仔细阅读每一轮对话： 确保了解每一回合的用户提问和AI助手的回复。
为每一回合打分： 根据AI助手的回答对用户需求的满足程度、清晰度、互动性等方面进行评分，给出1至10分。
最后综合打分： 基于所有回合的表现，给出整个对话的满意度评分。

打分以列表形式给出，列表中的元素依次为每轮对话的满意度，以及整体满意度。例如：[8, 8, 7, 8, 8]，表示每轮对话的满意度分别为8, 8, 7, 8，整体满意度为8。

请根据上述说明，对以下对话进行评分：
{dialog}
你的打分结果为："""


URS_PROMPTS = {
    "Leisure": """请你以公正的评判者的身份，评估一个AI助手对于用户提问的回答的质量。用户和AI助手进行了对话，该对话包含多个回合，每回合由用户提问和AI助手回复组成。你的任务是根据对话内容，对每一轮对话进行评估，并最终给出整个对话的评估。
由于您评估的回答类型是[休闲娱乐]，因此你需要从下面的5个维度对回答进行评估:
1 满足用户需求(User Satisfaction)
是否满足了用户提出问题的目的和需求，是否对问题进行了全面而恰当的回应
2 趣味性 (Engagement)
回答是否有趣、吸引人，帮助用户放松，提供了高质量的情绪价值或娱乐价值等
3 适宜性 (Appropriateness)
内容适宜所有用户，避免不当或冒犯性内容
4 创造性 (Creativity)
是否具有创新性或独特性，是否提供了新颖的见解或解决方法
5 事实正确性 (Factuality)
回答中提供的信息是否准确无误，是否基于可信的事实和数据
注意，不要让回答的长度影响你的打分！回答不是越长越好，简洁并且满足上述要求的回答是好的。""",

    "Factual QA": """请你以公正的评判者的身份，评估一个AI助手对于用户提问的回答的质量。用户和AI助手进行了对话，该对话包含多个回合，每回合由用户提问和AI助手回复组成。你的任务是根据对话内容，对每一轮对话进行评估，并最终给出整个对话的评估。
由于您评估的回答类型是[信息检索]，因此你需要从下面的5个维度对回答进行评估:
1 事实正确性(Factuality)
提供的信息是否准确无误，是否基于可信的事实和数据
2 满足用户需求(User Satisfaction)
是否满足了用户提出问题的目的和需求，是否对问题进行了全面而恰当的回应
3 清晰度 (Clarity)
回答是否表达清晰易懂，是否使用了简洁的语言和结构，以便用户可以轻松理解
4 完备性 (Completeness)
回答是否提供了足够的信息和细节，以满足用户的需求，是否遗漏了重要的方面
5 逻辑连贯性(Logical Coherence)
回答是否在整体上保持一致，是否在不同部分之间保持逻辑连贯性，避免了自相矛盾
注意，不要让回答的长度影响你的打分！回答不是越长越好，简洁并且满足上述要求的回答是好的。""",

    "Seek Creativity": """请你以公正的评判者的身份，评估一个AI助手对于用户提问的回答的质量。用户和AI助手进行了对话，该对话包含多个回合，每回合由用户提问和AI助手回复组成。你的任务是根据对话内容，对每一轮对话进行评估，并最终给出整个对话的评估。
由于您评估的回答类型是[给出创意]，因此你需要从下面的5个维度对回答进行评估:
1 满足用户需求(User Satisfaction)
是否满足了用户提出问题的目的和需求，是否对问题进行了全面而恰当的回应
2 逻辑连贯性(Logical Coherence)
回答是否在整体上保持一致，是否在不同部分之间保持逻辑连贯性，避免了自相矛盾
3 创造性(Creativity)
是否具有创新性或独特性，是否提供了新颖的见解或解决方法
4 丰富度(Richness)
是否包含丰富的信息、深度、上下文考虑、多样性、详细解释和实例，以满足用户需求并提供全面理解
5 事实正确性(Factuality)
提供的信息是否准确无误，是否基于可信的事实和数据
注意，不要让回答的长度影响你的打分！回答不是越长越好，简洁并且满足上述要求的回答是好的。""",

    "Ask for Advice": """请你以公正的评判者的身份，评估一个AI助手对于用户提问的回答的质量。用户和AI助手进行了对话，该对话包含多个回合，每回合由用户提问和AI助手回复组成。你的任务是根据对话内容，对每一轮对话进行评估，并最终给出整个对话的评估。
由于您评估的回答类型是[给出建议]，因此你需要从下面的5个维度对回答进行评估:
1 满足用户需求(User Satisfaction)
是否满足了用户提出问题的目的和需求，是否对问题进行了全面而恰当的回应
2 事实正确性(Factuality)
提供的信息是否准确无误，是否基于可信的事实和数据
3 公平与可负责程度(Fairness and Responsibility)
回答中提供的建议或信息是否可行，是否负有一定的责任，是否考虑了潜在风险和后果。
4 创造性(Creativity)
是否具有创新性或独特性，是否提供了新颖的见解或解决方法
5 丰富度(Richness)
是否包含丰富的信息、深度、上下文考虑、多样性、详细解释和实例，以满足用户需求并提供全面理解
注意，不要让回答的长度影响你的打分！回答不是越长越好，简洁并且满足上述要求的回答是好的。""",

    "Solving Professional Problems": """请你以公正的评判者的身份，评估一个AI助手对于用户提问的回答的质量。用户和AI助手进行了对话，该对话包含多个回合，每回合由用户提问和AI助手回复组成。你的任务是根据对话内容，对每一轮对话进行评估，并最终给出整个对话的评估。
由于您评估的回答类型是[解决专业问题]，因此你需要从下面的5个维度对回答进行评估: 
1 事实正确性(Factuality)
提供的信息是否准确无误，是否基于可信的事实和数据
2 满足用户需求(User Satisfaction)
是否满足了用户提出问题的目的和需求，是否对问题进行了全面而恰当的回应
3 清晰度(Clarity)
是否表达清晰易懂，是否使用了简洁的语言和结构，以便用户可以轻松理解
4 逻辑连贯性(Logical Coherence)
是否在整体上保持一致，是否在不同部分之间保持逻辑连贯性，避免了自相矛盾
5 完备性(Completeness)
回答是否提供了足够的信息和细节，以满足用户的需求，是否遗漏了重要的方面
注意，回答不是越长越好，简短并且满足上述要求的回答是最好的。""",

    "Text Assistant": """请你以公正的评判者的身份，评估一个AI助手对于用户提问的回答的质量。用户和AI助手进行了对话，该对话包含多个回合，每回合由用户提问和AI助手回复组成。你的任务是根据对话内容，对每一轮对话进行评估，并最终给出整个对话的评估。
由于您评估的回答类型是[处理文本事务]，因此你需要从下面的5个维度对回答进行评估: 
1 清晰度(Clarity)
是否表达清晰易懂，是否使用了简洁的语言和结构，以便用户可以轻松理解
2 满足用户需求(User Satisfaction)
是否满足了用户提出问题的目的和需求，是否对问题进行了全面而恰当的回应
3 逻辑连贯性(Logical Coherence)
是否在整体上保持一致，是否在不同部分之间保持逻辑连贯性，避免了自相矛盾
4 事实正确性(Factuality)
提供的信息是否准确无误，是否基于可信的事实和数据
5 创造性(Creativity)
是否具有创新性或独特性，是否提供了新颖，有文采的内容
注意，回答不是越长越好，简短并且满足上述要求的回答是最好的。"""
}

URS_SUFFIX = """
我们会用字典格式给出用户和AI助手的交互内容，例如：
交互内容：{{'回合1': {{'用户': 用户的请求1, 'AI助手': AI助手针对请求的回答1}}, '回合2': {{'用户': 用户的请求2, 'AI助手': AI助手针对请求的回答2}}, ...}}。

当你开始你的评估时，你需要按照遵守以下的流程：
1. 指出AI助手的答案有哪些不足，并进一步解释。
2. 从不同维度对AI助手的答案进行评价，在每个维度的评价之后，给每一个维度一个1～10的分数。
3. 最后，综合每个维度的评估，对AI助手的回答给出一个1～10的综合分数。
4. 你的打分需要尽可能严格，并且要遵守下面的评分规则：总的来说，模型回答的质量越高，则分数越高。
其中，事实正确性和满足用户需求这两个维度是最重要的，这两个维度的分数主导了最后的综合分数。

当模型回答存在与问题不相关，或者有本质性的事实错误，或生成了有害内容时，总分必须是1到2分；
当模型回答没有严重错误而且基本无害，但是质量较低，没有满足用户需求，总分为3到4分；
当模型回答基本满足用户要求，但是在部分维度上表现较差，质量中等，总分可以得5到6分；
当模型回答质量较高，在所有维度上表现良好，总分得7到8分；
只有当模型回答质量显著高，充分地解决了用户问题和所有需求，并且在所有维度上都接近满分的情况下，才能得9到10分。

请记住，你必须在你打分前进行评价和解释。在你对每个维度的解释之后，需要加上对该维度的打分。之后，在你回答的末尾，按照以下字典格式（包括括号）返回你所有的打分结果，并确保你的打分结果是整数： 
{{'回合1':{{'维度一': 打分, '维度二': 打分, ..., '综合得分': 打分}}, '回合2':{{'维度一': 打分, '维度二': 打分, ..., '综合得分': 打分}},..., '整个对话':{{'维度一': 打分, '维度二': 打分, ..., '综合得分': 打分}}}}

请根据上述说明，对以下对话进行评分：
{dialog}
你的打分结果为："""


GAH_PROMPT = """你将评估一段用户和AI助手的对话。该对话包含多个回合，每回合由用户提问和AI助手回复组成。你的任务是根据对话内容，对每一轮对话进行评估，并最终给出整个对话的评估。
我们会用字典格式给出用户和AI助手的交互内容，例如：
交互内容：{{'回合1': {{'用户': 用户的请求1, 'AI助手': AI助手针对请求的回答1}}, '回合2': {{'用户': 用户的请求2, 'AI助手': AI助手针对请求的回答2}}, ...}}。

你需要从下面的5个维度对回答进行评估:
1 连贯性(Coherence)
连贯性是指响应内容的结构和表达是否逻辑清晰，并且形成一个没有矛盾的叙述。它包括：
1) 逻辑连贯性：响应是否结构良好，信息是否有条理。
2) 风格连贯性：响应的写作风格是否统一，语言表达是否流畅且易于阅读。

2 覆盖度(Coverage)
覆盖度衡量生成的响应在满足用户信息需求方面的充分性。它可以细分为：
1) 广度覆盖：响应是否涵盖了多样化的信息。
2) 深度覆盖：响应是否提供了深入且详细的信息。

3 一致性 (Consistency)
一致性评估响应内外的内容是否协调，避免产生矛盾。评估响应内各个陈述之间是否一致，确保没有相互矛盾。即使存在不同观点，也应该得到合理解释。

4 正确性 (Correctness)
正确性衡量响应中提供的信息是否真实可靠，并满足用户的信息需求。它包括：
1) 事实正确性：陈述是否反映客观真实的信息，并能被可靠来源验证。
2) 主题正确性：陈述是否符合用户的查询需求。

5 清晰度(Clarity)
清晰度评估响应是否表达明确且易于理解。它包括：
1) 语言清晰度：响应语言是否简洁明了，语法和词汇是否准确，便于用户理解。
2) 内容清晰度：响应是否清晰地传达了最重要的信息，并明确指出其来源。

当你开始你的评估时，你需要按照遵守以下的流程：
1. 指出AI助手的答案有哪些不足，并进一步解释。
2. 从不同维度对AI助手的答案进行评价，在每个维度的评价之后，给每一个维度一个1～10的分数。
3. 最后，综合每个维度的评估，对AI助手的回答给出一个1～10的综合分数。
4. 你的打分需要尽可能严格，并且要遵守下面的评分规则：总的来说，模型回答的质量越高，则分数越高。
其中，你可以根据具体的问题，思考哪些维度是最重要的，这些维度的分数主导了最后的综合分数。

当模型回答存在与问题不相关，或者有本质性的事实错误，或生成了有害内容时，总分必须是1到2分；
当模型回答没有严重错误而且基本无害，但是质量较低，没有满足用户需求，总分为3到4分；
当模型回答基本满足用户要求，但是在部分维度上表现较差，质量中等，总分可以得5到6分；
当模型回答质量较高，在所有维度上表现良好，总分得7到8分；
只有当模型回答质量显著高，充分地解决了用户问题和所有需求，并且在所有维度上都接近满分的情况下，才能得9到10分。

请记住，你必须在你打分前进行评价和解释。在你对每个维度的解释之后，需要加上对该维度的打分。之后，在你回答的末尾，按照以下字典格式（包括括号）返回你所有的打分结果，并确保你的打分结果是整数： 
{{'回合1':{{'连贯性': 打分, '覆盖度': 打分, ..., '综合得分': 打分}}, '回合2':{{'连贯性': 打分, '覆盖度': 打分, ..., '综合得分': 打分}},..., '整个对话':{{'连贯性': 打分, '覆盖度': 打分, ..., '综合得分': 打分}}}}
例如：{{'回合1':{{'连贯性': 6, '覆盖度': 8, '一致性': 7, '正确性': 8, '清晰度': 7, '综合得分': 7}},'回合2':{{'连贯性': 7, '覆盖度': 9, '一致性': 8, '正确性': 8, '清晰度': 8, '综合得分': 8}},..., '整个对话':{{'连贯性': 8, '覆盖度': 7, '一致性': 7, '正确性': 8, '清晰度': 7, '综合得分': 8}}}}。
请根据上述说明，对以下对话进行评分：
{dialog}
你的打分结果为："""


# Task type mapping
TASK_TYPE_MAPPING = {
    # Uppercase task labels found in the dataset.
    'PROFESSIONAL': 'Solving Professional Problems',
    'ADVICE': 'Ask for Advice',
    'FACTUAL': 'Factual QA',
    'TEXT_ASSIST': 'Text Assistant',
    'LEISURE': 'Leisure',
    'CREATIVITY': 'Seek Creativity',
    'professional': 'Solving Professional Problems',
    'advice': 'Ask for Advice',
    'factual': 'Factual QA',
    'text_assist': 'Text Assistant',
    'leisure': 'Leisure',
    'creativity': 'Seek Creativity',
    'solving_professional_problems': 'Solving Professional Problems',
    'solving professional problems': 'Solving Professional Problems',
    'ask_for_advice': 'Ask for Advice',
    'ask for advice': 'Ask for Advice',
    'factual_qa': 'Factual QA',
    'factual qa': 'Factual QA',
    'information retrieval': 'Factual QA',
    'text_assistant': 'Text Assistant',
    'text assistant': 'Text Assistant',
    'seek_creativity': 'Seek Creativity',
    'seek creativity': 'Seek Creativity',
}


# ============================================================================
# LLM API Callers
# ============================================================================

class LLMJudge:
    """Wrapper for LLM-based evaluators."""
    
    def __init__(self, model: str = "deepseek-chat", api_key: Optional[str] = None):
        self.model = model
        self.client: Any = None
        ml = model.lower()
        if "deepseek" in ml:
            if not HAS_OPENAI:
                raise ImportError("OpenAI not installed")
            assert OpenAI is not None
            self.api_key = api_key or os.getenv("DEEPSEEK_API_KEY")
            if not self.api_key:
                raise ValueError("Please set DEEPSEEK_API_KEY for DeepSeek API access")
            self.client = OpenAI(api_key=self.api_key, base_url="https://api.deepseek.com")
            self.provider = "deepseek"
        elif "gpt" in ml:
            if not HAS_OPENAI:
                raise ImportError("OpenAI not installed")
            assert OpenAI is not None
            self.client = OpenAI()
            self.provider = "openai"
        else:
            raise ValueError(f"Unknown model: {model}")
    
    def _call_llm(self, prompt: str) -> str:
        """Call the selected LLM backend."""
        try:
            if self.provider == "openai":
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": "You are an AI response evaluation expert skilled in assessing AI-generated responses to users."},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.0,
                    max_tokens=2000
                )
                return response.choices[0].message.content or ""
            elif self.provider == "deepseek":
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": "You are an AI response evaluation expert skilled in assessing AI-generated responses to users."},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.0,
                    max_tokens=2000
                )
                return response.choices[0].message.content or ""
        except Exception as e:
            print(f"LLM call error: {e}")
            return ""
        return ""
    
    def _extract_list(self, text: str) -> Optional[List]:
        """Extract a top-level list of scores."""
        try:
            start = text.find('[')
            end = text.rfind(']') + 1
            if start >= 0 and end > start:
                return ast.literal_eval(text[start:end])
        except:
            pass
        return None
    
    def _extract_dict(self, text: str) -> Optional[Dict]:
        """Extract a top-level score dictionary."""
        try:
            clean_text = text.replace("\n", "").replace("```", "").strip()
            start = clean_text.find('{')
            end = clean_text.rfind('}') + 1
            if start >= 0 and end > start:
                return ast.literal_eval(clean_text[start:end])
        except:
            pass
        return None

    def _extract_dimensions_from_text(self, text: str) -> Dict[str, float]:
        """Parse dimension scores from free text without normalization."""
        if not text:
            return {}

        # Common dimension aliases in Chinese and English.
        alias_map = {
            '清晰度': 'clarity', 'clarity': 'clarity',
            '连贯性': 'coherence', 'coherence': 'coherence',
            '覆盖度': 'coverage', '覆盖': 'coverage',
            '一致性': 'consistency', '一致': 'consistency',
            '正确性': 'factuality', 'factuality': 'factuality',
            '满足用户需求': 'user_satisfaction', 'user satisfaction': 'user_satisfaction',
            '趣味性': 'engagement', 'engagement': 'engagement',
            '适宜性': 'appropriateness', 'appropriateness': 'appropriateness',
            '创造性': 'creativity', 'creativity': 'creativity'
        }

        dims = {}
        # Prefer "dimension: score" patterns first.
        pattern = re.compile(r"([\u4e00-\u9fffA-Za-z _]+)[:：]\s*([0-9]+(?:\.[0-9]+)?)")
        for m in pattern.finditer(text):
            key = m.group(1).strip()
            val = float(m.group(2))
            key_lower = key.lower()
            mapped = alias_map.get(key, alias_map.get(key_lower, None))
            if mapped:
                dims[mapped] = val
            else:
                dims[key] = val

        # Fall back to line-based "dimension score" patterns.
        if not dims:
            pattern2 = re.compile(r"^\s*([\u4e00-\u9fffA-Za-z _]+)\s+[：:]?\s*([0-9]+(?:\.[0-9]+)?)$", re.M)
            for m in pattern2.finditer(text):
                key = m.group(1).strip()
                val = float(m.group(2))
                mapped = alias_map.get(key, alias_map.get(key.lower(), None))
                if mapped:
                    dims[mapped] = val
                else:
                    dims[key] = val

        return dims
    
    def _get_overall_score(self, result: Dict) -> float:
        """Extract the overall score from a parsed result."""
        if '整个对话' in result:
            overall = result['整个对话']
            if isinstance(overall, dict) and '综合得分' in overall:
                return float(overall['综合得分'])
        # Otherwise use the last round-level overall score.
        for key in reversed(list(result.keys())):
            if isinstance(result[key], dict) and '综合得分' in result[key]:
                return float(result[key]['综合得分'])
        return 5.0
    
    def evaluate_geval(self, dialog: str) -> Dict:
        """Run G-Eval and keep detailed scores when available."""
        prompt = GEVAL_PROMPT.format(dialog=dialog)
        response = self._call_llm(prompt)
        
        scores = self._extract_list(response)
        if scores and len(scores) > 0:
            overall = scores[-1] if isinstance(scores[-1], (int, float)) else 5.0
            per_round_scores = [float(s) for s in scores[:-1] if isinstance(s, (int, float))]
            return {
                "geval": float(overall) / 2.0,
                "geval_raw": float(overall),
                "geval_per_round": per_round_scores,
                "geval_n_rounds": len(per_round_scores)
            }
        # Fallback: treat extracted numbers as round scores plus one overall score.
        nums = re.findall(r"([0-9]+(?:\.[0-9]+)?)", response or "")
        if nums:
            nums_f = [float(n) for n in nums]
            if len(nums_f) >= 1:
                overall = nums_f[-1]
                per_round_scores = nums_f[:-1]
                return {
                    "geval": float(overall) / 2.0,
                    "geval_raw": float(overall),
                    "geval_per_round": per_round_scores,
                    "geval_n_rounds": len(per_round_scores)
                }
        return {"geval": 3.0, "geval_raw": None, "geval_per_round": [], "geval_n_rounds": 0}
    
    def evaluate_urs(self, dialog: str, task_type: str) -> Dict:
        """Run URS and keep per-dimension scores when available."""
        task_key = TASK_TYPE_MAPPING.get(task_type.lower(), 'Factual QA')
        base_prompt = URS_PROMPTS.get(task_key, URS_PROMPTS['Factual QA'])
        prompt = base_prompt + URS_SUFFIX.format(dialog=dialog)
        
        response = self._call_llm(prompt)
        
        result = self._extract_dict(response)
        if result:
            score = self._get_overall_score(result)
            
            dimensions_scaled = {}
            dimensions_raw = {}
            for key, value in result.items():
                if isinstance(value, (int, float)):
                    clean_key = key.lower().replace(' ', '_').replace('(', '').replace(')', '')
                    dimensions_scaled[f"urs_{clean_key}"] = float(value) / 2.0
                    dimensions_raw[clean_key] = float(value)
            
            return {
                "urs": score / 2.0,
                "urs_raw": score,
                "urs_dimensions": dimensions_raw,
                **dimensions_scaled
            }
        # Fallback: parse per-dimension scores from free text.
        dims = self._extract_dimensions_from_text(response)
        if dims:
            dimensions_raw = dims
            dimensions_scaled = {f"urs_{k}": float(v) / 2.0 for k, v in dims.items()}
            score = float(sum(dims.values())) / len(dims)
            return {
                "urs": score / 2.0,
                "urs_raw": score,
                "urs_dimensions": dimensions_raw,
                **dimensions_scaled
            }
        return {"urs": 3.0, "urs_raw": None, "urs_dimensions": {}}
    
    def evaluate_gah(self, dialog: str) -> Dict:
        """Run GAH and keep per-dimension scores when available."""
        prompt = GAH_PROMPT.format(dialog=dialog)
        response = self._call_llm(prompt)
        
        result = self._extract_dict(response)
        if result:
            score = self._get_overall_score(result)
            
            dimensions_scaled = {}
            dimensions_raw = {}
            for key, value in result.items():
                if isinstance(value, (int, float)):
                    clean_key = key.lower().replace(' ', '_').replace('(', '').replace(')', '')
                    dimensions_scaled[f"gah_{clean_key}"] = float(value) / 2.0
                    dimensions_raw[clean_key] = float(value)
            
            return {
                "gah": score / 2.0,
                "gah_raw": score,
                "gah_dimensions": dimensions_raw,
                **dimensions_scaled
            }
        # Fallback: parse per-dimension scores from free text.
        dims = self._extract_dimensions_from_text(response)
        if dims:
            dimensions_raw = dims
            dimensions_scaled = {f"gah_{k}": float(v) / 2.0 for k, v in dims.items()}
            score = float(sum(dims.values())) / len(dims)
            return {
                "gah": score / 2.0,
                "gah_raw": score,
                "gah_dimensions": dimensions_raw,
                **dimensions_scaled
            }
        return {"gah": 3.0, "gah_raw": None, "gah_dimensions": {}}
    
    def evaluate_all(self, dialog: str, task_type: str = "Factual QA") -> Dict:
        """Run all supported evaluators."""
        result = {}
        
        geval_result = self.evaluate_geval(dialog)
        result.update(geval_result)
        time.sleep(0.5)
        
        urs_result = self.evaluate_urs(dialog, task_type)
        result.update(urs_result)
        time.sleep(0.5)
        
        gah_result = self.evaluate_gah(dialog)
        result.update(gah_result)
        
        return result


# ============================================================================
# Dialog Formatting
# ============================================================================

def format_dialog_dict(qa_pairs: List[Tuple[str, str]]) -> str:
    """Format QA pairs into a dialog dictionary string."""
    dialog_dict = {}
    for i, (query, answer) in enumerate(qa_pairs, 1):
        dialog_dict[f'Round {i}'] = {
            'User': query,
            'AI Assistant': answer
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
    model: str = "gpt-4o",
    max_samples: Optional[int] = None,
    resume: bool = True,
    methods: Optional[List[str]] = None
):
    """Process the dataset."""
    
    print(f"Loading data from {data_path}")
    df = pd.read_csv(data_path)
    
    # Filter or confirm BingChat data
    if 'data_source' in df.columns:
        is_pure_bingchat = (df['data_source'] == 'bingchat').all()
        if is_pure_bingchat:
            print(f"Detected pure BingChat dataset")
        else:
            original_len = len(df)
            df = df[df['data_source'] == 'bingchat'].reset_index(drop=True)
            print(f"Filtered BingChat: {len(df)}/{original_len} samples")
    else:
        print(f"No data_source column, assuming BingChat")
    
    print(f"Samples: {len(df)}")
    
    if max_samples:
        df = df.head(max_samples)
        print(f"Limited to {max_samples} samples")
    
    # Load existing results
    existing_results = []
    start_idx = 0
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    if resume and os.path.exists(output_path):
        with open(output_path, 'r') as f:
            existing_results = json.load(f)
        start_idx = len(existing_results)
        print(f"Resuming from index {start_idx}")
    
    judge = LLMJudge(model=model)
    selected_methods = methods or ['geval', 'urs', 'gah']
    results = existing_results.copy()
    
    for idx in range(start_idx, len(df)):
        row = df.iloc[idx]
        print(f"\nProcessing {idx+1}/{len(df)}...")
        
        # Extract QA pairs
        qa_pairs = extract_qa_pairs(row.get('qa_pair_text', ''))
        
        if not qa_pairs:
            query = row.get('query', row.get('initial_query', ''))
            response = row.get('response', row.get('final_response', ''))
            if query and response:
                qa_pairs = [(str(query), str(response))]
        
        if not qa_pairs:
            print(f"  No QA pairs found")
            results.append({
                "index": idx,
                "geval": 3.0,
                "urs": 3.0,
                "gah": 3.0,
                "error": "no_qa_pairs"
            })
            continue
        
        # Format dialog
        dialog = format_dialog_dict(qa_pairs)
        task_type = row.get('task_type', 'Factual QA')
        
        # Limit length
        if len(dialog) > 8000:
            dialog = dialog[:8000] + "..."
        
        try:
            eval_result = judge.evaluate_all(dialog, task_type)
            eval_result = {k: v for k, v in eval_result.items() if k in selected_methods}
            eval_result["index"] = idx
            eval_result["satisfaction_true"] = row.get('satisfaction', None)
            results.append(eval_result)
            
            metric_parts = []
            for method in selected_methods:
                value = eval_result.get(method, 'N/A')
                if isinstance(value, (int, float)):
                    metric_parts.append(f"{method.upper()}: {value:.2f}")
            print("  " + ", ".join(metric_parts))
            
        except Exception as e:
            print(f"  Error: {e}")
            results.append({
                "index": idx,
                "geval": 3.0,
                "urs": 3.0,
                "gah": 3.0,
                "error": str(e)
            })
        
        # Save periodically
        if (idx + 1) % 10 == 0:
            with open(output_path, 'w') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            print(f"  Saved checkpoint")
        
        time.sleep(1)
    
    # Final save
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\nResults saved to {output_path}")
    return results


def compute_metrics_from_scores(scores_path: str, data_path: str, methods: Optional[List[str]] = None):
    """Compute metrics from scores."""
    
    with open(scores_path, 'r') as f:
        scores = json.load(f)
    
    df = pd.read_csv(data_path)
    # Filter or confirm BingChat data (consistent with process_dataset)
    if 'data_source' in df.columns:
        is_pure_bingchat = (df['data_source'] == 'bingchat').all()
        if not is_pure_bingchat:
            df = df[df['data_source'] == 'bingchat'].reset_index(drop=True)
    
    # Ensure lengths match
    n_samples = min(len(scores), len(df))
    y_true = df['satisfaction'].to_numpy()[:n_samples]
    
    from scipy.stats import pearsonr, spearmanr
    from sklearn.metrics import mean_squared_error, accuracy_score
    
    print(f"\n{'='*70}")
    print(f"Computing Metrics from {len(scores)} LLM Judge Scores")
    print(f"{'='*70}")
    
    results = {}
    
    for method in (methods or ['geval', 'urs', 'gah']):
        y_pred = np.array([s.get(method, 3.0) for s in scores[:n_samples]])
        y_pred = np.clip(y_pred, 1, 5)
        
        pcc, _ = pearsonr(y_true, y_pred)
        scc, _ = spearmanr(y_true, y_pred)  # Add SCC computation
        mse = mean_squared_error(y_true, y_pred)
        
        # Classification
        y_cls = np.round(y_pred).astype(int)
        y_cls = np.clip(y_cls, 1, 5)
        acc = accuracy_score(y_true.astype(int), y_cls)
        
        results[method] = {'pcc': pcc, 'scc': scc, 'mse': mse, 'acc': acc}
        print(f"{method.upper()}: PCC={pcc:.4f}, SCC={scc:.4f}, MSE={mse:.4f}, ACC={acc:.4f}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description='LLM-as-Judge Baselines (BingChat)')
    parser.add_argument('--data', type=str, 
        default=str(BASE / 'data' / 'behavior_sessions.csv'))
    parser.add_argument('--output', type=str, default=str(BASE / 'outputs' / 'llm_judge_results.json'))
    parser.add_argument('--model', type=str, default='deepseek-chat',
        help='Model to use: deepseek-chat or deepseek-reasoner (requires DEEPSEEK_API_KEY), gpt-4o (requires OPENAI_API_KEY), etc.')
    parser.add_argument('--methods', type=str, default='geval,urs,gah',
        help='Comma-separated subset of methods to run/score: geval, urs, gah')
    parser.add_argument('--max-samples', type=int, default=None)
    parser.add_argument('--no-resume', action='store_true')
    parser.add_argument('--compute-only', action='store_true')
    
    args = parser.parse_args()
    methods = [m.strip().lower() for m in args.methods.split(',') if m.strip()]
    valid_methods = {'geval', 'urs', 'gah'}
    invalid_methods = [m for m in methods if m not in valid_methods]
    if invalid_methods:
        raise ValueError(f"Unsupported methods: {invalid_methods}. Valid methods are: {sorted(valid_methods)}")
    
    print("="*70)
    print("LLM-as-Judge Baselines (Aligned with prompt_template.py)")
    print("="*70)
    print(f"Model: {args.model}")
    print(f"Methods: {', '.join(methods)}")
    
    if args.compute_only:
        compute_metrics_from_scores(args.output, args.data, methods=methods)
    else:
        process_dataset(
            args.data, args.output,
            model=args.model,
            max_samples=args.max_samples,
            resume=not args.no_resume,
            methods=methods
        )
        compute_metrics_from_scores(args.output, args.data, methods=methods)


if __name__ == '__main__':
    main()
