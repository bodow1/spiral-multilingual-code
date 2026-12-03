"""Appendix A prompt content, transcribed from visually inspected PDF page 23.

Whitespace reflects paragraph reconstruction from PDF text, not a claimed
byte-identical author chat rendering. Explicit language instructions are our
project adaptation; both arms share the English aggregation instruction.
"""
import hashlib

SEARCH = r"""{problem}

Please reason step by step, and put your final answer within \boxed{}."""
AGGREGATE = r"""You are given a problem and several candidate solution traces. Some candidate solutions may be incorrect, incomplete, or truncated.

Problem:

{problem}

{solutions}

Your task is to audit the candidate traces and then synthesize a correct answer to the original problem.

Follow this process:

1. Briefly audit each candidate trace. Identify promising strategies, equations, intermediate results, or final answers that are explicitly supported by the visible text.
2. Note any apparent errors or unsupported leaps. If a candidate trace is truncated, use only the claims that are explicitly supported by the visible text.
3. Check the useful ideas for correctness against the original problem. Do not assume a candidate is correct just because it is confident or because multiple candidates agree.
4. After the audit, write a line exactly as follows: ### Final Solution:
5. Under that label, synthesize one coherent, self-contained final solution that can be judged without referring back to the candidates. Combine only the valid parts. If the candidates disagree, resolve the disagreement by reasoning from the original problem.

Put the final answer within \boxed{}."""
ENGLISH_INSTRUCTION = "Please write all reasoning in English."
AGGREGATION_LANGUAGE = "Please write the audit and final solution in English."
CHINESE_INSTRUCTION = "请使用中文进行所有推理步骤。"
PROMPT_VERSION = 3


def search_prompt(question, language):
    if language not in ('en', 'zh'):
        raise ValueError('Unsupported search language')
    text = SEARCH.replace('{problem}', question)
    text += '\n\n' + (ENGLISH_INSTRUCTION if language == 'en' else CHINESE_INSTRUCTION)
    return [{'role': 'user', 'content': text}]


def aggregate_prompt(question, trajectories):
    solutions = '\n\n'.join(f'Solution {i + 1}:\n{t["text"]}' for i, t in enumerate(trajectories))
    # Replace placeholders only in the template, never inside problem/candidates.
    text = AGGREGATE.replace('{solutions}', solutions)
    before, after = text.split('{problem}', 1)
    return [{'role': 'user', 'content': before + question + after + '\n\n' + AGGREGATION_LANGUAGE}]


def prompt_hashes():
    return {k: hashlib.sha256(v.encode()).hexdigest()
            for k, v in {'search': SEARCH, 'aggregate': AGGREGATE,
                         'english_instruction': ENGLISH_INSTRUCTION, 'chinese_instruction': CHINESE_INSTRUCTION,
                         'aggregation_language': AGGREGATION_LANGUAGE}.items()}
