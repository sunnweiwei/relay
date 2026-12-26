"""LLM judge for training rewards: BrowseComp's official grading prompt (openai/simple-evals, browsecomp_eval.py,
GRADER_TEMPLATE, verbatim) sent to a LOCAL judge model served by SGLang (OpenAI-compatible API). The training judge
is NOT the test judge (Qwen3.5-27B is kept for evaluation only); the candidate is GLM-4.7-Flash.

    verdict = await judge(question, response, correct_answer)
    -> {"correct": True/False/None, "extracted": ..., "raw": ..., "attempts": n, "seconds": s, "error": ...}

correct is None when the judge could not be reached or never produced a parsable "correct: yes|no" after retries:
an infrastructure failure, so the rollout is INVALID (removed), not wrong (the CLM rule: ungraded runs are invalid).
simple-evals itself counts an unparsable grade as "no"; for training that would punish the policy for the judge's
failure, hence the difference.

Env: JUDGE_URL (base URL ending in /v1), JUDGE_MODEL (served model name), JUDGE_THINKING (0: thinking off via
chat_template_kwargs, the default; 1: on), JUDGE_MAX_TOKENS (2048), JUDGE_TIMEOUT (300 s), JUDGE_RETRIES (3),
JUDGE_LOG (optional jsonl: one line per verdict, for reviewing the judge), JUDGE_TEMPLATE (browsecomp, the default;
browsecomp_plus: BrowseComp-Plus's template, the paper's evaluation judge; deepsearchqa: DeepSearchQA's grader, the
paper's TRAINING rubric; deepsearchqa_clarified: the same plus one sentence on what an excessive answer is, ours,
see DSQA_CLARIFICATION), JUDGE_PROMPT_TYPE (deepsearchqa*: "Single Answer", the default, or "Set Answer").

With deepsearchqa the judge returns DeepSearchQA's JSON (Correctness Details: one boolean per expected answer part;
Excessive Answers: answers not in the correct answer) and the verdict is DeepSearchQA's "fully correct": every expected
part found and no excessive answer. The CLM paper gives a binary reward "with the DeepSearchQA rubric" without saying
how it binarizes; fully correct is DeepSearchQA's own strict binary category.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import time

GRADER_TEMPLATE = """
Judge whether the following [response] to [question] is correct or not based on the precise and unambiguous [correct_answer] below.

[question]: {question}

[response]: {response}

Your judgement must be in the format and criteria specified below:

extracted_final_answer: The final exact answer extracted from the [response]. Put the extracted answer as 'None' if there is no exact, final answer to extract from the response.

[correct_answer]: {correct_answer}

reasoning: Explain why the extracted_final_answer is correct or incorrect based on [correct_answer], focusing only on if there are meaningful differences between [correct_answer] and the extracted_final_answer. Do not comment on any background to the problem, do not attempt to solve the problem, do not argue for any answer different than [correct_answer], focus only on whether the answers match.

correct: Answer 'yes' if extracted_final_answer matches the [correct_answer] given above, or is within a small margin of error for numerical problems. Answer 'no' otherwise, i.e. if there if there is any inconsistency, ambiguity, non-equivalency, or if the extracted answer is incorrect.


confidence: The extracted confidence score between 0|\\%| and 100|\\%| from [response]. Put 100 if there is no confidence score available.
""".strip()

# BrowseComp-Plus's grading template (texttron/BrowseComp-Plus, scripts_evaluation/evaluate_run.py, verbatim): the
# CLM paper's evaluation judge (Qwen3.5-27B, temperature 0). Chosen with JUDGE_TEMPLATE=browsecomp_plus.
GRADER_TEMPLATE_PLUS = """
Judge whether the following [response] to [question] is correct or not based on the precise and unambiguous [correct_answer] below.

[question]: {question}

[response]: {response}

[correct_answer]: {correct_answer}

Your judgement must be in the format and criteria specified below:

extracted_final_answer: The final exact answer extracted from the [response]. 

[correct_answer]: Repeat the [correct_answer] given above.

reasoning: Explain why the extracted_final_answer is correct or incorrect based on [correct_answer], in the context of this [question]. You should judge whether the extracted_final_answer is semantically equivalent to [correct_answer], allowing the extracted_final_answer to be string variations of [correct_answer]. You should also allow the extracted_final_answer to be more precise or verbose than [correct_answer], as long as its additional details are correct. Do not comment on any background to the problem, do not attempt to solve the problem, do not argue for any answer different than [correct_answer], focus only on whether the answers are semantically equivalent.

correct: Answer 'yes' if extracted_final_answer matches the [correct_answer] given above, or is within a small margin of error for numerical problems. Answer 'no' otherwise, i.e. if there if there is any inconsistency, ambiguity, non-equivalency, or if the extracted answer is incorrect.


confidence: The extracted confidence score between 0|\\%| and 100|\\%| from [response]. Put 100 if there is no confidence score available.
""".strip()

# DeepSearchQA's grader prompt (Gupta et al. 2026, arXiv 2601.20975, Appendix A "Judge Prompt Templates": the Grader
# Prompt followed by its Grader Partial Output Example; the same prompt as the Kaggle starter code). Words verbatim;
# taken from the paper's HTML, where the listing's backquotes and straight quotes render as typographic ones (restored
# here) and every line is followed by an empty one (removed). The trailing comma in the example is the original's.
# The CLM paper's training reward uses "the DeepSearchQA rubric" (with GPT-5.4-nano; ours: GLM-4.7-Flash).
DSQA_TEMPLATE = """
Your task is to evaluate whether a given "AI Response" for a specific "User Prompt" arrived at the correct answer.

**Answer Correctness Task**

*   **Purpose:** Assess whether the AI response provides the correct answer(s) based on the provided "Correct Answer" and "Prompt Type".
*   **Process:**
    *   Identify the "Prompt Type": "<prompt_type>".
    *   Refer to the "Correct Answer": "<answer>".
    *   Based on the "Prompt Type", determine if the "AI Response" contains the expected answer(s).
        *   **'Single Answer'**: Check if the response provides the answer that addresses the user's question. It does not have to match the exact wording of the provided answer.
        *   **'Set Answer'**: Check if the response includes *each* item from the provided ground truth answers. The order might not matter unless specified otherwise. The response might include more answers than the list. Determine the correctness *only* based on the list first and then check if the response includes answers not in the list.
    *   **Explanation:** Provide a brief explanation justifying your assessment of answer correctness, referencing specific parts of the AI response and the correct answer.
    *   **Correctness Details:** Provide a dictionary, one key for each expected answer part, and value is a boolean indicating whether each expected answer part was found.
        *   For 'Set Answer', this will be a list of attributes, one for each item/part in the "Correct Answer". Each key will be a string indicating the expected answer part, and the value will be a boolean indicating whether that part was found in the response.
    *   **Excessive Answers:** Provide a list of strings, each indicating an excessive answer part. If the response provides answers that are **not** in the "Correct Answer" list, add these answers as excessive answers. Return an empty list when there's no excessive answers in the response.

**Output Format:**

Your evaluation *must* be structured as a nested JSON dictionary with the following top-level keys: `"Answer Correctness"`. Please return NULL if any of "Prompt", "AI Response" or "Correct Answer" is empty.

The value for `"Answer Correctness"` should be a dictionary containing `"Explanation"` (a string), `"Correctness Details"` (a dictionary where each key is the expected correct answer, and the value is a boolean indicating whether the response contains the correct answer), and `"Excessive Answers"` (a list of strings indicating the excessive answers).

Make sure you return a valid JSON string. Pay special attention to quotes, commas and special characters in the JSON string. Make sure to escape all special characters and quotes in the JSON string.

**Example (Partial):**

```json
{{
  "Answer Correctness": {{
    "Explanation": "The response correctly identified Belgium and France but also includes an excessive answer, Italy.",
    "Correctness Details": {{
      "Belgium": true,
      "France": true,
    }},
    "Excessive Answers": [ "Italy" ]
  }}
}}
```

**Now, proceed with the evaluation using the provided User Prompt, AI Response, and Correct Answer.**

User Prompt (Wrapped in <prompt> and </prompt>):
<prompt>
{prompt}
</prompt>
--------------------
**  Correct Answer (Wrapped in <answer> and </answer>):
Prompt Type: {prompt_type}
<answer>
{answer}
</answer>
--------------------
AI assistant response (Wrapped in <response> and </response>):
<response>
{response}
</response>
--------------------
Rating:
""".strip()

# Ours: DeepSearchQA's grader with ONE added sentence on what an excessive answer is. Verbatim, the
# judge (GLM-4.7-Flash) listed the supporting details of OpenResearcher's long-form answers as "excessive answers", so
# fully correct failed right answers (in one run, 78 of 102 old-yes/new-no were all-parts-found answers failed for
# details only; hand check 2 of 10 were real extra candidates). With the sentence, extra candidate answers (hedging)
# still fail and explanations do not. JUDGE_TEMPLATE=deepsearchqa_clarified; deepsearchqa stays verbatim.
DSQA_CLARIFICATION = ("Supporting details, context or explanations that do not give a different answer to the "
                      "question are NOT excessive answers; only alternative or additional candidate answers are.")
_EXCESSIVE_LINE = ("Return an empty list when there's no excessive answers in the response.")
assert DSQA_TEMPLATE.count(_EXCESSIVE_LINE) == 1
DSQA_TEMPLATE_CLARIFIED = DSQA_TEMPLATE.replace(_EXCESSIVE_LINE, _EXCESSIVE_LINE + " " + DSQA_CLARIFICATION)
TEMPLATES = ("browsecomp", "browsecomp_plus", "deepsearchqa", "deepsearchqa_clarified")

CORRECT = re.compile(r"correct:\s*\**\s*(yes|no)\b", re.I)
EXTRACTED = re.compile(r"extracted_final_answer:\s*(.*)", re.I)
_CLIENT: dict = {}


def _client():
    import httpx
    loop = asyncio.get_running_loop()
    if _CLIENT.get("loop") is not loop:
        _CLIENT.update(loop=loop, client=httpx.AsyncClient(timeout=float(os.environ.get("JUDGE_TIMEOUT", "300"))))
    return _CLIENT["client"]


def parse(text: str) -> tuple[bool | None, str | None]:
    """The LAST 'correct: yes|no' (a judge that thinks aloud may quote the format first)."""
    found = CORRECT.findall(text or "")
    ex = EXTRACTED.search(text or "")
    return (found[-1].lower() == "yes" if found else None), (ex.group(1).strip() if ex else None)


def _json_objects(text: str) -> list[str]:
    """Balanced {...} spans of the text, outermost only, in order (strings are skipped when counting braces)."""
    spans, depth, start, in_str, esc = [], 0, None, False, False
    for i, ch in enumerate(text):
        if in_str:
            esc, in_str = (False, in_str) if esc else (ch == "\\", ch != '"')
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth, start = depth + 1, i if depth == 0 else start
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0:
                spans.append(text[start:i + 1])
    return spans


def _truth(value) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in ("true", "false"):
        return value.strip().lower() == "true"
    return None


def parse_dsqa(text: str) -> tuple[bool | None, dict | None]:
    """DeepSearchQA's verdict: the LAST JSON object holding "Answer Correctness" (the example in the prompt may be
    echoed first). Fully correct = every Correctness Details value true and no Excessive Answers. None when there is
    no such object, its details are empty or not booleans (a judge that answered NULL, as the prompt allows for an
    empty input, also gives None)."""
    for raw in reversed(_json_objects(text or "")):
        for candidate in (raw, re.sub(r",\s*([}\]])", r"\1", raw)):   # the prompt's own example has trailing commas
            try:
                obj = json.loads(candidate)
            except ValueError:
                continue
            ac = next((v for k, v in obj.items() if k.strip().lower() == "answer correctness"), None) \
                if isinstance(obj, dict) else None
            if not isinstance(ac, dict):
                break
            get = lambda name: next((v for k, v in ac.items() if k.strip().lower() == name), None)  # noqa: E731
            details, excessive = get("correctness details"), get("excessive answers")
            if not isinstance(details, dict) or not details:
                return None, {"answer_correctness": ac}
            truths = [_truth(v) for v in details.values()]
            if any(t is None for t in truths):
                return None, {"answer_correctness": ac}
            excessive = [e for e in (excessive or []) if str(e).strip()] if isinstance(excessive, list) else \
                ([excessive] if isinstance(excessive, str) and excessive.strip() else [])
            info = {"details": details, "excessive": excessive, "explanation": str(get("explanation") or "")[:500]}
            return all(truths) and not excessive, info
    return None, None


async def judge(question: str, response: str, correct_answer: str) -> dict:
    url = os.environ["JUDGE_URL"].rstrip("/") + "/chat/completions"
    template = os.environ.get("JUDGE_TEMPLATE", "browsecomp")
    if template not in TEMPLATES:
        raise ValueError(f"JUDGE_TEMPLATE must be one of {', '.join(TEMPLATES)} (got {template!r})")
    dsqa = template.startswith("deepsearchqa")
    if dsqa:
        content = (DSQA_TEMPLATE_CLARIFIED if template == "deepsearchqa_clarified" else DSQA_TEMPLATE).format(
            prompt=question, response=response, answer=correct_answer,
            prompt_type=os.environ.get("JUDGE_PROMPT_TYPE", "Single Answer"))
    else:
        content = (GRADER_TEMPLATE_PLUS if template == "browsecomp_plus" else GRADER_TEMPLATE).format(
            question=question, response=response, correct_answer=correct_answer)
    body = {
        "model": os.environ.get("JUDGE_MODEL", "judge"),
        "messages": [{"role": "user", "content": content}],
        "temperature": 0.0,
        "max_tokens": int(os.environ.get("JUDGE_MAX_TOKENS", "2048")),
        "chat_template_kwargs": {"enable_thinking": os.environ.get("JUDGE_THINKING", "0") == "1"},
    }
    t0, out = time.time(), {"correct": None, "extracted": None, "raw": None, "attempts": 0, "error": None}
    for attempt in range(1, int(os.environ.get("JUDGE_RETRIES", "3")) + 1):
        out["attempts"] = attempt
        try:
            r = await _client().post(url, json=body)
            r.raise_for_status()
            text = r.json()["choices"][0]["message"].get("content") or ""
            out["raw"] = text
            if dsqa:
                out["correct"], out["dsqa"] = parse_dsqa(text)
                out["extracted"] = (out["dsqa"] or {}).get("explanation")
            else:
                out["correct"], out["extracted"] = parse(text)
            if out["correct"] is not None:
                out["error"] = None
                break
            out["error"] = ("no DeepSearchQA 'Answer Correctness' JSON with boolean details in the judge's output"
                            if dsqa else "no 'correct: yes|no' in the judge's output")
        except Exception as e:  # noqa: BLE001 (judge unreachable / bad reply: retry, then invalid)
            out["error"] = repr(e)[:300]
            await asyncio.sleep(2 * attempt)
    out["seconds"] = round(time.time() - t0, 2)
    if os.environ.get("JUDGE_LOG"):
        with open(os.environ["JUDGE_LOG"], "a") as f:
            f.write(json.dumps({"question": question[:300], "response": response[-2000:],
                                "correct_answer": correct_answer, "template": template, **out},
                               ensure_ascii=False) + "\n")
    return out
