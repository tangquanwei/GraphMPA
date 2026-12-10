"""
Mode-Seeking Preference Alignment (MSPA) utilities for GraphMPA.

Implements:
1. Preference dataset synthesis with progressive context subsets C_1 ... C_K
   (Section 3.2 and Appendix L of the ACL 2025 Findings paper).
2. Reverse-KL Mode-Seeking pairwise preference loss (Eq. 8 & Eq. 14,
   inspired by EXO, Ji et al., ICML 2024).
"""

from __future__ import annotations

import json
import os
from typing import Iterable, Optional, Sequence

from loguru import logger
from tqdm.auto import tqdm

from .llm import BaseLLM
from .rag import DEFAULT_QA_PROMPT, Rag


REASONING_SYNTHESIS_PROMPT = """Given the Question, Context, and Gold Answer below, write a concise, logical step-by-step reasoning explaining why the Gold Answer follows from the Context. Return ONLY the reasoning text (do not repeat the answer label).

Question: {question}

Context: {context}

Gold Answer: {answer}"""


def format_qa_prompt(
    question: str,
    context: Sequence[str],
    options: Optional[str] = None,
    prompt_template: str = DEFAULT_QA_PROMPT,
    numbered_context: bool = False,
) -> str:
    """Format a GraphMPA QA prompt with question, optional choices, and retrieved context."""
    q_text = f"{question}\nOptions:\n{options}" if options else question
    ctx_val = (
        "\n".join(f"[{i}] {c}" for i, c in enumerate(context, 1))
        if numbered_context
        else list(context)
    )
    return prompt_template.format(question=q_text, context=ctx_val)


def format_chosen_response(reason: str, answer: str) -> str:
    """Format preferred output y_w with structured reasoning and final answer (Appendix L)."""
    return f"###Reason: {reason.strip()}\n###Answer: {answer.strip()}"


def format_rejected_response(answer: str) -> str:
    """Format rejected output y_l containing only the bare answer without reasoning (Appendix L)."""
    return answer.strip()


def build_preference_samples(
    qa_items: Iterable[dict],
    rag: Rag,
    llm: BaseLLM,
    max_k: int = 5,
    include_empty_context: bool = False,
    max_reason_tokens: int = 192,
    prompt_template: str = DEFAULT_QA_PROMPT,
    numbered_context: bool = False,
    output_jsonl: Optional[str] = None,
) -> list[dict]:
    """
    Auto-synthesize the GraphMPA preference dataset D_pref (Section 3.2, Figure 3).

    Each item in `qa_items` should be a dict with:
      - "question": str
      - "answer": str
      - "options": Optional[str] (for multiple-choice benchmarks)
      - "reason": Optional[str] (if provided, skips LLM reasoning synthesis)

    For each query q:
      1. Retrieve top-`max_k` documents C = [d_1, ..., d_K] across graph layers.
      2. Synthesize a CoT reasoning explanation using a small-scale LLM if not provided.
      3. Construct nested context subsets C_1 = [d_1], C_2 = [d_1, d_2], ..., C_K = [d_1..d_K]
         so the aligned model learns to handle varying context sizes and noise levels.
      4. Emit TRL-compatible dicts with keys: `prompt`, `chosen`, `rejected`.
    """
    samples: list[dict] = []

    for item in tqdm(list(qa_items), desc="Building preference dataset"):
        question = str(item["question"]).strip()
        answer = str(item["answer"]).strip()
        options = item.get("options")

        retrieved = rag.retrieve(question, top_k=max_k, sort_by_embedding=True)

        reason = item.get("reason")
        if not reason:
            synth_prompt = REASONING_SYNTHESIS_PROMPT.format(
                question=f"{question}\nOptions:\n{options}" if options else question,
                context=retrieved,
                answer=answer,
            )
            reason = llm.answer_question(
                synth_prompt, max_new_tokens=max_reason_tokens
            ).strip()

        chosen = format_chosen_response(reason, answer)
        rejected = format_rejected_response(answer)

        start_k = 0 if include_empty_context else 1
        end_k = max(len(retrieved), 1)
        for k in range(start_k, end_k + 1):
            sub_context = retrieved[:k]
            prompt = format_qa_prompt(
                question=question,
                context=sub_context,
                options=options,
                prompt_template=prompt_template,
                numbered_context=numbered_context,
            )
            samples.append(
                {
                    "prompt": prompt,
                    "chosen": chosen,
                    "rejected": rejected,
                    "k": k,
                    "question": question,
                }
            )

    if output_jsonl:
        parent = os.path.dirname(output_jsonl)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(output_jsonl, "w", encoding="utf-8") as f:
            for row in samples:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        logger.info(f"Saved {len(samples)} preference samples to {output_jsonl}")

    return samples


def mode_seeking_loss(
    policy_chosen_logps,
    policy_rejected_logps,
    ref_chosen_logps,
    ref_rejected_logps,
    beta: float = 0.1,
    label_smoothing: float = 1e-3,
):
    """
    Pairwise Mode-Seeking (Reverse-KL / EXO) Preference Loss (GraphMPA Eq. 8 & 14;
    Ji et al., ICML 2024).

    Given implicit reward margin:
        logits = beta * ((log pi_theta(y_w|x) - log pi_ref(y_w|x))
                       - (log pi_theta(y_l|x) - log pi_ref(y_l|x)))

    Minimizes reverse KL divergence D_KL(p_{f_theta} || p_{r_phi}) where
    p_{f_theta} = [sigmoid(logits), sigmoid(-logits)] and
    p_{r_phi}   = [1 - eps, eps] with eps = label_smoothing.

    In HuggingFace TRL (`DPOConfig`), this corresponds to `loss_type="exo_pair"`.
    """
    import torch
    import torch.nn.functional as F

    if not (0.0 < label_smoothing < 0.5):
        raise ValueError("label_smoothing must be strictly in (0, 0.5) for reverse KL.")

    chosen_rewards = beta * (policy_chosen_logps - ref_chosen_logps)
    rejected_rewards = beta * (policy_rejected_logps - ref_rejected_logps)
    logits = chosen_rewards - rejected_rewards

    eps = torch.as_tensor(label_smoothing, dtype=logits.dtype, device=logits.device)
    log_p_w = F.logsigmoid(logits)
    log_p_l = F.logsigmoid(-logits)
    p_w = torch.sigmoid(logits)
    p_l = torch.sigmoid(-logits)

    # D_KL(p_theta || p_reward)
    losses = p_w * (log_p_w - torch.log(1.0 - eps)) + p_l * (log_p_l - torch.log(eps))
    return losses, chosen_rewards.detach(), rejected_rewards.detach()
