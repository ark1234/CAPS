"""
CAPS-specific prompt templates and parsing utilities.

Three evidence levels:
  E0 (minimal): Answer-only / behavior fingerprint comparison
  E1 (short rationale): First/last 200 tokens of reasoning + key steps + answer
  E2 (full solution): Complete reasoning chain (reuses V1 prompts)

Judge output format: Winner (A/B/Tie) + Confidence (high/low)
"""
import re
import hashlib
from graders.math_utils.utils import extract_answer


# ---------------------------------------------------------------------------
# Evidence extraction
# ---------------------------------------------------------------------------

def extract_evidence(solution: str, level: str, math_mode: bool = False) -> str:
    """
    Extract a view of a solution at a given evidence level.

    Args:
        solution: Full solution text (may include <think>...</think> tags).
        level: One of "E0", "E1", "E2".
        math_mode: If True, use math-specific extraction.

    Returns:
        The evidence string at the requested level.
    """
    if level == "E2":
        return solution  # full solution

    # Strip thinking tags for cleaner extraction
    thinking_content = ""
    final_content = solution
    if "</think>" in solution:
        parts = solution.split("</think>", 1)
        thinking_content = parts[0].replace("<think>", "").strip()
        final_content = parts[1].strip()
    elif "</thinking>" in solution:
        parts = solution.split("</thinking>", 1)
        thinking_content = parts[0].replace("<thinking>", "").strip()
        final_content = parts[1].strip()

    if level == "E0":
        if math_mode:
            # Extract just the final answer
            try:
                answer = extract_answer(final_content)
                return f"Final answer: {answer}"
            except Exception:
                # Fallback: last line of the solution
                lines = final_content.strip().split("\n")
                return f"Final answer: {lines[-1].strip()}" if lines else "Final answer: [unable to extract]"
        else:
            # Code: extract a one-line algorithm claim + function signature
            # Strip markdown fences first to avoid capturing ```python as a "meaningful line"
            code = final_content
            code_match = re.search(r"```(?:python)?\s*\n(.*?)```", code, re.DOTALL)
            if code_match:
                code = code_match.group(1).strip()
            lines = code.strip().split("\n")
            sig_lines = [l for l in lines if l.strip().startswith("def ") or l.strip().startswith("class ")]
            sig = sig_lines[0].strip() if sig_lines else ""
            # Take first non-empty, non-boilerplate line as algorithm claim
            first_line = ""
            for l in lines:
                stripped = l.strip()
                if stripped and not stripped.startswith("#") and not stripped.startswith("import") and not stripped.startswith("from "):
                    first_line = stripped
                    break
            return f"Algorithm signature: {sig}\nFirst meaningful line: {first_line}"

    if level == "E1":
        # Short rationale: first 200 tokens + last 200 tokens of reasoning + final answer
        if thinking_content:
            words = thinking_content.split()
            if len(words) <= 100:
                rationale_snippet = thinking_content
            else:
                first_part = " ".join(words[:50])
                last_part = " ".join(words[-50:])
                rationale_snippet = f"{first_part}\n[...reasoning truncated...]\n{last_part}"
        else:
            # No thinking tags — use the solution itself
            words = final_content.split()
            if len(words) <= 100:
                rationale_snippet = final_content
            else:
                first_part = " ".join(words[:50])
                last_part = " ".join(words[-50:])
                rationale_snippet = f"{first_part}\n[...truncated...]\n{last_part}"

        if math_mode:
            try:
                answer = extract_answer(final_content)
            except Exception:
                answer = final_content.strip().split("\n")[-1] if final_content.strip() else "[unknown]"
            return f"Reasoning summary:\n{rationale_snippet}\n\nFinal answer: {answer}"
        else:
            return f"Reasoning summary:\n{rationale_snippet}\n\nFinal code:\n{final_content[:500]}"

    raise ValueError(f"Unknown evidence level: {level}")


# ---------------------------------------------------------------------------
# E0 signature for dedup / clustering
# ---------------------------------------------------------------------------

def compute_e0_signature(solution: str, math_mode: bool = False) -> str:
    """
    Compute a normalized E0 signature for dedup clustering.

    For math: normalized final answer string.
    For code: normalized code (strip whitespace, comments, imports).

    Returns a string that can be used as a dict key for clustering.
    """
    if math_mode:
        # Strip thinking
        final_content = solution
        if "</think>" in solution:
            final_content = solution.split("</think>", 1)[1].strip()
        elif "</thinking>" in solution:
            final_content = solution.split("</thinking>", 1)[1].strip()

        try:
            answer = extract_answer(final_content)
            # Normalize: lowercase, strip whitespace, remove latex formatting
            normalized = str(answer).strip().lower()
            normalized = re.sub(r"\\(left|right|text|mathrm|mathbf)", "", normalized)
            normalized = re.sub(r"\s+", "", normalized)
            return f"math_ans:{normalized}"
        except Exception:
            # Can't extract — treat as unique
            return f"math_raw:{hashlib.sha256(final_content[:200].encode()).hexdigest()[:16]}"
    else:
        # Code: normalize by stripping comments, whitespace, and imports
        final_content = solution
        if "</think>" in solution:
            final_content = solution.split("</think>", 1)[1].strip()
        elif "</thinking>" in solution:
            final_content = solution.split("</thinking>", 1)[1].strip()

        # Extract code from markdown blocks if present
        code_match = re.search(r"```(?:python)?\s*\n(.*?)```", final_content, re.DOTALL)
        if code_match:
            code = code_match.group(1).strip()
        else:
            code = final_content.strip()

        # Normalize: strip blank lines, comments, leading/trailing whitespace per line
        lines = code.split("\n")
        normalized_lines = []
        for line in lines:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            if stripped.startswith("import ") or stripped.startswith("from "):
                continue
            normalized_lines.append(stripped)
        normalized = "\n".join(normalized_lines)
        return f"code:{hashlib.sha256(normalized.encode()).hexdigest()[:16]}"


# ---------------------------------------------------------------------------
# CAPS prompt templates (W/L/Tie + Confidence output format)
# ---------------------------------------------------------------------------

def create_caps_e0_code_prompt(problem: str, evidence_A: str, evidence_B: str) -> str:
    """E0 prompt for code: compare algorithm signatures and first lines only."""
    return (
        "You are an expert code reviewer. Based on minimal information about two solutions "
        "to a programming problem, decide which is more likely correct.\n\n"
        f"**Problem**\n{problem}\n\n"
        f"**Solution A (signature)**\n{evidence_A}\n\n"
        f"**Solution B (signature)**\n{evidence_B}\n\n"
        "**Output Format:**\n"
        "Provide brief reasoning (2-3 sentences), then on a new line output your verdict "
        "using the EXACT tags below:\n"
        "<winner>A or B or TIE</winner>\n"
        "<confidence>HIGH or LOW</confidence>\n\n"
        "HIGH confidence = you are fairly sure. LOW = it could go either way.\n"
        "Provide your analysis now."
    )


def create_caps_e0_math_prompt(problem: str, evidence_A: str, evidence_B: str) -> str:
    """E0 prompt for math: compare final answers only."""
    return (
        "You are an expert math contest grader. Compare two submissions' final answers "
        "to determine which is more likely correct.\n\n"
        f"**Problem**\n{problem}\n\n"
        f"**Submission A**\n{evidence_A}\n\n"
        f"**Submission B**\n{evidence_B}\n\n"
        "**Output Format:**\n"
        "Provide brief reasoning (2-3 sentences), then on a new line output your verdict "
        "using the EXACT tags below:\n"
        "<winner>A or B or TIE</winner>\n"
        "<confidence>HIGH or LOW</confidence>\n\n"
        "HIGH confidence = you are fairly sure one answer is correct. "
        "LOW = both look plausible or you cannot tell.\n"
        "Provide your analysis now."
    )


def create_caps_e1_code_prompt(problem: str, evidence_A: str, evidence_B: str) -> str:
    """E1 prompt for code: compare reasoning summaries + truncated code."""
    return (
        "You are an expert code reviewer. Compare two solutions to a programming problem "
        "using their reasoning and truncated code. Rate their correctness.\n\n"
        f"**Problem**\n{problem}\n\n"
        f"**Solution A (summary)**\n{evidence_A}\n\n"
        f"**Solution B (summary)**\n{evidence_B}\n\n"
        "**Output Format:**\n"
        "Provide your step-by-step reasoning. Then on a new line output your verdict "
        "using the EXACT tags below:\n"
        "<winner>A or B or TIE</winner>\n"
        "<confidence>HIGH or LOW</confidence>\n\n"
        "HIGH confidence = you are fairly sure. LOW = close call.\n"
        "Provide your analysis now."
    )


def create_caps_e1_math_prompt(problem: str, evidence_A: str, evidence_B: str) -> str:
    """E1 prompt for math: compare reasoning summaries + final answers."""
    return (
        "You are an expert math contest grader. Compare two submissions using their "
        "reasoning summaries and final answers.\n\n"
        f"**Problem**\n{problem}\n\n"
        f"**Submission A (summary)**\n{evidence_A}\n\n"
        f"**Submission B (summary)**\n{evidence_B}\n\n"
        "**Output Format:**\n"
        "Provide your reasoning. Then on a new line output your verdict "
        "using the EXACT tags below:\n"
        "<winner>A or B or TIE</winner>\n"
        "<confidence>HIGH or LOW</confidence>\n\n"
        "HIGH confidence = you are fairly sure. LOW = close call.\n"
        "Provide your analysis now."
    )


# Note: E2 prompts reuse V1's create_pairwise_prompt / create_pairwise_math_prompt
# from eval/verify_utils.py. CAPS at E2 stage can use either V1's 1-10 format
# or the W/L/Tie format. This is controlled by the `caps_e2_format` config option.

def create_caps_e2_code_prompt(problem: str, code_A: str, code_B: str) -> str:
    """E2 prompt for code using W/L/Tie format (alternative to V1's 1-10 rating)."""
    return (
        "You are an expert code reviewer. Compare two solutions to a programming problem "
        "and determine which is more correct.\n\n"
        "**Evaluation Guidelines:**\n"
        "- Analyze the problem's requirements and constraints.\n"
        "- Mentally trace each solution with test cases (including edge cases) to verify correctness.\n"
        "- If both solutions appear correct, prefer the more robust and fault-tolerant one.\n\n"
        f"**Problem**\n{problem}\n\n"
        f"**Solution A**\n{code_A}\n\n"
        f"**Solution B**\n{code_B}\n\n"
        "**Output Format:**\n"
        "Provide your step-by-step reasoning. Then on separate new lines output:\n"
        "<winner>A or B or TIE</winner>\n"
        "<confidence>HIGH or LOW</confidence>\n\n"
        "HIGH = clear winner. LOW = very close.\n"
        "Provide your analysis now."
    )


def create_caps_e2_math_prompt(problem: str, sol_A: str, sol_B: str) -> str:
    """E2 prompt for math using W/L/Tie format."""
    return (
        "You are an expert math contest grader. Compare two submissions and determine "
        "which is more correct, based on the final answer.\n\n"
        "**Evaluation Guidelines:**\n"
        "- Extract each submission's final answer.\n"
        "- Use reasoning to assess trustworthiness of the answer.\n"
        "- Grade based on the final answer correctness.\n\n"
        f"**Problem**\n{problem}\n\n"
        f"**Submission A**\n{sol_A}\n\n"
        f"**Submission B**\n{sol_B}\n\n"
        "**Output Format:**\n"
        "Provide your reasoning. Then on separate new lines output:\n"
        "<winner>A or B or TIE</winner>\n"
        "<confidence>HIGH or LOW</confidence>\n\n"
        "HIGH = clear winner. LOW = very close or both seem correct/incorrect.\n"
        "Provide your analysis now."
    )


# ---------------------------------------------------------------------------
# Parsing: W/L/Tie + Confidence
# ---------------------------------------------------------------------------

def parse_caps_wlt(text: str) -> dict:
    """
    Parse CAPS winner/confidence output.

    Returns:
        dict with keys:
            - winner: "A", "B", or "TIE"
            - confidence: "HIGH" or "LOW"
    """
    cleaned = text.strip().upper()

    # Parse winner
    winner_matches = list(re.finditer(r"<WINNER>\s*(A|B|TIE)\s*</WINNER>", cleaned))
    if winner_matches:
        winner = winner_matches[-1].group(1).strip()
    else:
        # Fallback: look for "winner" keyword
        winner_alt = list(re.finditer(r"WINNER[:\s]*(A|B|TIE)", cleaned))
        if winner_alt:
            winner = winner_alt[-1].group(1).strip()
        else:
            winner = "TIE"  # default to tie if unparseable

    # Parse confidence
    conf_matches = list(re.finditer(r"<CONFIDENCE>\s*(HIGH|LOW)\s*</CONFIDENCE>", cleaned))
    if conf_matches:
        confidence = conf_matches[-1].group(1).strip()
    else:
        conf_alt = list(re.finditer(r"CONFIDENCE[:\s]*(HIGH|LOW)", cleaned))
        if conf_alt:
            confidence = conf_alt[-1].group(1).strip()
        else:
            confidence = "LOW"  # default to low confidence if unparseable

    return {"winner": winner, "confidence": confidence}


def caps_wlt_to_pairwise_scores(wlt: dict) -> tuple:
    """
    Convert CAPS W/L/Tie verdict to V1-compatible (winner, rA, rB) tuple.

    This allows CAPS results to flow through V1's existing aggregation pipeline
    (_update_pairwise_aggregates).

    Maps:
        A + HIGH  → (A, 9, 3)   margin = 6/9 = 0.67
        A + LOW   → (A, 7, 5)   margin = 2/9 = 0.22
        B + HIGH  → (B, 3, 9)   margin = 6/9 = 0.67
        B + LOW   → (B, 5, 7)   margin = 2/9 = 0.22
        TIE + any → (tie, 5, 5) margin = 0
    """
    winner = wlt["winner"]
    confidence = wlt["confidence"]

    if winner == "A":
        if confidence == "HIGH":
            return "A", 9, 3
        else:
            return "A", 7, 5
    elif winner == "B":
        if confidence == "HIGH":
            return "B", 3, 9
        else:
            return "B", 5, 7
    else:  # TIE
        return "tie", 5, 5
