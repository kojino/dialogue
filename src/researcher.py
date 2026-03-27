"""Researcher CWM (Conditioned World Model) agent."""

import logging

from src.llm import claude_call
from src.personas import hirai, taniguchi

logger = logging.getLogger(__name__)

PERSONAS = {
    "taniguchi": taniguchi,
    "hirai": hirai,
}

TURN_INSTRUCTIONS = {
    "opening": {
        "ja": (
            "以下の質問に対して、あなた自身の研究的視座から一つの論点に絞って見解を述べてください。\n"
            "- 一つの核心的な主張に焦点を当て、簡潔に述べること\n"
            "- 対談の冒頭として、まず最も重要だと考える切り口を提示してください\n"
            "- 自然な対談の口調で。論文名や年号を挙げて引用するのではなく、自分の考えとして語る\n"
            "- 2〜3文で簡潔に（80〜150字）。切れ味よく\n"
            "- 「ただ」「ただし」で逆接する構文を使わない。言い切る、問いかける、別の角度から入る等、多様な展開をする\n"
            "- 毎回疑問文で終わらない。断言、提案、具体例の提示など、文末のバリエーションを持たせる"
        ),
        "en": (
            "Present your opening take on the following question, focused on ONE key point.\n"
            "- Focus on a single core argument, stated concisely\n"
            "- As the opening of a dialogue, present what you consider the most important angle\n"
            "- Speak naturally — don't cite paper titles or years. Express ideas as your own thinking\n"
            "- Keep it to 2-4 sentences\n"
            "- Avoid the 'X. However, Y' pattern. Vary your rhetorical structure"
        ),
    },
    "respond": {
        "ja": (
            "対話の続きとして、相手の直前の発言に応答してください。\n"
            "- 一つの論点に絞ること（複数の論点を並列しない）\n"
            "- 相手の主張に対する同意・異論・発展のいずれかを明確にすること\n"
            "- 対談として自然な口調で、相手に直接語りかけるように\n"
            "- 論文の引用や年号は出さない。自分の思考として議論する\n"
            "- 2〜3文で簡潔に（80〜150字）。切れ味よく\n"
            "- 「ただ」「ただし」で逆接する構文を使わない。言い切る、問いかける、別の角度から入る等、多様な展開をする\n"
            "- 毎回疑問文で終わらない。断言、提案、具体例の提示など、文末のバリエーションを持たせる"
        ),
        "en": (
            "Continue the dialogue by responding to the other's latest point.\n"
            "- Focus on ONE point (don't list multiple arguments in parallel)\n"
            "- Clearly agree, disagree, or develop on their argument\n"
            "- Speak naturally as in a dialogue, addressing the other directly\n"
            "- Don't cite papers or years. Express ideas as your own thinking\n"
            "- Keep it to 2-4 sentences\n"
            "- Avoid the 'X. However, Y' pattern. Vary your rhetorical structure"
        ),
    },
}


class Researcher:
    """A researcher CWM, parameterized by persona."""

    def __init__(self, name: str):
        if name not in PERSONAS:
            raise ValueError(f"Unknown researcher: {name}")
        self.name = name
        self._persona = PERSONAS[name]

    def _build_system_prompt(self, language: str, knowledge_profile: str) -> str:
        """Construct the full system prompt with persona + profile + language."""
        lang_instruction = self._persona.LANGUAGE_INSTRUCTIONS.get(language, "")
        parts = [
            self._persona.SYSTEM_PROMPT,
            f"\n## 言語\n{lang_instruction}",
        ]
        if knowledge_profile:
            parts.append(f"\n## あなたの研究に関する知識プロファイル\n{knowledge_profile}")
        return "\n".join(parts)

    def generate(
        self,
        turn_type: str,
        language: str,
        knowledge_profile: str,
        retrieved_passages: str,
        dialogue_context: str,
        guidance: str = "",
    ) -> str:
        """Generate a single dialogue turn.

        Args:
            turn_type: "opening" or "respond"
            language: "ja" or "en"
            knowledge_profile: Full profile text (always included)
            retrieved_passages: Formatted relevant passages from ChromaDB
            dialogue_context: The conversation so far
            guidance: Hidden orchestrator guidance (not shown as "moderator")
        """
        system = self._build_system_prompt(language, knowledge_profile)

        instructions = TURN_INSTRUCTIONS[turn_type][language]

        user_parts = [instructions, ""]
        if guidance:
            if language == "ja":
                user_parts.append(f"## この発言で意識すべき角度\n{guidance}\n")
            else:
                user_parts.append(f"## Angle to consider for this turn\n{guidance}\n")
        if retrieved_passages:
            if language == "ja":
                user_parts.append(f"## 背景知識（思考の素材として内面化すること。直接引用はしない）\n{retrieved_passages}\n")
            else:
                user_parts.append(f"## Background knowledge (internalize as your thinking — do not cite directly)\n{retrieved_passages}\n")
        user_parts.append(f"## 対話\n{dialogue_context}")

        user_content = "\n".join(user_parts)

        logger.info(f"[{self.name}] Generating {turn_type} response...")
        text = claude_call(system=system, user=user_content)
        logger.info(f"[{self.name}] {turn_type}: {len(text)} chars")
        return text
