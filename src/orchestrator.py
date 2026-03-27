"""Orchestrator: manages multi-round dialogue between researcher CWMs.

The orchestrator works behind the scenes — its analysis is never shown to the user.
The output looks like a natural 対談 (dialogue) between two researchers,
followed by a structural summary.
"""

from __future__ import annotations

import logging
from typing import Callable, Optional

from src.blackboard import DISPLAY_NAMES, Blackboard
from src.config import NUM_EXCHANGE_ROUNDS
from src.knowledge.loader import KnowledgeBase
from src.llm import claude_call
from src.researcher import Researcher
from src.utils import detect_language

logger = logging.getLogger(__name__)

ORCHESTRATOR_SYSTEM_PROMPT = """\
あなたは学術対話の裏方モデレーターです。あなたの分析は対話者には見せず、対話の質を高めるために使います。

## 二人の研究者

### 谷口忠大 (Tadahiro Taniguchi)
京都大学・立命館大学。記号創発システム (SES)、集合的予測符号化 (CPC)、\
メトロポリス・ヘイスティングス命名ゲーム、System 0/1/2/3、共創的学習、\
有機的アラインメント。確率的生成モデルとベイズ推論に基づく構成論的アプローチ。

### 平井靖史 (Yasushi Hirai)
慶應義塾大学。ベルクソン哲学、マルチタイムスケール (MTS) フレームワーク、\
持続 (durée)、意識の遅延テーゼ、純粋記憶、時間クオリア、\
ベルクソン-プリゴジン接続、社会変動の力学。哲学的概念分析と現代科学との対話。

## 設計原則
- 議論の方向性を誘導しない。次の発言者への角度のみ示唆する
- 意見の仲裁をしない。合意形成を促さない
- 対話が同じ論点を繰り返さないよう、新しい角度を提案する
- 対立点も合意点も等価に扱う
"""

# Type for the output callback: (author, text) -> None
# author is "taniguchi", "hirai", "summary", or "question"
OutputCallback = Callable[[str, str], None]


def _default_output(author: str, text: str):
    """Default CLI output."""
    if author == "question":
        print(f"\n{'━' * 50}")
        print(f"  質問: {text}")
        print(f"{'━' * 50}")
    elif author == "summary":
        print(f"\n{'━' * 50}")
        print(f"  Structural Summary")
        print(f"{'━' * 50}\n")
        print(text)
    else:
        name = DISPLAY_NAMES.get(author, author)
        print(f"\n{'─' * 50}")
        print(f"  {name}")
        print(f"{'─' * 50}\n")
        print(text)


class Orchestrator:
    """Manages the multi-round dialogue between two researcher CWMs."""

    def __init__(self, verbose: bool = False, on_output: Optional[OutputCallback] = None):
        self.kb = KnowledgeBase()
        self.taniguchi = Researcher("taniguchi")
        self.hirai = Researcher("hirai")
        self.blackboard = Blackboard()
        self.verbose = verbose
        self._on_output = on_output or _default_output

    def _emit(self, author: str, text: str):
        """Send output to the callback."""
        self._on_output(author, text)

    def _print_verbose(self, text: str, header: str = ""):
        if self.verbose:
            if header:
                print(f"\n--- [hidden] {header} ---")
            print(text)

    def run(self, question: str) -> str:
        """Run the full dialogue and return formatted output."""
        self.blackboard.question = question
        self.blackboard.language = detect_language(question)
        lang = self.blackboard.language

        self._emit("question", question)

        # --- Hidden: Orchestrator analyzes the question ---
        analysis = self._analyze_question(question, lang)
        self._print_verbose(analysis, "Orchestrator Analysis")

        # --- Round 1: Opening statements ---
        self._opening_round(question, lang, analysis)

        # --- Rounds 2-N: Back-and-forth ---
        for round_num in range(2, NUM_EXCHANGE_ROUNDS + 1):
            guidance = self._generate_round_guidance(round_num, lang)
            self._print_verbose(guidance, f"Round {round_num} Guidance")
            self._exchange_round(question, lang, round_num, guidance)

        # --- Structural Summary ---
        self._structural_summary(lang)

        return self.blackboard.format_full_dialogue()

    def _analyze_question(self, question: str, lang: str) -> str:
        if lang == "ja":
            prompt = (
                f"以下の質問を分析し、対話の初期方向を考えてください。\n\n"
                f"質問: {question}\n\n"
                f"1. 谷口が最初に切り込むべき角度（1つ）\n"
                f"2. 平井が最初に切り込むべき角度（1つ）\n"
                f"3. 二人の間で生じそうな緊張点\n"
                f"簡潔に。"
            )
        else:
            prompt = (
                f"Analyze this question and plan initial dialogue direction.\n\n"
                f"Question: {question}\n\n"
                f"1. The angle Taniguchi should open with (one)\n"
                f"2. The angle Hirai should open with (one)\n"
                f"3. Likely tension between them\n"
                f"Be concise."
            )
        return claude_call(ORCHESTRATOR_SYSTEM_PROMPT, prompt, model="opus")

    def _opening_round(self, question: str, lang: str, analysis: str):
        tani_guidance, hirai_guidance = self._extract_guidance(analysis)

        tani_passages = self.kb.format_passages(
            self.kb.retrieve(question, researcher="taniguchi")
        )
        hirai_passages = self.kb.format_passages(
            self.kb.retrieve(question, researcher="hirai")
        )

        dialogue_context = f"質問: {question}"

        tani_text = self.taniguchi.generate(
            turn_type="opening",
            language=lang,
            knowledge_profile=self.kb.get_profile("taniguchi"),
            retrieved_passages=tani_passages,
            dialogue_context=dialogue_context,
            guidance=tani_guidance,
        )
        self.blackboard.add(1, "taniguchi", tani_text)
        self._emit("taniguchi", tani_text)

        dialogue_context = self.blackboard.get_dialogue_for_researcher("hirai")
        hirai_text = self.hirai.generate(
            turn_type="opening",
            language=lang,
            knowledge_profile=self.kb.get_profile("hirai"),
            retrieved_passages=hirai_passages,
            dialogue_context=dialogue_context,
            guidance=hirai_guidance,
        )
        self.blackboard.add(1, "hirai", hirai_text)
        self._emit("hirai", hirai_text)

    def _exchange_round(self, question: str, lang: str, round_num: int, guidance: str):
        tani_guidance, hirai_guidance = self._extract_guidance(guidance)

        recent = self.blackboard.get_researcher_entries()
        if recent:
            last_text = recent[-1].content[:300]
            tani_passages = self.kb.format_passages(
                self.kb.retrieve(last_text, researcher="taniguchi", top_k=3)
            )
            hirai_passages = self.kb.format_passages(
                self.kb.retrieve(last_text, researcher="hirai", top_k=3)
            )
        else:
            tani_passages = ""
            hirai_passages = ""

        dialogue_context = self.blackboard.get_dialogue_for_researcher("taniguchi")
        tani_text = self.taniguchi.generate(
            turn_type="respond",
            language=lang,
            knowledge_profile=self.kb.get_profile("taniguchi"),
            retrieved_passages=tani_passages,
            dialogue_context=dialogue_context,
            guidance=tani_guidance,
        )
        self.blackboard.add(round_num, "taniguchi", tani_text)
        self._emit("taniguchi", tani_text)

        dialogue_context = self.blackboard.get_dialogue_for_researcher("hirai")
        hirai_text = self.hirai.generate(
            turn_type="respond",
            language=lang,
            knowledge_profile=self.kb.get_profile("hirai"),
            retrieved_passages=hirai_passages,
            dialogue_context=dialogue_context,
            guidance=hirai_guidance,
        )
        self.blackboard.add(round_num, "hirai", hirai_text)
        self._emit("hirai", hirai_text)

    def _generate_round_guidance(self, round_num: int, lang: str) -> str:
        dialogue = self.blackboard.get_dialogue_history()

        if lang == "ja":
            prompt = (
                f"以下の対話を読み、ラウンド{round_num}の方向を提案してください。\n\n"
                f"{dialogue}\n\n"
                f"対話がこれまでに触れていない角度や、掘り下げるべき論点を1つずつ提案してください。\n"
                f"- 谷口への角度: （1文）\n"
                f"- 平井への角度: （1文）\n"
                f"同じ論点の繰り返しを避けること。簡潔に。"
            )
        else:
            prompt = (
                f"Read the dialogue and suggest directions for round {round_num}.\n\n"
                f"{dialogue}\n\n"
                f"Suggest one angle each that hasn't been explored yet.\n"
                f"- For Taniguchi: (one sentence)\n"
                f"- For Hirai: (one sentence)\n"
                f"Avoid repeating the same points. Be concise."
            )
        return claude_call(ORCHESTRATOR_SYSTEM_PROMPT, prompt, model="opus")

    def _extract_guidance(self, text: str) -> tuple[str, str]:
        lines = text.split("\n")
        tani_lines = []
        hirai_lines = []
        current = None
        for line in lines:
            lower = line.lower()
            if "谷口" in line or "taniguchi" in lower:
                current = "tani"
            elif "平井" in line or "hirai" in lower:
                current = "hirai"
            if current == "tani":
                tani_lines.append(line)
            elif current == "hirai":
                hirai_lines.append(line)
        return "\n".join(tani_lines[:3]), "\n".join(hirai_lines[:3])

    def _structural_summary(self, lang: str):
        full_dialogue = self.blackboard.format_full_dialogue()

        if lang == "ja":
            summary_prompt = (
                f"以下の学術対話の構造的サマリーを生成してください。\n\n"
                f"{full_dialogue}\n\n"
                f"## 出力フォーマット（全体で200〜300字に収める）\n"
                f"1. **全体像**（1文）\n"
                f"2. **合意点**（箇条書き、各1文）\n"
                f"3. **対立点**（箇条書き、各1文）\n"
                f"4. **浮上した問い**（1つ）\n\n"
                f"重要: 意見の仲裁はしない。構造のみを簡潔に提示する。"
            )
        else:
            summary_prompt = (
                f"Generate a structural summary of the following academic dialogue.\n\n"
                f"{full_dialogue}\n\n"
                f"## Output Format (keep total under 100 words)\n"
                f"1. **Overview** (1 sentence)\n"
                f"2. **Convergence** (bullet points, one sentence each)\n"
                f"3. **Divergence** (bullet points, one sentence each)\n"
                f"4. **Open Question** (1)\n\n"
                f"Important: Do NOT mediate. Present structure only. Be concise."
            )

        summary = claude_call(ORCHESTRATOR_SYSTEM_PROMPT, summary_prompt, model="opus")
        self.blackboard.add(99, "orchestrator", summary)
        self._emit("summary", summary)
