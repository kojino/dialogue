"""Extract source materials and generate structured knowledge profiles using Claude."""

import logging
import os
import re
from pathlib import Path

import anthropic
import fitz  # pymupdf

from src.config import (
    ANTHROPIC_API_KEY,
    HIRAI_DIR,
    MODEL,
    PROFILES_DIR,
    TANIGUCHI_DIR,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def extract_text_from_pdf(path: Path, max_pages: int = 50) -> str:
    """Extract text from PDF using pymupdf. Returns empty string if garbled."""
    try:
        doc = fitz.open(str(path))
        texts = []
        for i in range(min(max_pages, len(doc))):
            text = doc[i].get_text()
            if text.strip():
                texts.append(text)
        doc.close()
        full_text = "\n".join(texts)

        # Detect garbled output: high ratio of replacement/unusual chars
        if len(full_text) < 100:
            return ""
        ascii_printable = sum(1 for c in full_text if c.isascii() and c.isprintable())
        cjk = sum(1 for c in full_text if "\u3000" <= c <= "\u9fff" or "\uff00" <= c <= "\uffef")
        readable_ratio = (ascii_printable + cjk) / len(full_text)
        if readable_ratio < 0.5:
            logger.warning(f"Skipping garbled PDF: {path.name} (readable ratio: {readable_ratio:.2f})")
            return ""
        return full_text
    except Exception as e:
        logger.error(f"Failed to extract {path.name}: {e}")
        return ""


def extract_text_from_md(path: Path) -> str:
    """Read markdown file, strip OCR artifacts (single-char lines from arXiv metadata)."""
    text = path.read_text(encoding="utf-8", errors="replace")
    # Strip runs of single-character lines (arXiv metadata noise)
    lines = text.split("\n")
    cleaned = []
    single_char_run = 0
    for line in lines:
        stripped = line.strip()
        if len(stripped) <= 1 and stripped not in ("", "#"):
            single_char_run += 1
            if single_char_run > 3:
                continue
        else:
            single_char_run = 0
            cleaned.append(line)
    return "\n".join(cleaned)


def load_all_materials(researcher_dir: Path) -> list[dict]:
    """Load all readable materials from a researcher's directory."""
    materials = []
    md_stems = set()

    # First pass: collect .md file stems
    for f in researcher_dir.iterdir():
        if f.suffix == ".md":
            md_stems.add(f.stem)

    for f in sorted(researcher_dir.iterdir()):
        if f.name.startswith("."):
            continue

        text = ""
        if f.suffix == ".md":
            text = extract_text_from_md(f)
        elif f.suffix == ".pdf":
            # Skip if .md version exists
            if f.stem in md_stems:
                logger.info(f"Skipping PDF (md exists): {f.name}")
                continue
            text = extract_text_from_pdf(f)
        elif f.suffix == ".txt":
            text = f.read_text(encoding="utf-8", errors="replace")
        else:
            continue

        if text.strip():
            materials.append({"filename": f.name, "text": text})
            logger.info(f"Loaded: {f.name} ({len(text)} chars)")
        else:
            logger.warning(f"Empty/garbled: {f.name}")

    return materials


def build_profile(client: anthropic.Anthropic, researcher: str, materials: list[dict]) -> str:
    """Use Claude to generate a structured knowledge profile from materials."""

    # Concatenate materials with source labels
    source_texts = []
    for m in materials:
        source_texts.append(f"=== SOURCE: {m['filename']} ===\n{m['text'][:15000]}\n")
    all_sources = "\n".join(source_texts)

    # Truncate if too large for a single call (~180K token budget)
    if len(all_sources) > 500000:
        all_sources = all_sources[:500000] + "\n\n[... truncated ...]"

    if researcher == "taniguchi":
        prompt = TANIGUCHI_PROFILE_PROMPT
    else:
        prompt = HIRAI_PROFILE_PROMPT

    logger.info(f"Generating {researcher} profile ({len(all_sources)} chars of source)...")

    response = client.messages.create(
        model=MODEL,
        max_tokens=8000,
        messages=[
            {"role": "user", "content": f"{prompt}\n\n---\n\n{all_sources}"}
        ],
    )
    return response.content[0].text


TANIGUCHI_PROFILE_PROMPT = """\
以下は谷口忠大（Tadahiro Taniguchi）の著書・論文群です。これらを精読し、谷口の研究者としての知的世界を構造化した知識プロファイルを生成してください。

## 要件
- 言語: 日本語と英語の両方で概念を記述（例: 記号創発システム (Symbol Emergence Systems)）
- 各概念について: (1) 定義、(2) 他の概念との関係、(3) 谷口独自の主張・立場
- 谷口の論文からの具体的な引用・定式化を含める
- 谷口の知的スタイル（構成論的、ベイズ推論、身体性への着目など）を捉える

## 構造
1. **研究者概要**: 所属、分野、知的系譜
2. **中核概念群**:
   - 記号創発システム (SES)
   - 集合的予測符号化 (CPC)
   - メトロポリス・ヘイスティングス命名ゲーム (MHNG)
   - System 0/1/2/3 フレームワーク
   - 共創的学習 (Co-creative Learning)
   - 有機的アラインメント (Organic Alignment)
   - 自由エネルギー原理の社会拡張
3. **方法論的特徴**: 確率的生成モデル、ベイズ推論、ロボット実装
4. **哲学的対話**: ベルクソン（平井との共同研究）、パース記号論、ピアジェ
5. **主要な主張**: 言語の創発性、身体性と意味、LLMの限界と可能性
6. **他の研究者との差異**: 従来のAIアプローチ、強化学習ベースのアラインメントとの違い"""

HIRAI_PROFILE_PROMPT = """\
以下は平井靖史（Yasushi Hirai）の論文群です。これらを精読し、平井の研究者としての知的世界を構造化した知識プロファイルを生成してください。

## 要件
- 言語: 日本語と英語の両方で概念を記述（例: 持続 (durée)）
- 各概念について: (1) 定義、(2) ベルクソン原典との関係、(3) 平井独自の解釈・発展
- 平井の論文からの具体的な引用を含める
- 平井の知的スタイル（厳密なテクスト分析、現代科学との接続、概念の精密化）を捉える

## 構造
1. **研究者概要**: 所属、分野、知的系譜
2. **中核概念群**:
   - マルチタイムスケール (MTS) フレームワーク
   - 持続のリズム (rythmes de la durée) と時間スケールの多元論
   - 意識の遅延テーゼ (Delay Thesis of Consciousness)
   - 純粋記憶 (Pure Memory) のMTS解釈
   - 時間クオリア (Time Qualia)
   - ベルクソン-プリゴジン接続 (Bergson-Prigogine Framework)
   - 社会変動のベルクソン的力学 (Closed → Open Society)
3. **方法論的特徴**: 概念分析、現象学的アプローチ、科学との対話
4. **学際的対話**: 谷口との共同研究 (System 0/1/2/3)、物理学（プリゴジン、スペクトル理論）、神経科学
5. **主要な主張**: 時間の不可逆性、記憶と過去の存在論、汎心論への態度
6. **現代的意義**: AI・認知科学への哲学的貢献、記号創発との接点"""


def main():
    PROFILES_DIR.mkdir(parents=True, exist_ok=True)

    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

    # Taniguchi
    tani_path = PROFILES_DIR / "taniguchi.md"
    if not tani_path.exists():
        logger.info("=== Loading Taniguchi materials ===")
        tani_materials = load_all_materials(TANIGUCHI_DIR)
        tani_profile = build_profile(client, "taniguchi", tani_materials)
        tani_path.write_text(tani_profile, encoding="utf-8")
        logger.info(f"Taniguchi profile saved ({len(tani_profile)} chars)")
    else:
        logger.info("Taniguchi profile already exists, skipping.")

    # Hirai
    hirai_path = PROFILES_DIR / "hirai.md"
    if not hirai_path.exists():
        logger.info("=== Loading Hirai materials ===")
        hirai_materials = load_all_materials(HIRAI_DIR)
        hirai_profile = build_profile(client, "hirai", hirai_materials)
        hirai_path.write_text(hirai_profile, encoding="utf-8")
        logger.info(f"Hirai profile saved ({len(hirai_profile)} chars)")
    else:
        logger.info("Hirai profile already exists, skipping.")


if __name__ == "__main__":
    main()
