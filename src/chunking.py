import re
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

# General text-cleaning helpers

def clean_text(text: str) -> str:
    """
    Normalise line endings and remove excessive blank lines and spaces.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ")

    cleaned_lines: List[str] = []

    for line in text.splitlines():
        line = re.sub(r"[ \t]+", " ", line).strip()
        cleaned_lines.append(line)

    text = "\n".join(cleaned_lines)

    # Keep at most two consecutive line breaks.
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def split_into_paragraphs(text: str) -> List[str]:
    """
    Split text using blank lines.
    """
    text = clean_text(text)

    if not text:
        return []

    paragraphs = re.split(r"\n\s*\n", text)

    return [
        paragraph.strip()
        for paragraph in paragraphs
        if paragraph.strip()
    ]


def split_large_semantic_chunk(
    text: str,
    max_chars: int = 4000
) -> List[str]:
    """
    Safety function.

    Semantic sections should normally remain intact. However, if one section
    is extremely large, this function splits it by paragraphs rather than
    cutting it at arbitrary character positions.
    """
    text = clean_text(text)

    if not text:
        return []

    if len(text) <= max_chars:
        return [text]

    paragraphs = split_into_paragraphs(text)

    if not paragraphs:
        return [text]

    chunks: List[str] = []
    current_parts: List[str] = []
    current_length = 0

    for paragraph in paragraphs:
        paragraph_length = len(paragraph)

        if current_parts and current_length + paragraph_length + 2 > max_chars:
            chunks.append("\n\n".join(current_parts).strip())
            current_parts = []
            current_length = 0

        # A single paragraph may itself be abnormally large.
        if paragraph_length > max_chars:
            if current_parts:
                chunks.append("\n\n".join(current_parts).strip())
                current_parts = []
                current_length = 0

            sentence_parts = re.split(
                r"(?<=[.!?;:])\s+",
                paragraph
            )

            sentence_buffer: List[str] = []
            sentence_length = 0

            for sentence in sentence_parts:
                sentence = sentence.strip()

                if not sentence:
                    continue

                if (
                    sentence_buffer
                    and sentence_length + len(sentence) + 1 > max_chars
                ):
                    chunks.append(" ".join(sentence_buffer).strip())
                    sentence_buffer = []
                    sentence_length = 0

                sentence_buffer.append(sentence)
                sentence_length += len(sentence) + 1

            if sentence_buffer:
                chunks.append(" ".join(sentence_buffer).strip())

            continue

        current_parts.append(paragraph)
        current_length += paragraph_length + 2

    if current_parts:
        chunks.append("\n\n".join(current_parts).strip())

    return [chunk for chunk in chunks if chunk]


def add_context_heading(heading: str, body: str) -> str:
    """
    Place the section heading inside the chunk so that the embedding retains
    the meaning of the section.
    """
    heading = heading.strip()
    body = body.strip()

    if not heading:
        return body

    if not body:
        return heading

    if body.startswith(heading):
        return body

    return f"{heading}\n\n{body}"


def finalise_chunks(
    chunks: List[str],
    max_chars: int = 4000
) -> List[str]:
    """
    Clean chunks, remove duplicates and split only abnormally large chunks.
    """
    final_chunks: List[str] = []
    seen = set()

    for chunk in chunks:
        chunk = clean_text(chunk)

        if not chunk:
            continue

        for smaller_chunk in split_large_semantic_chunk(
            chunk,
            max_chars=max_chars
        ):
            smaller_chunk = clean_text(smaller_chunk)

            if not smaller_chunk:
                continue

            if smaller_chunk in seen:
                continue

            seen.add(smaller_chunk)
            final_chunks.append(smaller_chunk)

    return final_chunks

# Generic heading-based parser

def split_by_heading_pattern(
    text: str,
    heading_pattern: re.Pattern,
    max_chars: int = 4000,
    include_intro: bool = True
) -> List[str]:
    """
    Split a document whenever a line matches heading_pattern.

    Each resulting chunk keeps its heading and all content below it until the
    next heading.
    """
    text = clean_text(text)

    if not text:
        return []

    lines = text.splitlines()

    chunks: List[str] = []
    current_heading: Optional[str] = None
    current_body: List[str] = []
    intro_lines: List[str] = []

    def flush_current() -> None:
        nonlocal current_heading, current_body

        if current_heading is None:
            return

        body = "\n".join(current_body).strip()
        chunk = add_context_heading(current_heading, body)

        if chunk:
            chunks.append(chunk)

        current_heading = None
        current_body = []

    for line in lines:
        stripped = line.strip()

        if not stripped:
            if current_heading is not None:
                current_body.append("")
            elif intro_lines:
                intro_lines.append("")
            continue

        if heading_pattern.match(stripped):
            if current_heading is None and current_body:
                intro_lines.extend(current_body)
                current_body = []

            flush_current()
            current_heading = stripped
            current_body = []
        else:
            if current_heading is None:
                intro_lines.append(stripped)
            else:
                current_body.append(stripped)

    flush_current()

    if include_intro:
        intro = clean_text("\n".join(intro_lines))

        if intro:
            chunks.insert(0, intro)

    return finalise_chunks(chunks, max_chars=max_chars)


def split_by_known_headings(
    text: str,
    known_headings: List[str],
    max_chars: int = 4000
) -> List[str]:
    """
    Split text using a list of headings known to exist in a document.
    Matching is case-insensitive.
    """
    escaped = sorted(
        (re.escape(heading.strip()) for heading in known_headings),
        key=len,
        reverse=True
    )

    pattern = re.compile(
        rf"^(?:{'|'.join(escaped)})\s*:?\s*$",
        re.IGNORECASE
    )

    return split_by_heading_pattern(
        text=text,
        heading_pattern=pattern,
        max_chars=max_chars
    )

# Default chunker

def chunk_default(
    text: str,
    max_chars: int = 3000
) -> List[str]:
    """
    General paragraph-based fallback.

    This replaces the old 900-character sliding window. It keeps complete
    paragraphs together and uses no artificial overlap.
    """
    text = clean_text(text)

    if not text:
        return []

    paragraphs = split_into_paragraphs(text)

    chunks: List[str] = []
    current: List[str] = []
    current_length = 0

    for paragraph in paragraphs:
        paragraph_length = len(paragraph)

        if current and current_length + paragraph_length + 2 > max_chars:
            chunks.append("\n\n".join(current).strip())
            current = []
            current_length = 0

        if paragraph_length > max_chars:
            if current:
                chunks.append("\n\n".join(current).strip())
                current = []
                current_length = 0

            chunks.extend(
                split_large_semantic_chunk(
                    paragraph,
                    max_chars=max_chars
                )
            )
            continue

        current.append(paragraph)
        current_length += paragraph_length + 2

    if current:
        chunks.append("\n\n".join(current).strip())

    return finalise_chunks(chunks, max_chars=max_chars)

# First nine de-identification handbook files

def chunk_definitions(text: str) -> List[str]:
    """
    One definition per chunk.

    Expected formats include:
        “Concept”: definition
        "Concept": definition
        Concept: definition
    """
    text = clean_text(text)

    if not text:
        return []

    lines = text.splitlines()
    chunks: List[str] = []

    definition_pattern = re.compile(
        r"""^
        [“"]?
        (?P<term>[A-Za-zÀ-ÿ0-9][^:“"]{1,120}?)
        [”"]?
        \s*[:–—-]\s*
        (?P<definition>.+)
        $""",
        re.VERBOSE
    )

    current_term: Optional[str] = None
    current_lines: List[str] = []

    def flush_definition() -> None:
        nonlocal current_term, current_lines

        if current_term and current_lines:
            body = " ".join(current_lines).strip()
            chunks.append(f"{current_term}\n\n{body}")

        current_term = None
        current_lines = []

    for line in lines:
        stripped = line.strip()

        if not stripped:
            continue

        match = definition_pattern.match(stripped)

        if match:
            flush_definition()
            current_term = match.group("term").strip()
            current_lines = [match.group("definition").strip()]
        elif current_term is not None:
            current_lines.append(stripped)
        else:
            current_lines.append(stripped)

    flush_definition()

    # If the parser did not identify enough definitions, use paragraphs.
    if len(chunks) <= 1:
        return chunk_default(text, max_chars=1800)

    return finalise_chunks(chunks, max_chars=2200)


def chunk_whole_document(text: str) -> List[str]:
    """
    Keep an already-small thematic document intact.
    """
    return finalise_chunks([text], max_chars=5000)


def chunk_deidentification_techniques(text: str) -> List[str]:
    known_headings = [
        "De-identification",
        "Pseudonymisation",
        "Anonymisation",
        "Data minimisation",
        "Direct identifiers",
        "Indirect identifiers",
        "Quasi-identifiers",
        "Sensitive attributes",
        "Disclosure risk",
        "Re-identification risk"
    ]

    chunks = split_by_known_headings(
        text,
        known_headings,
        max_chars=3200
    )

    return chunks if len(chunks) > 1 else chunk_default(text, 2600)


def chunk_statistical_approaches(text: str) -> List[str]:
    known_headings = [
        "Stratified Random Sampling",
        "Macro-aggregation",
        "Macro aggregation"
    ]

    chunks = split_by_known_headings(
        text,
        known_headings,
        max_chars=3200
    )

    return chunks if len(chunks) > 1 else chunk_default(text, 2600)


def chunk_deletion_and_masking(text: str) -> List[str]:
    known_headings = [
        "Vertical deletion",
        "Record-level sub-setting",
        "Record-level subsetting",
        "Horizontal deletion",
        "Identifier substitution",
        "Masking"
    ]

    chunks = split_by_known_headings(
        text,
        known_headings,
        max_chars=3200
    )

    return chunks if len(chunks) > 1 else chunk_default(text, 2600)


def chunk_generalisation(text: str) -> List[str]:
    known_headings = [
        "Generalisation",
        "Absolute rounding",
        "Relative rounding",
        "ZIP generalisation",
        "ZIP code generalisation",
        "Date/time generalisation",
        "Date and time generalisation",
        "Period generalisation",
        "Mapping table",
        "Data Bucketing",
        "Data bucketing"
    ]

    chunks = split_by_known_headings(
        text,
        known_headings,
        max_chars=3200
    )

    return chunks if len(chunks) > 1 else chunk_default(text, 2600)


def chunk_privacy_models(text: str) -> List[str]:
    known_headings = [
        "Formal anonymisation and privacy models",
        "K-anonymity",
        "K anonymity",
        "L-diversity",
        "L diversity",
        "T-closeness",
        "T closeness",
        "δ-likeness",
        "Delta-likeness",
        "Differential Privacy",
        "Differential privacy",
        "Synthetic Data",
        "Synthetic data",
        "Avatarisation"
    ]

    chunks = split_by_known_headings(
        text,
        known_headings,
        max_chars=3500
    )

    return chunks if len(chunks) > 1 else chunk_default(text, 2800)


def chunk_utility_and_metrics(text: str) -> List[str]:
    """
    Split metric headings, numbered tables and major titled sections.
    """
    heading_pattern = re.compile(
        r"""^(?:
            Table\s+\d+.* |
            \d+(?:\.\d+)*\s+.+ |
            [A-Z][A-Za-z0-9 /,&()_-]{2,100}
        )$""",
        re.VERBOSE
    )

    chunks = split_by_heading_pattern(
        text,
        heading_pattern,
        max_chars=3500
    )

    return chunks if len(chunks) > 1 else chunk_default(text, 2800)

# GDPR chunker

ARTICLE_PATTERN = re.compile(
    r"(?im)^\s*Article\s+(\d+[a-zA-Z]?)\s*$"
)


def split_articles(text: str) -> List[Tuple[str, str]]:
    """
    Return a list of (article_number, article_text).
    """
    text = clean_text(text)
    matches = list(ARTICLE_PATTERN.finditer(text))

    if not matches:
        return []

    articles: List[Tuple[str, str]] = []

    for index, match in enumerate(matches):
        article_number = match.group(1)
        start = match.start()
        end = (
            matches[index + 1].start()
            if index + 1 < len(matches)
            else len(text)
        )

        article_text = text[start:end].strip()

        if article_text:
            articles.append((article_number, article_text))

    return articles


def chunk_article_4_definitions(article_text: str) -> List[str]:
    """
    GDPR Article 4: one numbered legal definition per chunk.
    """
    text = clean_text(article_text)

    item_pattern = re.compile(
        r"(?m)^\s*\((\d+)\)\s+"
    )

    matches = list(item_pattern.finditer(text))

    if not matches:
        return finalise_chunks([text], max_chars=3000)

    chunks: List[str] = []

    heading_end = matches[0].start()
    prefix = text[:heading_end].strip()

    for index, match in enumerate(matches):
        start = match.start()
        end = (
            matches[index + 1].start()
            if index + 1 < len(matches)
            else len(text)
        )

        item_text = text[start:end].strip()
        item_number = match.group(1)

        chunk = (
            f"GDPR Article 4 — Definition {item_number}\n\n"
            f"{item_text}"
        )

        chunks.append(chunk)

    if prefix:
        chunks.insert(
            0,
            f"GDPR Article 4 — Definitions overview\n\n{prefix}"
        )

    return finalise_chunks(chunks, max_chars=3000)


def chunk_numbered_legal_paragraphs(
    article_number: str,
    article_text: str,
    max_chars: int = 3500
) -> List[str]:
    """
    Split a GDPR article by top-level numbered paragraphs such as:
        1.
        2.
        3.

    Subparagraphs such as (a), (b), (c) remain attached to their parent.
    """
    text = clean_text(article_text)

    paragraph_pattern = re.compile(
        r"(?m)^\s*(\d+)\.\s+"
    )

    matches = list(paragraph_pattern.finditer(text))

    if not matches:
        return finalise_chunks(
            [f"GDPR Article {article_number}\n\n{text}"],
            max_chars=max_chars
        )

    chunks: List[str] = []

    prefix = text[:matches[0].start()].strip()

    for index, match in enumerate(matches):
        start = match.start()
        end = (
            matches[index + 1].start()
            if index + 1 < len(matches)
            else len(text)
        )

        paragraph_number = match.group(1)
        paragraph_text = text[start:end].strip()

        chunks.append(
            f"GDPR Article {article_number}, paragraph "
            f"{paragraph_number}\n\n{paragraph_text}"
        )

    if prefix:
        chunks.insert(
            0,
            f"GDPR Article {article_number} — Heading and overview\n\n"
            f"{prefix}"
        )

    return finalise_chunks(chunks, max_chars=max_chars)


def chunk_gdpr(text: str) -> List[str]:
    articles = split_articles(text)

    if not articles:
        return chunk_default(text, max_chars=3000)

    chunks: List[str] = []

    # Preserve any introductory text before the first Article.
    first_article_match = ARTICLE_PATTERN.search(clean_text(text))

    if first_article_match and first_article_match.start() > 0:
        intro = clean_text(text)[:first_article_match.start()].strip()

        if intro:
            chunks.append(f"GDPR extract — Document information\n\n{intro}")

    for article_number, article_text in articles:
        if article_number == "4":
            chunks.extend(chunk_article_4_definitions(article_text))
        elif article_number in {"5", "8", "89"}:
            # These are coherent and reasonably small.
            chunks.extend(
                finalise_chunks(
                    [
                        f"GDPR Article {article_number}\n\n"
                        f"{article_text}"
                    ],
                    max_chars=4200
                )
            )
        else:
            chunks.extend(
                chunk_numbered_legal_paragraphs(
                    article_number,
                    article_text,
                    max_chars=3600
                )
            )

    return finalise_chunks(chunks, max_chars=4200)

# Data Governance Act / legislation chunker

def chunk_dga(text: str) -> List[str]:
    """
    Split legislation by Article. If Recitals are present before the Articles,
    split those individually as well.
    """
    text = clean_text(text)

    article_matches = list(ARTICLE_PATTERN.finditer(text))
    chunks: List[str] = []

    if article_matches:
        preamble = text[:article_matches[0].start()].strip()

        if preamble:
            recital_pattern = re.compile(
                r"(?m)^\s*\((\d+)\)\s+"
            )

            recital_matches = list(recital_pattern.finditer(preamble))

            if recital_matches:
                preamble_intro = preamble[
                    :recital_matches[0].start()
                ].strip()

                if preamble_intro:
                    chunks.append(
                        f"Data Governance Act — Preamble\n\n"
                        f"{preamble_intro}"
                    )

                for index, match in enumerate(recital_matches):
                    start = match.start()
                    end = (
                        recital_matches[index + 1].start()
                        if index + 1 < len(recital_matches)
                        else len(preamble)
                    )

                    recital_number = match.group(1)
                    recital_text = preamble[start:end].strip()

                    chunks.append(
                        f"Data Governance Act — Recital "
                        f"{recital_number}\n\n{recital_text}"
                    )
            else:
                chunks.extend(
                    finalise_chunks(
                        [
                            f"Data Governance Act — Introductory "
                            f"provisions\n\n{preamble}"
                        ],
                        max_chars=3500
                    )
                )
        
        for index, match in enumerate(article_matches):
            article_number = match.group(1)
            start = match.start()
            end = (
                article_matches[index + 1].start()
                if index + 1 < len(article_matches)
                else len(text)
            )

            article_text = text[start:end].strip()

            chunks.extend(
                chunk_numbered_legal_paragraphs(
                    article_number,
                    article_text,
                    max_chars=3800
                )
            )

    return finalise_chunks(chunks, max_chars=4000)


        

# EDPB guideline chunkers

NUMBERED_GUIDELINE_HEADING = re.compile(
    r"""^(?:
        Executive\s+Summary |
        Introduction |
        Conclusion(?:s)?(?:\s+and\s+recommendations)? |
        Annex(?:\s+\d+)?(?:\s*[-–—:].*)? |
        \d+(?:\.\d+){0,4}\s+.+ |
        [IVXLCDM]+\.\s+.+ |
        [A-Z]\.\s+.+ |
        [a-z]\)\s+.+ |
        Example(?:\s+\d+)?(?:\s*[-–—:].*)?
    )$""",
    re.IGNORECASE | re.VERBOSE
)


def chunk_guideline(text: str) -> List[str]:
    """
    Structure-aware chunker for EDPB anonymisation and pseudonymisation
    guidelines.
    """
    chunks = split_by_heading_pattern(
        text=text,
        heading_pattern=NUMBERED_GUIDELINE_HEADING,
        max_chars=3800,
        include_intro=True
    )

    return chunks if len(chunks) > 1 else chunk_default(text, 3000)


def chunk_dpia_guideline(text: str) -> List[str]:
    """
    DPIA guideline chunker.

    Keeps major sections, lettered questions, methodology subsections,
    annexes and workflow units separate.
    """
    heading_pattern = re.compile(
        r"""^(?:
            [IVXLCDM]+\.\s+.+ |
            [A-Z]\.\s+.+ |
            [a-z]\)\s+.+ |
            Annex\s+\d+\s*[-–—:].* |
            \d+\.\s+.+ |
            Conclusions?\s+and\s+recommendations
        )$""",
        re.IGNORECASE | re.VERBOSE
    )

    chunks = split_by_heading_pattern(
        text=text,
        heading_pattern=heading_pattern,
        max_chars=3800,
        include_intro=True
    )

    if len(chunks) <= 1:
        return chunk_default(text, max_chars=3000)

    refined: List[str] = []

    nine_criteria_pattern = re.compile(
        r"(?m)^\s*([1-9])\.\s+"
    )

    for chunk in chunks:
        # Split the special nine-criteria section into one criterion per chunk.
        matches = list(nine_criteria_pattern.finditer(chunk))

        if len(matches) >= 3:
            prefix = chunk[:matches[0].start()].strip()

            if prefix:
                refined.append(prefix)

            for index, match in enumerate(matches):
                start = match.start()
                end = (
                    matches[index + 1].start()
                    if index + 1 < len(matches)
                    else len(chunk)
                )

                criterion_number = match.group(1)
                criterion_text = chunk[start:end].strip()

                refined.append(
                    f"DPIA high-risk criterion "
                    f"{criterion_number}\n\n{criterion_text}"
                )
        else:
            refined.append(chunk)

    return finalise_chunks(refined, max_chars=4000)

# Guichet application form chunker

FORM_HEADING_PATTERN = re.compile(
    r"""^(?:
        \#{{1,6}}\s+.+ |
        \d+\.\s+.+ |
        \d+\s*\.\s*.+ |
        \d+\s+.+ |
        [A-Z][A-Za-z /&()'-]{2,100}
    )$""",
    re.VERBOSE
)


def chunk_form(text: str) -> List[str]:
    """
    Split the Guichet form by major form steps and subsections.
    """
    text = clean_text(text)

    lines = text.splitlines()
    chunks: List[str] = []

    current_heading: Optional[str] = None
    current_lines: List[str] = []

    major_section_pattern = re.compile(
        r"^(?:\#\s*)?(\d+)\.?\s+(.+)$"
    )

    markdown_heading_pattern = re.compile(
        r"^#{1,6}\s+(.+)$"
    )

    def flush() -> None:
        nonlocal current_heading, current_lines

        if current_heading is None:
            return

        body = "\n".join(current_lines).strip()
        chunks.append(add_context_heading(current_heading, body))

        current_heading = None
        current_lines = []

    for line in lines:
        stripped = line.strip()

        if not stripped:
            if current_heading is not None:
                current_lines.append("")
            continue

        markdown_match = markdown_heading_pattern.match(stripped)
        section_match = major_section_pattern.match(stripped)

        is_heading = False
        heading = stripped

        if markdown_match:
            is_heading = True
            heading = markdown_match.group(1).strip()
        elif section_match:
            number = section_match.group(1)
            title = section_match.group(2).strip()

            # Avoid treating ordinary numbered checklist items as main
            # sections unless the title is reasonably short.
            if len(title) <= 120:
                is_heading = True
                heading = f"{number}. {title}"

        if is_heading:
            flush()
            current_heading = heading
            current_lines = []
        else:
            if current_heading is None:
                current_heading = "Application for Re-Use of Data"
            current_lines.append(stripped)

    flush()

    return finalise_chunks(chunks, max_chars=3500)

# LetzData user guide chunker

USER_GUIDE_HEADING_PATTERN = re.compile(
    r"""^(?:
        Introduction |
        Definitions |
        \d+\s+.+ |
        \d+(?:\.\d+){1,5}\s+.+ |
        Step\s+\d+\s*:\s*.+ |
        General\s+presentation\s+of\s+the\s+process.* |
        Resources\s+and\s+final\s+checklist |
        Final\s+checklist\s+and\s+resources
    )$""",
    re.IGNORECASE | re.VERBOSE
)


def chunk_user_guide(text: str) -> List[str]:
    """
    Split the LetzData user guide according to its numbered workflow
    hierarchy.
    """

    text = clean_text(text)

    # Remove repeated mini table-of-contents/navigation blocks
    # that appear before each major chapter.
    text = re.sub(
        r"""
        \n1\s+Identification\s+of\s+PSB\s+Data\s*
        \n2\s+Creation\s+and\s+certification.*?
        \n3\s+(?:Preparing\s+your|Completing\s+he)\s+Application.*?
        \n4\s+Submitting\s+the\s+Application.*?
        \n5\s+Decision\s+of\s+the\s+CGSD\s*
        """,
        "\n",
        text,
        flags=re.IGNORECASE | re.DOTALL | re.VERBOSE,
    )

    chunks = split_by_heading_pattern(
        text=text,
        heading_pattern=USER_GUIDE_HEADING_PATTERN,
        max_chars=3800,
        include_intro=True,
    )

    print(f"\nUser Guide total chunks: {len(chunks)}\n")

    for i, chunk in enumerate(chunks[:15], 1):
        print("=" * 80)
        print(f"USER GUIDE CHUNK {i}")
        print("=" * 80)
        print(chunk[:600])

    if len(chunks) <= 1:
        return chunk_default(text, max_chars=3000)

    return chunks

# Document routing

DOCUMENT_CHUNKERS: Dict[str, Callable[[str], List[str]]] = {
    "01_definitions.txt": chunk_definitions,
    "02_introduction.txt": chunk_whole_document,
    "03-deidentification_techniques.txt": chunk_deidentification_techniques,
    "04_statistical_approaches.txt": chunk_statistical_approaches,
    "05_deletion_and_masking.txt": chunk_deletion_and_masking,
    "06_generalisation.txt": chunk_generalisation,
    "07_micro_aggregation.txt": chunk_whole_document,
    "08_formal_anonymisation_and_privacy_models.txt": chunk_privacy_models,
    "09_utility_and_confidentiality_measures.txt": chunk_utility_and_metrics,
    "DGA.txt": chunk_dga,
    "EDPB Anonymisation.txt": chunk_guideline,
    "EDPB guideline.txt": chunk_guideline,
    "EDPB WP248(DPIA).txt": chunk_dpia_guideline,
    "GDPR.txt": chunk_gdpr,
    "Guichet Form.txt": chunk_form,
    "letzdata_user_guide.txt": chunk_user_guide,
}


def chunk_document(file_name: str, text: str) -> List[str]:
    """
    Main entry point used by rag_milvus.py.

    It selects the correct chunking strategy using the exact file name.
    Unknown files use the paragraph-based fallback.
    """
    chunker = DOCUMENT_CHUNKERS.get(file_name, chunk_default)
    chunks = chunker(text)

    if not chunks:
        raise ValueError(
            f"Chunking produced no chunks for document: {file_name}"
        )

    return chunks

# Optional diagnostic utility

def inspect_rag_docs(
    docs_dir: Path = Path("rag_docs")
) -> Dict[str, int]:
    """
    Print and return the number of chunks produced for every text file.
    """
    results: Dict[str, int] = {}

    for file_path in sorted(docs_dir.glob("*.txt")):
        text = file_path.read_text(encoding="utf-8")
        chunks = chunk_document(file_path.name, text)

        results[file_path.name] = len(chunks)

        print(
            f"{file_path.name:<55} "
            f"{len(chunks):>4} chunks"
        )

    print("-" * 70)
    print(f"Total chunks: {sum(results.values())}")

    return results


if __name__ == "__main__":
    inspect_rag_docs()