"""Find the option letter an answer to a multiple-choice question settles on.

Answers rarely consist of the letter alone. They repeat the options, explain why
the others are wrong ("Answer: C, A and B are wrong because ...") or name two.
Patterns find the places where a letter may be stated, strongest wording first;
:func:`_letter_at` then reads what surrounds the letter to decide whether it is
one choice, several, a rejected option or just the word "A".
"""

from __future__ import annotations

import re

_TYPOGRAPHY = str.maketrans({"\u2018": "'", "\u2019": "'", "\u2011": "-"})

# A capital letter that is not part of a word, an identifier or a path.
_LETTER = r"(?P<letter>[A-Z])(?!\w|['-]\w|#|\+\+|:\\)"
_CLOSING = re.compile(r"[*_)\]\"'`]{0,4}")

# Words before a statement that turn it into something else: "the wrong answer
# is A", "if the answer is A", "the next best option is A", "not option A".
_NOT_THE_ANSWER = re.compile(
    r"(?:\b(?:wrong|incorrect|other|another|tempting|worst|next|second|common|plausible|not|than"
    r"|over|unlike|eliminate|exclude|out|if|whether|unless|nor|or)|n't)[^\w.!?\n]{1,3}"
    r"(?:(?:the|my|an?)[ *_]{1,3})?(?:(?:best|correct|right|final)[ *_]{1,3})?$",
    re.IGNORECASE,
)

_HEDGE = (
    r"(?:(?:clearly|definitely|probably|(?:most\s+)?likely|therefore|thus|hence|indeed|still"
    r"|obviously|simply|I\s+think|I\s+believe)\W{1,3}){0,2}"
)
_STATED = re.compile(
    r"(?i:\b(?:"
    r"answer(?:\s+(?:to|for|in|here|based|given)\b[^.:!?\n]{0,60}?)?"
    r"\W{0,6}(?P<verb>is|would\s+be|must\s+be|should\s+be|has\s+to\s+be)\b"
    r"|answer[ \t*_]{0,4}[:=]"
    r"|(?:option|choice|pick|selection)\s+(?:is|would\s+be)\b"
    r"|(?:correct|right|best)\s+\w{1,30}\s+is\b"
    r"|(?:I|we)(?:'d|'ll|\s+would|\s+will)?\s+(?:choose|pick|select|go\s+with)\b"
    rf")\W{{0,8}}{_HEDGE}(?:not\s+(?:option\s+)?[A-Z]\W{{1,3}}but\s+(?:rather\s+)?)?"
    r"(?:(?:the\s+)?(?:option|choice|letter)\W{1,4})?)"
    # A lowercase letter counts only when it ends the line: "answer: a brute ...".
    rf"(?:{_LETTER}|(?P<lower>[a-z])(?=[^\w\n]*$))",
    re.MULTILINE,
)
_BOXED = re.compile(r"\\boxed\{\W*(?:(?:text|textbf|mathrm|mathbf)\{\W*)?(?P<letter>[A-Z])\W*\}")

# Without one of the above, several different letters in the same tier mean that
# the model listed the options, so each of these tiers has to be unanimous.
_WEAKER = (
    # A line that says only "Answer C", or a heading "Answer" above the letter
    re.compile(rf"(?m)^\W{{0,6}}(?i:(?:(?:final|correct)\s+)?answer)\W{{1,6}}{_LETTER}[^\w\n]*$"),
    # A line that has only the letter
    re.compile(rf"(?m)^\W{{0,6}}{_LETTER}[^\w\n]*$"),
    # "Answer C covers spraying", "C is the correct answer"
    re.compile(
        rf"(?m)^\W{{0,6}}(?i:(?:(?:final|correct)\s+)?answer)[^\w\n]{{1,6}}{_LETTER}"
        rf"|\b(?P<sure>[A-Z])[*_)\]]{{0,4}}\s+is\s+(?:the\s+(?:only\s+)?(?:correct|right|best)\s+"
        r"(?:answer|option|choice|one)\b|the\s+answer\b|(?:correct|right)(?=\W*$|[.,;:!)]"
        r"|\s+(?:because|since|as)\b))"
    ),
    # "B is the most urgent alert", "Alert B should be investigated first"
    re.compile(
        rf"(?m)^\W{{0,4}}(?i:(?:alert|option|choice)\s+)?{_LETTER}(?=[*_)\]]{{0,4}}\s+(?:"
        r"is\s+(?:the|my)\s+(?:most|highest|top|first|clear)\b"
        r"|(?:should|must|needs?|has|takes)\b(?!\s+not\b)[^.!?\n]{0,40}?"
        r"\b(?:first|priority|precedence|immediate)\b))"
    ),
    # "(B) text", "B. text", "B - text", "B (text)", "B, because", "B because"
    re.compile(
        rf"(?m)^\W{{0,4}}(?:{_LETTER}"
        r"(?=[^\w\n]*$|[).,;:]|\*\*|\s+(?:\(|[-\u2013\u2014]\s)|\s+(?:because|since|as)\b)"
        r"|(?P<lower>[a-z])\))"
    ),
    # "B is the most urgent"; the other options often get such lines too
    re.compile(rf"(?m)^\W{{0,4}}{_LETTER}(?=\W{{0,3}}\s+is\b)"),
    re.compile(
        r"(?i:\b(?:option|choice|answer|alert|technique|choose|pick|select|prioriti[sz]e"
        r"|(?:go(?:ing)?|start)\s+with|(?:it|alert|technique|event)\s+(?:is|(?:must|should)\s+be)"
        rf"|it's|therefore|thus|hence))\W{{1,4}}{_LETTER}"
    ),
)

# The next letter of "A and B", "A/B", "A, B, and C", "A as well as B".
_NEXT = re.compile(
    r"[ \t]*"
    r"(?P<sep>,[ \t]*(?:and|or|&)(?!\w)|[,;/&+]|(?:and/or|and|or|plus|as\s+well\s+as)\b)[ \t]*"
    r"(?:(?i:option|choice|answer)[ \t]+)?[*_(\[\"'`]{0,4}"
    r"(?P<letter>[A-Z])(?!\w|['-]\w|#)(?!\s+(?:am|think|believe|would|have)\b)[*_)\]\"`]{0,4}"
)

# After these words a lone "A" is the option; before any other word it is an article.
_NOT_AN_ARTICLE = re.compile(
    r"[ \t]+(?:because|since|as|is|was|and|or|but|with|due|for|in|on|rather|not|given|when|which"
    r"|where|that|if|over)(?![\w-])"
)

_OPTION_WORD = re.compile(r"\b(?:option|choice|answer) {1,2}[*_(\[\"`]{0,4}$", re.IGNORECASE)

# "The answer would be A if ...", "If ..., the answer would be A"
_CONDITION_AFTER = re.compile(r"\W{0,3}(?:only\s+)?(?:if|unless|when|had)\b")
# "If I had to choose one, the answer would be A" is a choice all the same.
_CONDITION_BEFORE = re.compile(
    r"\b(?:if(?!\s+I\s+(?:had\s+to|have\s+to|could|can|must|were\s+to)\b)|unless|(?<!\bI )had)\b"
    r"[^.!?\n]*$",
    re.IGNORECASE,
)
_REJECTED = re.compile(
    r"\W{0,3}(?:is|was|would\s+be)\s+(?:(?:also|clearly|obviously|simply)\s+)?"
    r"(?:wrong|incorrect|false|invalid)\b"
    r"|\W{0,3}(?:is|was|would\s+be)(?:n't|\s+not|\s+never)(?:\s+(?:the|a|an)?\s*"
    r"(?:correct|right|valid|best\s+(?:answer|option|choice)|answer)\b|\W*$|[.,;:!)])",
    re.MULTILINE,
)
# "B is not just urgent, it is critical" speaks for B.
_DENIED = re.compile(
    r"\W{0,3}(?:is|was|would\s+be)(?:n't|\s+not|\s+never)\b(?!\s+(?:just|only|merely|simply)\b)"
)

_ALL_RIGHT = re.compile(
    r"\s+(?:(?:are|were)\s+)?(?:both|all|together|combined|apply)\b"
    r"|\s+(?:are|were)\s+(?:the\s+)?(?:correct|right|true|valid|answers?|best|most)\b"
)
_CLAUSE = re.compile(r"\s+(?!(?:because|since|as|for|due|and|or)\b)[a-z]")
# "C and A only targets ...": the verb is singular, so A starts a new clause.
_SINGULAR_CLAUSE = re.compile(
    r"\s+(?!(?:is|was)\s+(?:also|equally)\b|(?:is|was)\s+(?:correct|right|true|valid)\b"
    r"|(?:as|plus|across|versus|vs|besides|unless|always|thus)\b)"
    r"(?:only|just|merely|simply|can|can't|cannot|could|would|will|[a-z]+s|(?:is|was|doe|ha)sn't)\b"
)


def extract_choice(answer: str, options: str = "ABCD") -> str | None:
    """The chosen letter, or ``None`` when the answer never commits to one.

    An explicit "answer is X" beats a bare option letter, and the last such
    statement wins because models sometimes correct themselves.
    """
    text = answer.strip().translate(_TYPOGRAPHY)
    if re.fullmatch(r"\W*[a-z]\W*", text):
        text = text.upper()
    if stated := _letters(_STATED, text, options, explicit=True):
        # "Answer: E" on a question without an option E is still the answer.
        known = [letter for letter in stated if letter is None or letter in options]
        return known[-1] if known else None
    if boxed := [m["letter"] for m in _BOXED.finditer(text) if m["letter"] in options]:
        return boxed[-1]
    for pattern in _WEAKER:
        if letters := {x for x in _letters(pattern, text, options) if x and x in options}:
            return letters.pop() if len(letters) == 1 else None
    return None


def _letters(
    pattern: re.Pattern[str], text: str, options: str, *, explicit: bool = False
) -> list[str | None]:
    """What each match commits to; ``None`` stands for several options at once."""
    found: list[str | None] = []
    for match in pattern.finditer(text):
        if _NOT_THE_ANSWER.search(text, max(0, match.start() - 40), match.start()):
            continue
        group = match.lastgroup or "letter"
        if group == "lower":
            found.append(match[group].upper())
            continue
        tail = match.end(group)
        if (
            explicit
            and (match["verb"] or "").lower().startswith("would")
            and (
                _CONDITION_AFTER.match(text, tail)
                or _CONDITION_BEFORE.search(text, max(0, match.start() - 120), match.start())
            )
        ):
            continue
        if group == "sure":
            # "A and B is correct"
            if not re.search(
                r"[A-Z]\W*(?:and|&|/)\W*$", text[max(0, match.start() - 12) : tail - 1]
            ):
                found.append(match[group])
            continue
        letter = _letter_at(text, tail, match[group], options, explicit=explicit)
        if letter != "":
            found.append(letter)
    return found


def _letter_at(text: str, end: int, first: str, options: str, *, explicit: bool) -> str | None:
    """The one letter meant, ``None`` for several, ``""`` when it is not a statement."""
    closing = _CLOSING.match(text, end)
    after = closing.end() if closing else end
    if (
        first in "AI"
        and after == end
        and re.match(r"[ \t]+[a-z]", text[end : end + 40])
        and not _NOT_AN_ARTICLE.match(text, end)
        and not _OPTION_WORD.search(text, max(0, end - 20), end - 1)
    ):
        return ""
    separators: list[str] = []
    tail = after
    while (more := _NEXT.match(text, tail)) and more["letter"] in options:
        separators.append(more["sep"])
        tail = more.end()
    if separators:
        return first if _others_start_a_clause(text, tail, separators, explicit=explicit) else None
    # "Answer: C is not guessing" states C, but "C is not guessing" alone may not.
    if _REJECTED.match(text, after) or (not explicit and _DENIED.match(text, after)):
        return ""
    return first


def _others_start_a_clause(text: str, tail: int, separators: list[str], *, explicit: bool) -> bool:
    """Whether the letters after the first one begin a remark about other options.

    "C, A and B are wrong" and "C and A only targets one account" choose C;
    "A, B and C" and "A and B are correct" choose several.
    """
    if _ALL_RIGHT.match(text, tail):
        return False
    if separators[0] in {",", ";"}:
        if len(separators) == 1:
            return bool(_CLAUSE.match(text, tail))
        # Without "Answer:", "A, B and C are harmless" is about all three.
        return explicit and bool(_CLAUSE.match(text, tail))
    return separators == ["and"] and bool(_SINGULAR_CLAUSE.match(text, tail))
