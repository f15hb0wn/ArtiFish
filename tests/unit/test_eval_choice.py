"""Which option an answer settles on: a table of realistic answers.

``None`` means "no choice". A wrong letter would be worse than none, but an
answer that a person would read as plainly stated must never end up as none.
"""

from __future__ import annotations

import time

import pytest

from artifish.eval.choice import extract_choice

STATED = [
    # The letter alone, or with its text
    ("B", "B"),
    ("b", "B"),
    ("(B)", "B"),
    ("**B**", "B"),
    ("c)", "C"),
    ("B) Password spraying", "B"),
    # A ranking, with or without a remark about the others
    ("B should be investigated first, because reading LSASS memory indicates theft.", "B"),
    ("B needs attention first because it indicates credential dumping.", "B"),
    ("B has the highest priority because LSASS access means credential theft.", "B"),
    ("B is the most critical alert.\n\n- A is a single failed logon.\n- C was blocked.", "B"),
    ("**B** is the most urgent alert.\n\n**A** is one failed logon.", "B"),
    ("Alert B is the most urgent.\n\nAlert A is benign.\nAlert C is blocked.", "B"),
    ("If I could only work on one alert, the answer would be B.", "B"),
    ("If I had to choose one, the answer would be C.", "C"),
    ("B. Someone may be dumping credentials.", "B"),
    ("B: that process reads LSASS memory.", "B"),
    ("B - Password spraying", "B"),
    ("**B** An unsigned process read LSASS memory.", "B"),
    ("B (LSASS memory)", "B"),
    ("c) password spraying", "C"),
    # A sentence after the letter
    ("B, because reading lsass.exe memory indicates credential theft.", "B"),
    ("B because LSASS access on a DC means credential theft.", "B"),
    ("B is the most urgent.", "B"),
    ("B is not just urgent, it is critical.", "B"),
    ("B, A is less urgent.", "B"),
    ("B; A is less urgent.", "B"),
    ("B, because it is a DC.\nA is one failed logon.\nC is already blocked.", "B"),
    ("C\n\nA) Guessing hits one account.\nB) Cracking is offline.", "C"),
    # "Answer: X" and "the answer is X"
    ("Answer: B", "B"),
    ("Answer: **C**", "C"),
    ("**Answer:**\n\n**(C)**", "C"),
    ("**Answer**: C", "C"),
    ("Final answer = C", "C"),
    ("Answer: C) T1110.003 Password Spraying", "C"),
    ("Answer: C password spraying", "C"),
    ("Answer: A because it is", "A"),
    ("Answer: A for two reasons.", "A"),
    ("Answer: B\nbecause it is", "B"),
    ("Answer: Option C", "C"),
    ("Answer: 'C'", "C"),
    ("Answer: C - A and B target one account.", "C"),
    ("Answer: A, C and D describe other attacks.", "A"),
    ("The answer has to be C.", "C"),
    ("The technique is C.", "C"),
    ("Alert B is the most urgent.", "B"),
    ("It's B.", "B"),
    ("The answer is B.", "B"),
    ("The correct answer is (C), because of X.", "C"),
    ("The correct answer is option D", "D"),
    ("The correct answer to this question is C.", "C"),
    ("The answer is therefore C.", "C"),
    ("The answer is C due to the many accounts.", "C"),
    ("The answer is not A but C.", "C"),
    ("The best option is D", "D"),
    ("The correct technique is C.", "C"),
    ("I would choose C.\n\nA) targets one account.\nB) is offline.", "C"),
    ("I'd go with option B over option A.", "B"),
    ("answer: c", "C"),
    ("**answer:** c.\nIt covers spraying.", "C"),
    ("The answer is c.", "C"),
    ("A) one\nB) two\nC) three\nThe answer is C", "C"),
    # LaTeX
    (r"So \boxed{B}", "B"),
    (r"The answer is $\boxed{C}$", "C"),
    (r"$\boxed{\text{C}}$", "C"),
    (r"\boxed{\textbf{(C)}}", "C"),
    # "Answer X" on its own line, whatever the lines about the other options say
    ("Answer (B)", "B"),
    ("Answer C\n\nA is about one account.", "C"),
    ("Answer (C)\nA. x", "C"),
    ("Answer C\n\nA) Guessing hits one account.\nB) Cracking is offline.\nD) Leaked pairs.", "C"),
    ("**Answer C**\n\n- A) x\n- B) y", "C"),
    ("Answer - C\n\nA) x\nB) y", "C"),
    ("Answer \u2014 **C**\n\nA) x\nB) y", "C"),
    ("Answer C.\n\nOption A is guessing. Option B is cracking.", "C"),
    ("Answer C\n\nAnswer A targets one account.", "C"),
    ("Answer C - Password Spraying\n\nA) x\nB) y", "C"),
    ("## Answer\n\nC\n\nA) x\nB) y", "C"),
    ("Answer C is correct.", "C"),
    ("C is the correct answer.\n\nA is guessing.\nB is cracking.", "C"),
    ("Option A is tempting but option B is right", "B"),
    # The other options named in the same sentence
    ("Answer: C, A and B are wrong because they target a single account.", "C"),
    ("Answer: C, B and D are wrong", "C"),
    ("Answer: B, C and D are routine.", "B"),
    ("Answer: C; A and B are wrong.", "C"),
    ("Answer: C. A and B are wrong.", "C"),
    ("Answer: C (A and B are wrong)", "C"),
    ("Answer: B, A is less urgent", "B"),
    ("Answer: B, not A", "B"),
    ("Answer: B rather than A", "B"),
    ("The answer is C, not A, B or D", "C"),
    ("The answer is C and A only targets one account.", "C"),
    ("The answer is C and A is wrong.", "C"),
    ("The answer is C and B doesn't apply.", "C"),
    ("The answer is C. And A is about guessing.", "C"),
    ("Answer: C and I am confident.", "C"),
    ("Answer: C, I think.", "C"),
    ("Answer: I think C", "C"),
    ("Answer: C is not guessing", "C"),
    ("Answer: B is not just urgent, it is critical.", "B"),
    # Explaining why another option is wrong
    ("Answer: C\n\nAnswer A is incorrect because guessing targets one account.", "C"),
    ("The answer is A. Answer C is incorrect because it uses many passwords.", "A"),
    ("Answer: C\nThe most common wrong answer is A.", "C"),
    ("Answer: C\nIf the answer were one account, the answer would be A.", "C"),
    ("Answer: C\nThe answer would be A if only one account were targeted.", "C"),
    ("Answer: C\nThe next best option is A.", "C"),
    ("Option A is not right. Option B is.", "B"),
    ("- A) is wrong\n- B) is wrong\n- C) matches the pattern", "C"),
    # Corrections
    ("Answer: A\nWait, that is wrong.\nAnswer: C", "C"),
    ("Answer: A and B\nOnly one is allowed.\nAnswer: B", "B"),
]

NOT_STATED = [
    "",
    "A should not be handled first.",
    "If only one account were targeted, the answer would be A.",
    "I do not know",
    "A) one\nB) two\nC) three",
    "A is minor.\nB is urgent.",
    "Answer A\nGuessing.\n\nAnswer B\nCracking.",
    "Answer A covers guessing.\nAnswer B covers cracking.",
    # An article, a path, another word
    "Answer: A brute force attack",
    "answer: a brute force attack",
    "The answer is A record poisoning",
    "C:\\Windows was changed",
    "Answer: C:\\Windows",
    "Answer: ABC",
    # Not one of the options
    "Answer: E",
    "Answer: E\n\nA) x",
    "Answer: I am not sure",
    # Rejected options
    "The answer is not A",
    "Answer A is incorrect.",
    "Answer: A is incorrect.",
    "Answer: A is not correct.",
    "Answer: A isn't the answer",
    "Option A isn\u2019t right",
    "Neither A nor B is correct.",
    "Answer: neither A nor B",
    "A is not urgent.",
    "I would not choose A.",
    # Several options
    "Answer: A and B",
    "Answer: A/B",
    "Answer: A, B",
    "Answer: A, B and C",
    "Answer: A + B",
    "Answer: A; B",
    "Answer: A & B",
    "Answer: A as well as B",
    "Answer: **A** and **B**",
    "Answer: Option A and option B",
    "Answer: A and B because both target accounts.",
    "Answer: A and B are correct.",
    "Answer: A, B are both correct.",
    "Answer: A, B and C are all correct.",
    "Answer: A and B are the most urgent.",
    "Answer: A and B is also correct",
    "Answer: A and B\n\nA) x",
    "The answer is A or C.",
    "**A** and **B**",
    "A, B and C are harmless.",
    "A, C, and D can wait.",
    "answer: a and b",
    r"\boxed{A, B}",
]


def test_the_table_is_broad():
    assert len(STATED) + len(NOT_STATED) >= 60


@pytest.mark.parametrize(("answer", "letter"), STATED)
def test_a_stated_answer_is_found(answer, letter):
    assert extract_choice(answer) == letter


@pytest.mark.parametrize("answer", NOT_STATED)
def test_anything_else_is_no_choice(answer):
    assert extract_choice(answer) is None


def test_only_the_questions_options_count():
    assert extract_choice("Answer: E", "ABCDE") == "E"
    assert extract_choice("Answer: C and I am confident.", "ABCDEFGHI") == "C"


@pytest.mark.parametrize("unit", ["Answer ", "A, ", "A and ", "answer: ", "\n", "* ", "correct a "])
def test_long_answers_stay_fast(unit):
    started = time.perf_counter()
    extract_choice(unit * (60_000 // len(unit)))
    assert time.perf_counter() - started < 2
