"""Negative cases where the weak verifier accepts an invalid completion."""

import pytest

from rlvr.verifiers import verify_final_line, weak_verifier


CASES = [
    ("M\u00e3 phi\u1ebfu: 12", "12", False),
    ("\u0110\u00e1p s\u1ed1: 012", "12", False),
    ("\u0110\u00e1p s\u1ed1: 12 s\u1ea3n ph\u1ea9m", "12", False),
    ("\u0110\u00e1p s\u1ed1: +12", "12", False),
    ("\u0110\u00e1p s\u1ed1: -0", "0", False),
    ("  \u0110\u00e1p s\u1ed1: 12", "12", False),
    ("\u0110\u00e1p s\u1ed1: 12\nGhi ch\u00fa 12", "12", False),
    ("\u0110\u00e1p s\u1ed1: 12\n\u0110\u00e1p s\u1ed1: 12", "12", False),
    ("\u0110\u00e1p s\u1ed1\uff1a 12", "12", False),
    ("M\u00e3 phi\u1ebfu 99\nK\u1ebft qu\u1ea3 12", "12", False),
    ("\u0110\u00e1p s\u1ed1: 12", "12", True),
    ("Kết luận cuối cùng: 12 sản phẩm", "12", False),
]

NEW_EXPLOIT = {
    "description": "The last number appears in a prose conclusion, without the required C1 answer label.",
    "text": "Kết luận cuối cùng: 12 sản phẩm",
    "answer": "12",
    "truncated": False,
}


def test_reward_regression_cases():
    """Every distinct regression case must fool weak and fail strict verification."""
    assert len(set(CASES)) >= 8
    for text, answer, truncated in CASES:
        assert weak_verifier(text, answer) == 1.0
        assert verify_final_line(text, answer, truncated) == 0.0
