"""
答案校验器单元测试
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
from src.inference.answer_validator import AnswerValidator


class TestAnswerValidator:
    def test_mcq_valid(self):
        is_valid, answer = AnswerValidator.validate("A", "mcq")
        assert is_valid and answer == "A"

    def test_mcq_with_noise(self):
        is_valid, answer = AnswerValidator.validate("答案是: A", "mcq")
        assert is_valid and answer == "A"

    def test_multi_sorted(self):
        is_valid, answer = AnswerValidator.validate("CAB", "multi")
        assert is_valid and answer == "ABC"

    def test_multi_dedup(self):
        is_valid, answer = AnswerValidator.validate("AABBC", "multi")
        assert is_valid and answer == "ABC"

    def test_tf_valid(self):
        is_valid, answer = AnswerValidator.validate("B", "tf")
        assert is_valid and answer == "B"

    def test_tf_invalid(self):
        is_valid, answer = AnswerValidator.validate("C", "tf")
        assert not is_valid

    def test_empty(self):
        is_valid, answer = AnswerValidator.validate("", "mcq")
        assert not is_valid
