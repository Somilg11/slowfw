from __future__ import annotations

from slowfw.app import _matches_model


class TestTupleModelMatching:
    def test_fixed_tuple_accepts_exact_length(self) -> None:
        assert _matches_model((1, "x"), tuple[int, str]) is True

    def test_fixed_tuple_rejects_too_short(self) -> None:
        assert _matches_model((1,), tuple[int, str]) is False

    def test_fixed_tuple_rejects_too_long(self) -> None:
        assert _matches_model((1, "x", 3), tuple[int, str]) is False

    def test_fixed_tuple_rejects_wrong_item_type(self) -> None:
        assert _matches_model(("x", 1), tuple[int, str]) is False

    def test_variable_tuple_accepts_any_length(self) -> None:
        assert _matches_model((), tuple[int, ...]) is True
        assert _matches_model((1, 2, 3), tuple[int, ...]) is True

    def test_variable_tuple_rejects_wrong_item_type(self) -> None:
        assert _matches_model((1, "x"), tuple[int, ...]) is False
