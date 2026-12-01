"""Unit tests for env_bool."""

import pytest

from scaleoututil.env import env_bool

NAME = "SCALEOUT_TEST_ENV_BOOL"


@pytest.mark.parametrize("value", ["true", "1", "yes", "on", "TRUE", "True", "Yes", "ON", " true", "true ", "\ton\n"])
def test_true_spellings(monkeypatch, value):
    monkeypatch.setenv(NAME, value)
    assert env_bool(NAME, False) is True


@pytest.mark.parametrize("value", ["false", "0", "no", "off", "FALSE", "False", "No", "OFF", " false", "false ", "\toff\n"])
def test_false_spellings(monkeypatch, value):
    monkeypatch.setenv(NAME, value)
    assert env_bool(NAME, True) is False


@pytest.mark.parametrize("default", [True, False, None])
def test_unset_gives_default(monkeypatch, default):
    monkeypatch.delenv(NAME, raising=False)
    assert env_bool(NAME, default) is default


@pytest.mark.parametrize("value", ["", "   "])
def test_empty_gives_default(monkeypatch, value):
    monkeypatch.setenv(NAME, value)
    assert env_bool(NAME, True) is True
    assert env_bool(NAME, False) is False


@pytest.mark.parametrize("value", ["2", "y", "n", "enabled", "tru", "fals e", "none"])
def test_invalid_value_raises_naming_variable(monkeypatch, value):
    monkeypatch.setenv(NAME, value)
    with pytest.raises(ValueError, match=NAME):
        env_bool(NAME, True)


@pytest.mark.parametrize("default", [True, False, None])
def test_invalid_value_non_strict_warns_and_gives_default(monkeypatch, default):
    monkeypatch.setenv(NAME, "maybe")
    with pytest.warns(UserWarning, match=NAME):
        assert env_bool(NAME, default, strict=False) is default


def test_valid_value_non_strict_does_not_warn(monkeypatch, recwarn):
    monkeypatch.setenv(NAME, "off")
    assert env_bool(NAME, True, strict=False) is False
    assert not recwarn.list
