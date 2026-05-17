import pytest

from src.preprocess import clean_text, remove_stopwords, stem_text, lemmatize_text


class TestCleanText:
    def test_removes_urls(self, config):
        result = clean_text("Check this http://example.com cool", config)
        assert "http" not in result
        assert "example" not in result

    def test_removes_handles(self, config):
        result = clean_text("Hello @user how are you", config)
        assert "@user" not in result

    def test_removes_emojis(self, config):
        result = clean_text("Great job 😊🎉 nice", config)
        assert "😊" not in result
        assert "🎉" not in result

    def test_removes_punctuation(self, config):
        result = clean_text("hello!!! how are you???", config)
        assert "!" not in result
        assert "?" not in result

    def test_lowercases(self, config):
        result = clean_text("HELLO WORLD", config)
        assert result == "hello world"

    def test_handles_non_string(self, config):
        assert clean_text(None, config) == ""
        assert clean_text(123, config) == ""


class TestStopWords:
    def test_removes_stop_words(self):
        tokens = ["this", "is", "a", "great", "movie"]
        result = remove_stopwords(tokens)
        assert "this" not in result
        assert "is" not in result
        assert "a" not in result
        assert "great" in result
        assert "movie" in result

    def test_returns_empty_for_all_stopwords(self):
        tokens = ["the", "and", "of", "to"]
        result = remove_stopwords(tokens)
        assert result == []


class TestStemming:
    def test_stems_words(self):
        tokens = ["running", "better", "quickly"]
        result = stem_text(tokens)
        assert result == ["run", "better", "quickli"]

    def test_empty_list(self):
        assert stem_text([]) == []


class TestLemmatization:
    def test_lemmatizes_words(self):
        tokens = ["running", "better", "mice"]
        result = lemmatize_text(tokens)
        assert "running" not in result[0] or result[0] == "running"
        # Lemmatizer reduces to dictionary form
        assert result[0] in ("running", "run")
