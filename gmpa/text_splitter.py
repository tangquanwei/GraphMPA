from typing import Callable, Iterable, List, Literal, Optional, Union
import re

try:
    from langchain_text_splitters import (
        CharacterTextSplitter,
        RecursiveCharacterTextSplitter,
    )
except ImportError:
    try:
        from langchain.text_splitter import (
            CharacterTextSplitter,
            RecursiveCharacterTextSplitter,
        )
    except ImportError:
        # Lightweight pure-Python fallback so GraphMPA works even without LangChain installed.
        class _BaseFallbackTextSplitter:
            def __init__(
                self,
                chunk_size: int = 4000,
                chunk_overlap: int = 200,
                length_function: Callable[[str], int] = len,
                keep_separator: Union[bool, Literal["start", "end"]] = False,
                add_start_index: bool = False,
                strip_whitespace: bool = True,
            ) -> None:
                self._chunk_size = chunk_size
                self._chunk_overlap = chunk_overlap
                self._length_function = length_function
                self._keep_separator = keep_separator
                self._add_start_index = add_start_index
                self._strip_whitespace = strip_whitespace

            def _join_docs(self, docs: List[str], separator: str) -> Optional[str]:
                text = separator.join(docs)
                if self._strip_whitespace:
                    text = text.strip()
                return text if text != "" else None

            def _merge_splits(
                self, splits: Iterable[str], separator: str
            ) -> List[str]:
                separator_len = self._length_function(separator)
                docs: List[str] = []
                current_doc: List[str] = []
                total = 0
                for d in splits:
                    _len = self._length_function(d)
                    if (
                        total + _len + (separator_len if len(current_doc) > 0 else 0)
                        > self._chunk_size
                    ):
                        if len(current_doc) > 0:
                            doc = self._join_docs(current_doc, separator)
                            if doc is not None:
                                docs.append(doc)
                            while total > self._chunk_overlap or (
                                total
                                + _len
                                + (separator_len if len(current_doc) > 0 else 0)
                                > self._chunk_size
                                and total > 0
                            ):
                                total -= self._length_function(current_doc[0]) + (
                                    separator_len if len(current_doc) > 1 else 0
                                )
                                current_doc = current_doc[1:]
                    current_doc.append(d)
                    total += _len + (separator_len if len(current_doc) > 1 else 0)
                doc = self._join_docs(current_doc, separator)
                if doc is not None:
                    docs.append(doc)
                return docs

        class CharacterTextSplitter(_BaseFallbackTextSplitter):
            pass

        class RecursiveCharacterTextSplitter(_BaseFallbackTextSplitter):
            pass


def _split_text_with_regex_from_end(
    text: str, separator: str, keep_separator: bool | str
) -> List[str]:
    if separator:
        if keep_separator:
            _splits = re.split(f"({separator})", text)
            if isinstance(keep_separator, str) and keep_separator == "start":
                splits = ["".join(i) for i in zip(_splits[1::2], _splits[0::2])]
            else:
                splits = ["".join(i) for i in zip(_splits[0::2], _splits[1::2])]
            if len(_splits) % 2 == 1:
                splits += _splits[-1:]
        else:
            splits = re.split(separator, text)
    else:
        splits = list(text)
    return [s for s in splits if s != ""]


class ChineseRecursiveTextSplitter(RecursiveCharacterTextSplitter):
    def __init__(
        self,
        separators: Optional[List[str]] = None,
        is_separator_regex: bool = True,
        chunk_size: int = 4000,
        chunk_overlap: int = 200,
        length_function: Callable[[str], int] = len,
        keep_separator: Union[bool, Literal["start", "end"]] = False,
        add_start_index: bool = False,
        strip_whitespace: bool = True,
    ) -> None:
        """Create a new ChineseRecursiveTextSplitter."""
        self._separators = separators or [
            "\n\n",
            "\n",
            "。|！|？",
            r"\.\s|\!\s|\?\s",
            r"；|;\s",
            r"，|,\s",
        ]
        self._is_separator_regex = is_separator_regex
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap
        self._length_function = length_function
        self._keep_separator = keep_separator
        self._add_start_index = add_start_index
        self._strip_whitespace = strip_whitespace

    def _split_text(self, text: str, separators: List[str]) -> List[str]:
        """Split incoming text and return chunks."""
        final_chunks = []
        separator = separators[-1]
        new_separators = []
        for i, _s in enumerate(separators):
            _separator = _s if self._is_separator_regex else re.escape(_s)
            if _s == "":
                separator = _s
                break
            if re.search(_separator, text):
                separator = _s
                new_separators = separators[i + 1 :]
                break

        _separator = separator if self._is_separator_regex else re.escape(separator)
        splits = _split_text_with_regex_from_end(text, _separator, self._keep_separator)

        _good_splits = []
        _separator = "" if self._keep_separator else separator
        for s in splits:
            if self._length_function(s) < self._chunk_size:
                _good_splits.append(s)
            else:
                if _good_splits:
                    merged_text = self._merge_splits(_good_splits, _separator)
                    final_chunks.extend(merged_text)
                    _good_splits = []
                if not new_separators:
                    final_chunks.append(s)
                else:
                    other_info = self._split_text(s, new_separators)
                    final_chunks.extend(other_info)
        if _good_splits:
            merged_text = self._merge_splits(_good_splits, _separator)
            final_chunks.extend(merged_text)
        return [
            re.sub(r"\n{2,}", "\n", chunk.strip())
            for chunk in final_chunks
            if chunk.strip() != ""
        ]

    def split_text(self, text: str) -> List[str]:
        return self._split_text(text, self._separators)


class ChineseTextSplitter(CharacterTextSplitter):
    def __init__(self, pdf: bool = False, sentence_size: int = 250, **kwargs):
        super().__init__(**kwargs)
        self.pdf = pdf
        self.sentence_size = sentence_size

    def split_text1(self, text: str) -> List[str]:
        if self.pdf:
            text = re.sub(r"\n{3,}", "\n", text)
            text = re.sub(r"\s", " ", text)
            text = text.replace("\n\n", "")
        sent_sep_pattern = re.compile(
            r'([﹒﹔﹖﹗．。！？]["’”」』]{0,2}|(?=["‘“「『]{1,2}|$))'
        )
        sent_list = []
        for ele in sent_sep_pattern.split(text):
            if sent_sep_pattern.match(ele) and sent_list:
                sent_list[-1] += ele
            elif ele:
                sent_list.append(ele)
        return sent_list

    def split_text(self, text: str) -> List[str]:
        if self.pdf:
            text = re.sub(r"\n{3,}", r"\n", text)
            text = re.sub(r"\s", " ", text)
            text = re.sub(r"\n\n", "", text)

        text = re.sub(r"([;；.!?。！？\?])([^”’])", r"\1\n\2", text)
        text = re.sub(r'(\.{6})([^"’”」』])', r"\1\n\2", text)
        text = re.sub(r'(\…{2})([^"’”」』])', r"\1\n\2", text)
        text = re.sub(
            r'([;；!?。！？\?]["’”」』]{0,2})([^;；!?，。！？\?])', r"\1\n\2", text
        )
        text = text.rstrip()
        ls = [i for i in text.split("\n") if i]
        for ele in ls:
            if len(ele) > self.sentence_size:
                ele1 = re.sub(r'([,，.]["’”」』]{0,2})([^,，.])', r"\1\n\2", ele)
                ele1_ls = ele1.split("\n")
                for ele_ele1 in ele1_ls:
                    if len(ele_ele1) > self.sentence_size:
                        ele_ele2 = re.sub(
                            r'([\n]{1,}| {2,}["’”」』]{0,2})([^\s])',
                            r"\1\n\2",
                            ele_ele1,
                        )
                        ele2_ls = ele_ele2.split("\n")
                        for ele_ele2 in ele2_ls:
                            if len(ele_ele2) > self.sentence_size:
                                ele_ele3 = re.sub(
                                    r'( ["’”」』]{0,2})([^ ])', r"\1\n\2", ele_ele2
                                )
                                ele2_id = ele2_ls.index(ele_ele2)
                                ele2_ls = (
                                    ele2_ls[:ele2_id]
                                    + [i for i in ele_ele3.split("\n") if i]
                                    + ele2_ls[ele2_id + 1 :]
                                )
                        ele_id = ele1_ls.index(ele_ele1)
                        ele1_ls = (
                            ele1_ls[:ele_id]
                            + [i for i in ele2_ls if i]
                            + ele1_ls[ele_id + 1 :]
                        )

                idx = ls.index(ele)
                ls = ls[:idx] + [i for i in ele1_ls if i] + ls[idx + 1 :]
        return ls


# Adapted from RAPTOR
def split_text(text: str, tokenizer, max_tokens: int, overlap: int = 0) -> List[str]:
    """
    Split input text into smaller chunks based on a tokenizer and max token count.
    """
    delimiters = [".", "!", "?", "\n"]
    regex_pattern = "|".join(map(re.escape, delimiters))
    sentences = re.split(regex_pattern, text)

    n_tokens = [len(tokenizer.encode(" " + sentence)) for sentence in sentences]

    chunks = []
    current_chunk = []
    current_length = 0

    for sentence, token_count in zip(sentences, n_tokens):
        if not sentence.strip():
            continue

        if token_count > max_tokens:
            sub_sentences = re.split(r"[,;:]", sentence)
            sub_token_counts = [
                len(tokenizer.encode(" " + sub_sentence))
                for sub_sentence in sub_sentences
            ]

            sub_chunk = []
            sub_length = 0

            for sub_sentence, sub_token_count in zip(sub_sentences, sub_token_counts):
                if sub_length + sub_token_count > max_tokens and sub_chunk:
                    chunks.append(" ".join(sub_chunk))
                    sub_chunk = sub_chunk[-overlap:] if overlap > 0 else []
                    sub_length = sum(
                        sub_token_counts[
                            max(0, len(sub_chunk) - overlap) : len(sub_chunk)
                        ]
                    )

                sub_chunk.append(sub_sentence)
                sub_length += sub_token_count

            if sub_chunk:
                chunks.append(" ".join(sub_chunk))

        elif current_length + token_count > max_tokens:
            if current_chunk:
                chunks.append(" ".join(current_chunk))
            current_chunk = current_chunk[-overlap:] if overlap > 0 else []
            current_length = sum(
                n_tokens[max(0, len(current_chunk) - overlap) : len(current_chunk)]
            )
            current_chunk.append(sentence)
            current_length += token_count

        else:
            current_chunk.append(sentence)
            current_length += token_count

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks
