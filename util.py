import importlib.util
import json
import os
import re
import statistics
import sys
from functools import cache

import faiss
import jsonlines
import numpy as np
import pyarrow.parquet as pq
from loguru import logger

from gmpa.embed import STEmbedder
from gmpa.llm import BaseLLM, HF_LLM, MistralLLM

# Configure via environment variables instead of hardcoded machine paths:
#   export GRAPHMPA_DATA_DIR=/path/to/datasets
#   export GRAPHMPA_MODEL_DIR=/path/to/local/models   # optional; defaults to HuggingFace Hub IDs
DATA_DIR = os.environ.get("GRAPHMPA_DATA_DIR", "./datasets")
MODEL_DIR = os.environ.get("GRAPHMPA_MODEL_DIR", "")


def _model_id(hf_repo: str, local_name: str) -> str:
    """Resolve model path from GRAPHMPA_MODEL_DIR if set, otherwise return HuggingFace Hub ID."""
    if MODEL_DIR:
        return os.path.join(MODEL_DIR, local_name)
    return hf_repo


DATA_PATH: dict[str, dict[str, str]] = {
    "qasper": {
        "test": os.path.join(DATA_DIR, "qasper/test.parquet"),
        "val": os.path.join(DATA_DIR, "qasper/val.parquet"),
        "train": os.path.join(DATA_DIR, "qasper/train.parquet"),
    },
    "quality": {
        "dev": os.path.join(DATA_DIR, "QuALITY.v1.0.1/QuALITY.v1.0.1.htmlstripped.dev"),
        "test": os.path.join(DATA_DIR, "QuALITY.v1.0.1/QuALITY.v1.0.1.htmlstripped.test"),
        "train": os.path.join(DATA_DIR, "QuALITY.v1.0.1/QuALITY.v1.0.1.htmlstripped.train"),
    },
    "narrativeqa": {
        "qaps": os.path.join(DATA_DIR, "narrativeqa/qaps.csv"),
        "summaries": os.path.join(DATA_DIR, "narrativeqa/third_party/wikipedia/summaries.csv"),
        "documents": os.path.join(DATA_DIR, "narrativeqa/documents.csv"),
    },
    "riddlesense": {
        "train": os.path.join(DATA_DIR, "riddle_sense/data/train-00000-of-00001-4fd13466bedac037.parquet"),
        "val": os.path.join(DATA_DIR, "riddle_sense/data/validation-00000-of-00001-5ec8f4b8449d47bf.parquet"),
        "test": os.path.join(DATA_DIR, "riddle_sense/data/test-00000-of-00001-bd025d2cce659c20.parquet"),
    },
    "openbookqa": {
        "train": os.path.join(DATA_DIR, "openbookqa/main/train-00000-of-00001.parquet"),
        "test": os.path.join(DATA_DIR, "openbookqa/main/test-00000-of-00001.parquet"),
        "val": os.path.join(DATA_DIR, "openbookqa/main/validation-00000-of-00001.parquet"),
    },
    "pubmed_qa": {
        "train": os.path.join(DATA_DIR, "pubmed_qa/pqal/pqal_train_dev_set.json"),
        "val": os.path.join(DATA_DIR, "pubmed_qa/pqaa_dev_set.json"),
        "test": os.path.join(DATA_DIR, "pubmed_qa/pqal/pqal_test_set.json"),
    },
}

MODEL_PATH: dict[str, str] = {
    # embedding
    "sbert": _model_id("sentence-transformers/multi-qa-mpnet-base-cos-v1", "multi-qa-mpnet-base-cos-v1"),
    "bge_zh": _model_id("BAAI/bge-large-zh-v1.5", "bge-large-zh-v1.5"),
    "minilm": _model_id("sentence-transformers/all-MiniLM-L6-v2", "all-MiniLM-L6-v2"),
    "contriever": _model_id("facebook/contriever", "contriever"),
    "bge_m3": _model_id("BAAI/bge-m3", "bge-m3"),
    # reranker
    "bge_reranker": _model_id("BAAI/bge-reranker-large", "bge-reranker-large"),
    "bge_reranker_v2": _model_id("BAAI/bge-reranker-v2-gemma", "bge-reranker-v2-gemma"),
    # llm
    "llama_1b": _model_id("meta-llama/Llama-3.2-1B-Instruct", "Llama-3.2-1B-Instruct"),
    "llama_3b": _model_id("meta-llama/Llama-3.2-3B-Instruct", "Llama-3.2-3B-Instruct"),
    "phi_3b": _model_id("microsoft/Phi-3.5-mini-instruct", "Phi-3.5-mini-instruct"),
    "qwen3_4b": _model_id("Qwen/Qwen3-4B-Instruct-2507", "Qwen3-4B-Instruct-2507"),
    "qwen_7b": _model_id("Qwen/Qwen2.5-7B-Instruct", "Qwen2.5-7B-Instruct"),
    "llama_8b": _model_id("meta-llama/Llama-3.1-8B-Instruct", "Meta-Llama-3.1-8B-Instruct"),
    "1b": _model_id("meta-llama/Llama-3.2-1B-Instruct", "Llama-3.2-1B-Instruct"),
    "3b": _model_id("meta-llama/Llama-3.2-3B-Instruct", "Llama-3.2-3B-Instruct"),
    "8b": _model_id("meta-llama/Llama-3.1-8B-Instruct", "Meta-Llama-3.1-8B-Instruct"),
    "mistral_8b": _model_id("mistralai/Ministral-8B-Instruct-2410", "Ministral-8B-Instruct-2410"),
}


@cache
def get_quality():
    test_file = DATA_PATH["quality"]["train"]
    with jsonlines.open(test_file, "r") as reader:
        return list(reader)


@cache
def get_quality_text_qoa(split="train"):
    test_file = DATA_PATH["quality"][split]
    with jsonlines.open(test_file, "r") as reader:
        test_data = list(reader)

    def get_qoa(q):
        question = q["question"]
        options = "\n".join([f"{i + 1}. {o}" for i, o in enumerate(q["options"])])
        answer = q["gold_label"]
        return question, options, answer

    def get_tq(data):
        text = data["article"]
        questions = data["questions"]
        qoa = list(map(get_qoa, questions))
        return text, qoa

    return list(map(get_tq, test_data))


@cache
def get_qasper_text_questions_answers(split="test"):
    test_file = DATA_PATH["qasper"][split]
    test_data = pq.read_table(test_file).to_pylist()

    def handle(data: dict):
        texts = [data.get("title", ""), data.get("abstract", "")]
        paragraphs = data["full_text"]["paragraphs"]
        section_names = data["full_text"]["section_name"]
        for sec, para in zip(section_names, paragraphs):
            texts.append(sec if sec else "")
            texts.append("\n".join(para))
        text = "\n\n".join(texts)

        questions = data["qas"]["question"]
        answers = []
        for as_ in data["qas"]["answers"]:
            answer = []
            for x in as_["answer"]:
                if len(x["extractive_spans"]) != 0:
                    answer.extend(x["extractive_spans"])
                if x["free_form_answer"] != "":
                    answer.append(x["free_form_answer"])
            answer = list(set(map(str.strip, answer)))
            answers.append(answer)
        return text, questions, answers

    return list(map(handle, test_data))


def get_riddlesense_docs_questions_answers():
    path = DATA_PATH["riddlesense"]["train"]
    dataset = pq.read_table(path).to_pylist()
    template = "{question} Answer: {answer}."
    pattern = re.compile(r"\b([A-E]):\s*(\w+)")

    def handle(data):
        text = data["input"]
        matches = dict(pattern.findall(text))
        answer = matches[data["output"]]

        question = text.split("Choices:")[0].strip()
        if question.startswith("."):
            question = question[1:].strip()
        if not question.endswith("?"):
            question = question + " ?"
        return template.format(question=question, answer=answer)

    docs = list(map(handle, dataset))

    val_path = DATA_PATH["riddlesense"]["val"]
    test_dataset = pq.read_table(val_path).to_pylist()
    questions = [x["input"] for x in test_dataset]
    answers = [x["output"] for x in test_dataset]

    return docs, questions, answers


def get_openbookqa_docs_questions_choices_answers():
    path = DATA_PATH["openbookqa"]["train"]
    dataset = pq.read_table(path).to_pylist()

    def handle(data):
        question = data["question_stem"]
        label = data["choices"]["label"].index(data["answerKey"])
        answer = data["choices"]["text"][label]
        return f"{question} {answer}."

    docs = list(map(handle, dataset))

    test_path = DATA_PATH["openbookqa"]["test"]
    test_dataset = pq.read_table(test_path).to_pylist()
    questions = [x["question_stem"] for x in test_dataset]
    choices = [x["choices"] for x in test_dataset]
    answers = [x["answerKey"] for x in test_dataset]
    return docs, questions, choices, answers


def get_pubmed_context_qa():
    train_path = DATA_PATH["pubmed_qa"]["train"]
    test_path = DATA_PATH["pubmed_qa"]["test"]
    with open(train_path, encoding="utf-8") as f:
        train_data = json.load(f)
    with open(test_path, encoding="utf-8") as f:
        test_data = json.load(f)

    docs = []
    dataset = []
    for _, item in train_data.items():
        docs.extend(item["CONTEXTS"])
    for item_id, item in test_data.items():
        context = item["CONTEXTS"]
        docs.extend(context)
        dataset.append(
            {
                "id": item_id,
                "question": item["QUESTION"],
                "answers": item["final_decision"],
                "context": context,
                "reason": item["LONG_ANSWER"],
            }
        )
    return docs, dataset


def get_med_qa_docs_qa(embedder):
    def trans(data):
        return f"{data['question']}\n##Answer: {data['answer']}"

    test_path = os.path.join(DATA_DIR, "med_qa/data_clean/questions/US/test.jsonl")
    train_path = os.path.join(DATA_DIR, "med_qa/data_clean/questions/US/train.jsonl")
    train_cache_path = os.path.join(DATA_DIR, "med_qa/train_cache.jsonl")

    with jsonlines.open(test_path, "r") as reader:
        test_dataset = list(reader)

    if os.path.exists(train_cache_path):
        with jsonlines.open(train_cache_path, "r") as reader:
            return list(reader), test_dataset

    with jsonlines.open(train_path, "r") as reader:
        train_dataset = list(reader)
    docs = list(map(trans, train_dataset))
    embeddings = np.ascontiguousarray(embedder.encode(docs), dtype=np.float32)
    questions = [data["question"] for data in test_dataset]
    question_embeddings = np.ascontiguousarray(embedder.encode(questions), dtype=np.float32)

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    _, I = index.search(question_embeddings, 5)
    docs_np = np.array(docs, dtype=object)
    docs_list = np.unique(docs_np[I.flatten()]).tolist()
    logger.info(f"Cached {len(docs_list)} MedQA docs to {train_cache_path}")
    with jsonlines.open(train_cache_path, "w") as writer:
        writer.write_all(docs_list)
    return docs_list, test_dataset


def get_medmcqa_docs_qa(embedder):
    def trans(data):
        answer_idx = ["A", "B", "C", "D"][data["cop"]]
        answer = data[["opa", "opb", "opc", "opd"][data["cop"]]]
        return (
            f"Question: {data['question']}\n"
            f"Options: (A) {data['opa']}, (B) {data['opb']}, (C) {data['opc']}, (D) {data['opd']}\n"
            f"Answer: ({answer_idx}) {answer}\n"
        )

    train_path = os.path.join(DATA_DIR, "medmcqa/data/train-00000-of-00001.parquet")
    test_path = os.path.join(DATA_DIR, "medmcqa/data/validation-00000-of-00001.parquet")
    train_cache_path = os.path.join(DATA_DIR, "medmcqa/train_cache.jsonl")

    test_dataset = pq.read_table(test_path).to_pylist()
    if os.path.exists(train_cache_path):
        logger.info("Load MedMCQA docs from cache")
        with jsonlines.open(train_cache_path, "r") as reader:
            return list(reader), test_dataset

    train_dataset = pq.read_table(train_path).to_pylist()
    logger.info(f"Compute MedMCQA docs size: {len(train_dataset)}")
    docs = list(map(trans, train_dataset))

    logger.info("Embedding MedMCQA docs...")
    embeddings = np.ascontiguousarray(embedder.encode(docs), dtype=np.float32)
    questions = [data["question"] for data in test_dataset]

    logger.info("Embedding MedMCQA questions...")
    question_embeddings = np.ascontiguousarray(embedder.encode(questions), dtype=np.float32)

    logger.info("Indexing MedMCQA...")
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    _, I = index.search(question_embeddings, 5)
    docs_np = np.array(docs, dtype=object)
    docs_list = np.unique(docs_np[I.flatten()]).tolist()
    logger.info(f"Cached {len(docs_list)} MedMCQA docs to {train_cache_path}")
    with jsonlines.open(train_cache_path, "w") as writer:
        writer.write_all(docs_list)
    return docs_list, test_dataset


### MIRAGE BEGIN


class QADataset:
    def __init__(self, data, dir="."):
        self.data = data.lower().split("_")[0]
        with open(os.path.join(dir, "benchmark.json"), encoding="utf-8") as f:
            benchmark = json.load(f)
        if self.data not in benchmark:
            raise KeyError(f"{data} not supported")
        self.dataset = benchmark[self.data]
        self.index = sorted(self.dataset.keys())

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, key):
        if isinstance(key, int):
            return self.dataset[self.index[key]]
        elif isinstance(key, slice):
            return [self.__getitem__(i) for i in range(len(self))[key]]
        else:
            raise KeyError("Key type not supported.")


def locate_answer(sentence: str):
    patterns = [
        r"^\s*(A|B|C|D)$",
        r"^\s*(A|B|C|D) or",
        r"^\s*(A|B|C|D) and",
        r"^\s*(A|B|C|D)/",
        r"^\s*(A|B|C|D),",
        r"[Oo]ption (A|B|C|D)",
        r":\s*(A|B|C|D)",
        r"^\s*(A|B|C|D)\.",
        r'^\s*(A|B|C|D)"',
        r"^\s*(A|B|C|D):",
    ]
    for pat in patterns:
        ans = re.findall(pat, sentence)
        if ans:
            return ans[0].upper()
    return "A"


def locate_answer4pub_llama(sentence: str):
    sentence = sentence.split("Answer:")[-1]
    patterns = [
        r"[Oo]ption (A|B|C|D)",
        r"OPTION (A|B|C|D)",
        r'^\s*(A|B|C|D)"',
        r"^\s*(A|B|C|D):",
    ]
    for pat in patterns:
        ans = re.findall(pat, sentence)
        if ans:
            return ans[0].upper()
    return "A"


def evaluate(dataset, save_dir, split="test", locate_fun=locate_answer):
    flag = False
    pred = []
    answer_list = ["A", "B", "C", "D"]
    answer2idx = {ans: i for i, ans in enumerate(answer_list)}

    for q_idx in range(len(dataset)):
        fpath = os.path.join(save_dir, f"{split}_{dataset.index[q_idx]}.json")
        answers = []
        with open(fpath, encoding="utf-8") as f:
            items = json.load(f)
        for it in items[:1]:
            answers.append(locate_fun(it.split('"answer_choice": "')[-1].strip()))
        answers = [ans for ans in answers if ans != "NA"]
        if len(answers) == 0:
            pred.append(-1)
            continue
        ans = statistics.mode(answers)
        if ans in answer_list:
            pred.append(answer_list.index(ans))
        else:
            pred.append(-1)

    truth = [answer2idx[item["answer"]] for item in dataset]
    if len(pred) < len(truth):
        truth = truth[: len(pred)]
        flag = True

    acc = float((np.array(truth) == np.array(pred)).mean())
    std = float(np.sqrt(acc * (1 - acc) / len(truth)))
    return acc, std, flag


### MIRAGE END


get_func = {
    "get_qasper_text_questions_answers": get_qasper_text_questions_answers,
    "get_riddlesense_docs_questions_answers": get_riddlesense_docs_questions_answers,
    "get_openbookqa_docs_questions_choices_answers": get_openbookqa_docs_questions_choices_answers,
    "get_pubmed_context_qa": get_pubmed_context_qa,
    "get_quality": get_quality,
    "get_med_qa_docs_qa": get_med_qa_docs_qa,
    "get_medmcqa_docs_qa": get_medmcqa_docs_qa,
}


def load_python_file(file_path):
    """Dynamically load a Python file by path and return the module object."""
    module_name = os.path.splitext(os.path.basename(file_path))[0]
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


get_llm: dict[str, BaseLLM] = {
    "1b": lambda device_map="auto": HF_LLM(MODEL_PATH["llama_1b"], device_map),
    "3b": lambda device_map="auto": HF_LLM(MODEL_PATH["llama_3b"], device_map),
    "7b": lambda device_map="auto": HF_LLM(MODEL_PATH["qwen_7b"], device_map),
    "8b": lambda device_map="auto": HF_LLM(MODEL_PATH["llama_8b"], device_map),
    "mistral_8b": lambda device_map="cuda": MistralLLM(
        MODEL_PATH["mistral_8b"], device_map
    ),
    "qwen_7b": lambda device_map="auto": HF_LLM(MODEL_PATH["qwen_7b"], device_map),
    "hf": HF_LLM,
}


get_embedder = {
    "bge": lambda model_path=MODEL_PATH["bge_zh"], device_map=None: STEmbedder(
        model_path,
        device_map,
    ),
    "sbert": lambda model_path=MODEL_PATH["sbert"], device_map=None: STEmbedder(
        model_path,
        device_map,
    ),
    "minilm": lambda model_path=MODEL_PATH["minilm"], device_map=None: STEmbedder(
        model_path,
        device_map,
    ),
    "m3": lambda model_path=MODEL_PATH["bge_m3"], device_map=None: STEmbedder(
        model_path,
        device_map,
    ),
}
