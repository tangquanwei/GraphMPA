"""
GraphMPA Interactive Demo (Gradio + Plotly).

Run locally (zero GPU needed in Instant Mock or OpenAI API mode):
    pip install -e ".[demo]"
    python app.py

Deploy to HuggingFace Spaces:
    Point a Gradio Space directly at `app.py` (works on free CPU Spaces via
    Instant Mock or OpenAI-compatible API, or on GPU Spaces with HuggingFace models).
"""

from __future__ import annotations

import hashlib
import math
import os
import re
from pathlib import Path
from typing import Any, Sequence

import gradio as gr
import networkx as nx
import numpy as np
import plotly.graph_objects as go

from gmpa import BaseEmbedder, BaseLLM, HF_LLM, OpenAIEmbedder, OpenAILLM, Rag, STEmbedder


PRESET_DOCS: dict[str, dict[str, Any]] = {
    "Shanghai & Beijing (Paper Fig. 1)": {
        "text": (
            Path("data/sample_cities.txt").read_text(encoding="utf-8")
            if Path("data/sample_cities.txt").exists()
            else (
                "Shanghai is a direct-administered municipality and the most populous urban area in China.\n"
                "The city is located on the southern estuary of the Yangtze River, with the Huangpu River flowing through it.\n"
                "Beijing is the capital city of China with more than 22 million residents, located in Northern China."
            )
        ),
        "question": "What is Shanghai known for and how does its population compare to Beijing?",
        "chinese": False,
    },
    "Biomedical PubMedQA Sample": {
        "text": (
            "Background: Histologic chorioamnionitis is a frequent finding in placentas submitted for histopathologic evaluation.\n"
            "Methods: A retrospective review was performed on 52 cases with a histologic diagnosis of acute chorioamnionitis from 2,051 deliveries at University Hospital, Newark. Third-trimester placentas without histologic chorioamnionitis (n = 52) served as controls.\n"
            "Results: Histologic chorioamnionitis was significantly associated with maternal antibiotic usage (p = 0.0095) and a higher mean white blood cell count (p = 0.018). The presence of one or more clinical indicators was significantly associated with histologic chorioamnionitis (p = 0.019).\n"
            "Conclusions: Histologic chorioamnionitis correlates significantly with clinical indicators of maternal infection.\n\n"
            "Background: Treadmill testing is widely used to evaluate cardiopulmonary capacity in children with spina bifida.\n"
            "Methods: Twenty ambulatory children with spina bifida underwent incremental treadmill exercise testing to assess VO2peak and VO2max.\n"
            "Results: Incremental treadmill testing produced valid, reproducible peak oxygen uptake measurements reflecting maximal aerobic capacity in ambulatory children with spina bifida.\n"
            "Conclusions: Peak oxygen uptake measured during incremental treadmill testing is a valid indicator of VO2max in ambulatory children with spina bifida."
        ),
        "question": "Does histologic chorioamnionitis correspond to clinical indicators of maternal infection?",
        "chinese": False,
    },
    "Chinese Sample (中文长文示例)": {
        "text": (
            "上海是中国最大的经济中心城市，位于长江入海口南岸，黄浦江穿城而过。\n"
            "2023年上海常住人口接近2500万，上海港连续多年位居全球集装箱吞吐量第一。\n"
            "上海在金融、航运、科技创新与高端制造领域具有全球影响力。\n\n"
            "北京是中国的首都，位于华北平原北部，拥有超过2200万常住人口。\n"
            "北京是全国的政治中心、文化中心、国际交往中心和科技创新中心。\n"
            "中关村聚集了大量人工智能实验室、高校与高科技企业，同时北京也拥有故宫、长城等世界文化遗产。"
        ),
        "question": "上海和北京在城市定位与核心优势上有什么区别？",
        "chinese": True,
    },
}


class DemoMockEmbedder(BaseEmbedder):
    """Deterministic zero-GPU hashed token embedder for instant interactive previews."""

    def __init__(self, dim: int = 128):
        self.dim = dim

    def encode(
        self,
        text: str | Sequence[str],
        normalize_embeddings: bool = True,
        **kwargs,
    ) -> np.ndarray:
        texts = [text] if isinstance(text, str) else list(text)
        mat = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, t in enumerate(texts):
            tokens = re.findall(r"[a-zA-Z0-9]+|[\u4e00-\u9fff]", t.lower())
            for tok in tokens:
                idx = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16) % self.dim
                mat[row, idx] += 1.0
        if normalize_embeddings:
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1.0, norms)
            mat = mat / norms
        return np.ascontiguousarray(mat, dtype=np.float32)


class DemoMockLLM(BaseLLM):
    """Extractive lightweight LLM for zero-GPU, zero-API-key preview mode."""

    def summarize(self, context: str, max_new_tokens: int = 256) -> str:
        lines = [ln.strip() for ln in context.splitlines() if ln.strip()]
        joined = " ".join(lines[:2])
        return f"[Community Summary] {joined[:220]}"

    def answer_question(self, question: str, max_new_tokens: int = 256) -> str:
        ctx_part = question.split("Context:")[-1].strip() if "Context:" in question else ""
        snippet = ctx_part[:280].replace("\n", " ")
        return (
            "###Reason: (Instant Mock Mode) Synthesized directly from the top retrieved GraphMPA passages: "
            f"{snippet}...\n"
            "###Answer: Switch backend to OpenAI-Compatible API or Local HuggingFace for full generative QA."
        )

    def reload_model(self):
        pass


def _create_backends(
    backend: str,
    llm_model: str,
    embed_model: str,
    api_key: str,
    base_url: str,
    load_in_4bit: bool,
) -> tuple[BaseEmbedder, BaseLLM]:
    if backend == "Instant Demo (No GPU / No API Key)":
        return DemoMockEmbedder(), DemoMockLLM()
    if backend == "OpenAI-Compatible API":
        key = api_key.strip() or os.environ.get("OPENAI_API_KEY")
        url = base_url.strip() or os.environ.get("OPENAI_BASE_URL") or None
        if not key:
            raise gr.Error("Please provide an API key or set OPENAI_API_KEY.")
        return (
            OpenAIEmbedder(model=embed_model.strip(), api_key=key, base_url=url),
            OpenAILLM(model=llm_model.strip(), api_key=key, base_url=url),
        )
    if backend == "Local HuggingFace (GPU/CPU)":
        return (
            STEmbedder(embed_model.strip()),
            HF_LLM(llm_model.strip(), device_map="auto", load_in_4bit=load_in_4bit),
        )
    raise gr.Error(f"Unknown backend: {backend}")


def render_graph_figure(rag: Rag) -> go.Figure:
    """Render an interactive Plotly visualization of Layer 0 Leiden communities + Layer 1 summaries."""
    if not rag.layers:
        fig = go.Figure()
        fig.update_layout(title="Build a graph first to visualize communities.")
        return fig

    layer0 = rag.layers[0]
    n0 = len(layer0.context) if layer0.context is not None else 0

    G = nx.Graph()
    for i in range(n0):
        G.add_node(i)

    # Extract edges from igraph or networkx stored on layer0
    if layer0.graph is not None:
        if hasattr(layer0.graph, "get_edgelist"):  # igraph
            for u, v in layer0.graph.get_edgelist():
                G.add_edge(int(u), int(v))
        elif hasattr(layer0.graph, "edges"):  # networkx
            for u, v in layer0.graph.edges():
                G.add_edge(int(u), int(v))

    pos = nx.spring_layout(G, seed=42, k=1.2 / max(math.sqrt(max(n0, 1)), 1.0))

    # Map each node to its Leiden/Louvain community ID
    node_to_comm: dict[int, int] = {}
    if layer0.communities:
        for cid, members in enumerate(layer0.communities):
            for m in members:
                node_to_comm[int(m)] = cid

    palette = [
        "#0d9488",
        "#f59e0b",
        "#3b82f6",
        "#ef4444",
        "#8b5cf6",
        "#10b981",
        "#ec4899",
        "#06b6d4",
        "#84cc16",
        "#f97316",
    ]

    edge_x, edge_y = [], []
    for u, v in G.edges():
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    traces = [
        go.Scatter(
            x=edge_x,
            y=edge_y,
            mode="lines",
            line={"width": 1.0, "color": "rgba(148, 163, 184, 0.45)"},
            hoverinfo="none",
            name="Similarity Edges (≥ τ)",
        )
    ]

    node_x = [pos[i][0] for i in range(n0)]
    node_y = [pos[i][1] for i in range(n0)]
    node_colors = [palette[node_to_comm.get(i, 0) % len(palette)] for i in range(n0)]
    node_hover = [
        f"<b>Layer 0 · Node {i}</b> (Community {node_to_comm.get(i, -1)})<br>"
        f"{str(layer0.context[i])[:180].replace(chr(10), ' ')}..."
        for i in range(n0)
    ]

    traces.append(
        go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers",
            marker={
                "size": 13,
                "color": node_colors,
                "line": {"width": 1.5, "color": "white"},
            },
            text=node_hover,
            hoverinfo="text",
            name=f"Layer 0 Chunks ({n0})",
        )
    )

    # Overlay Layer 1 summary diamonds at the centroid of their community (or arranged above)
    if len(rag.layers) > 1 and rag.layers[1].context is not None:
        layer1 = rag.layers[1]
        multi_comms = (
            [c for c in (layer0.communities or []) if len(c) > 1]
            if layer0.communities
            else []
        )
        l1_x, l1_y, l1_hover = [], [], []
        for idx, summary_text in enumerate(layer1.context):
            if idx < len(multi_comms):
                members = [int(m) for m in multi_comms[idx] if int(m) in pos]
                cx = float(np.mean([pos[m][0] for m in members]))
                cy = float(np.mean([pos[m][1] for m in members]))
            else:
                angle = 2 * math.pi * idx / max(len(layer1.context), 1)
                cx, cy = 0.85 * math.cos(angle), 0.85 * math.sin(angle)
            l1_x.append(cx)
            l1_y.append(cy)
            l1_hover.append(
                f"<b>Layer 1 · Summary {idx}</b><br>"
                f"{str(summary_text)[:220].replace(chr(10), ' ')}..."
            )

        traces.append(
            go.Scatter(
                x=l1_x,
                y=l1_y,
                mode="markers",
                marker={
                    "symbol": "diamond",
                    "size": 18,
                    "color": "#0f172a",
                    "line": {"width": 2, "color": "#2dd4bf"},
                },
                text=l1_hover,
                hoverinfo="text",
                name=f"Layer 1 Summaries ({len(layer1.context)})",
            )
        )

    fig = go.Figure(data=traces)
    fig.update_layout(
        title="GraphMPA Hierarchical Document Graph (Hover nodes to inspect text)",
        showlegend=True,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
        margin={"l": 10, "r": 10, "t": 60, "b": 10},
        xaxis={"showgrid": False, "zeroline": False, "showticklabels": False},
        yaxis={"showgrid": False, "zeroline": False, "showticklabels": False},
        plot_bgcolor="#f8fafc",
        paper_bgcolor="white",
        height=440,
    )
    return fig


def build_graph_action(
    document: str,
    backend: str,
    llm_model: str,
    embed_model: str,
    api_key: str,
    base_url: str,
    load_in_4bit: bool,
    num_layers: int,
    chunk_size: int,
    threshold: float,
    init_resolution: float,
    chinese: bool,
):
    if not document or not document.strip():
        raise gr.Error("Please enter or select a document first.")

    embedder, llm = _create_backends(
        backend, llm_model, embed_model, api_key, base_url, load_in_4bit
    )
    rag = Rag(embedder=embedder, qa_llm=llm)
    rag.build(
        document=document.strip(),
        community_algorithm="leiden",
        num_layers=int(num_layers),
        chunk_size=int(chunk_size),
        threshold=float(threshold),
        init_resolution=float(init_resolution),
        chinese=bool(chinese),
        normalize_embeddings=True,
    )

    stats = rag.get_stat()
    lines = [f"**Built {len(rag.layers)}-layer GraphMPA index successfully.**\n"]
    for i, st in enumerate(stats):
        c_info = st.get("chunk", {})
        g_info = st.get("graph", {})
        line = f"- **Layer {i}**: `{c_info.get('len', 0)}` nodes (avg `{c_info.get('token_avg', 0)}` tokens)"
        if g_info:
            line += f" | Similarity Graph `G(V={g_info.get('V', 0)}, E={g_info.get('E', 0)})`"
        lines.append(line)

    fig = render_graph_figure(rag)
    return rag, "\n".join(lines), fig


def ask_question_action(rag: Rag | None, question: str, top_k: int):
    if rag is None or not rag.layers:
        raise gr.Error("Please click 'Build Hierarchical Graph' first.")
    if not question or not question.strip():
        raise gr.Error("Please enter a question.")

    k = int(top_k)

    # 1. Basic RAG (Layer 0 only)
    l0_hits = rag.layers[0].retrieve(question, k)
    l0_ctx_md = "\n\n".join(
        f"**[Layer 0 · score `{score:.3f}`]** {text}" for score, text in l0_hits
    )
    l0_prompt = (
        "Given the Question and Context below, write a concise reasoning and answer.\n"
        "Format:\n###Reason: <reason>\n###Answer: <answer>\n\n"
        f"Question: {question}\n\nContext:\n"
        + "\n".join(f"[{i}] {t}" for i, (_, t) in enumerate(l0_hits, 1))
    )
    basic_answer = rag.qa_llm.answer_question(l0_prompt, max_new_tokens=256)

    # 2. GraphMPA (Cross-layer retrieval across all layers)
    layered_hits = rag.retrieve(
        question, top_k=k, sort_by_embedding=True, from_layer=True
    )
    gmpa_ctx_md = "\n\n".join(
        f"**[Layer {layer_idx} · score `{score:.3f}`]** {text}"
        for (score, text), layer_idx in layered_hits
    )
    gmpa_prompt = (
        "Given the Question and Context below, write a concise reasoning and answer.\n"
        "Format:\n###Reason: <reason>\n###Answer: <answer>\n\n"
        f"Question: {question}\n\nContext:\n"
        + "\n".join(f"[{i}] {t}" for i, ((_, t), _) in enumerate(layered_hits, 1))
    )
    gmpa_answer = rag.qa_llm.answer_question(gmpa_prompt, max_new_tokens=256)

    return gmpa_answer, gmpa_ctx_md, basic_answer, l0_ctx_md


def load_preset(preset_name: str):
    item = PRESET_DOCS[preset_name]
    return item["text"], item["question"], item["chinese"]


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="GraphMPA Interactive Demo") as demo:
        rag_state = gr.State(None)

        gr.Markdown(
            """
            # GraphMPA Interactive Demo (ACL 2025 Findings)
            **Entity-Free Hierarchical Graph RAG + Mode-Seeking Preference Alignment**
            Build a multi-layer Leiden similarity graph over any document, inspect high-level community summaries interactively, and compare **GraphMPA (multi-layer)** against **Basic RAG (Layer 0 only)**.
            """
        )

        with gr.Row():
            with gr.Column(scale=1):
                preset_dd = gr.Dropdown(
                    choices=list(PRESET_DOCS.keys()),
                    value="Shanghai & Beijing (Paper Fig. 1)",
                    label="Sample Document Preset",
                )
                doc_input = gr.Textbox(
                    value=PRESET_DOCS["Shanghai & Beijing (Paper Fig. 1)"]["text"],
                    lines=10,
                    label="Input Document",
                )
                with gr.Accordion("Backend & Graph Settings", open=False):
                    backend_dd = gr.Dropdown(
                        choices=[
                            "Instant Demo (No GPU / No API Key)",
                            "OpenAI-Compatible API",
                            "Local HuggingFace (GPU/CPU)",
                        ],
                        value="Instant Demo (No GPU / No API Key)",
                        label="Model Backend",
                    )
                    llm_model_tb = gr.Textbox(
                        value="Qwen/Qwen3-4B-Instruct-2507",
                        label="LLM Model (HF ID or OpenAI model name)",
                    )
                    embed_model_tb = gr.Textbox(
                        value="BAAI/bge-m3",
                        label="Embedding Model (HF ID or OpenAI embedding name)",
                    )
                    api_key_tb = gr.Textbox(
                        value="",
                        type="password",
                        label="API Key (only for OpenAI-Compatible API)",
                    )
                    base_url_tb = gr.Textbox(
                        value="",
                        label="Base URL (optional: vLLM / Ollama / DeepSeek)",
                    )
                    load_4bit_cb = gr.Checkbox(value=True, label="Load HF LLM in 4-bit")
                    with gr.Row():
                        num_layers_sl = gr.Slider(1, 3, value=2, step=1, label="Graph Layers")
                        chunk_size_sl = gr.Slider(30, 300, value=60, step=10, label="Chunk Size")
                    with gr.Row():
                        threshold_sl = gr.Slider(0.05, 0.9, value=0.2, step=0.05, label="Edge Threshold τ")
                        res_sl = gr.Slider(0.5, 20.0, value=1.0, step=0.5, label="Leiden Resolution γ")
                    chinese_cb = gr.Checkbox(value=False, label="Chinese Splitter")

                build_btn = gr.Button("Build Hierarchical Graph", variant="primary")
                stats_md = gr.Markdown("Click **Build Hierarchical Graph** to construct the multi-layer index.")

            with gr.Column(scale=1):
                graph_plot = gr.Plot(label="Leiden Community Graph Visualization")

        gr.Markdown("### Ask a Question (GraphMPA Multi-Layer vs Basic RAG)")
        with gr.Row():
            question_tb = gr.Textbox(
                value=PRESET_DOCS["Shanghai & Beijing (Paper Fig. 1)"]["question"],
                label="Question",
                scale=4,
            )
            topk_sl = gr.Slider(1, 10, value=4, step=1, label="Top-K", scale=1)
            ask_btn = gr.Button("Retrieve & Answer", variant="primary", scale=1)

        with gr.Row():
            with gr.Column():
                gr.Markdown("#### GraphMPA (Cross-Layer: Layer 0 + Layer 1 Summaries)")
                gmpa_ans_md = gr.Textbox(lines=5, label="GraphMPA Answer")
                gmpa_ctx_md = gr.Markdown(label="GraphMPA Retrieved Evidence")
            with gr.Column():
                gr.Markdown("#### Basic RAG Baseline (Layer 0 Chunks Only)")
                basic_ans_md = gr.Textbox(lines=5, label="Basic RAG Answer")
                basic_ctx_md = gr.Markdown(label="Basic RAG Retrieved Evidence")

        preset_dd.change(
            load_preset,
            inputs=[preset_dd],
            outputs=[doc_input, question_tb, chinese_cb],
        )
        build_btn.click(
            build_graph_action,
            inputs=[
                doc_input,
                backend_dd,
                llm_model_tb,
                embed_model_tb,
                api_key_tb,
                base_url_tb,
                load_4bit_cb,
                num_layers_sl,
                chunk_size_sl,
                threshold_sl,
                res_sl,
                chinese_cb,
            ],
            outputs=[rag_state, stats_md, graph_plot],
        )
        ask_btn.click(
            ask_question_action,
            inputs=[rag_state, question_tb, topk_sl],
            outputs=[gmpa_ans_md, gmpa_ctx_md, basic_ans_md, basic_ctx_md],
        )

    return demo


if __name__ == "__main__":
    demo = build_demo()
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", "7860")))
