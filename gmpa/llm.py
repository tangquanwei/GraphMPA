from abc import ABC, abstractmethod
from typing import Any, Optional
import gc
from loguru import logger


class BaseLLM(ABC):
    @abstractmethod
    def summarize(self, context: str, max_new_tokens: int = 512) -> str:
        pass

    def summarize_batch(
        self,
        contexts: list[str],
        max_new_tokens: int = 512,
        batch_size: int = 8,
    ) -> list[str]:
        """Default sequential fallback; subclasses may override with batched generation."""
        return [self.summarize(ctx, max_new_tokens=max_new_tokens) for ctx in contexts]

    @abstractmethod
    def answer_question(self, question: str, max_new_tokens: int = 256) -> str:
        pass

    def answer_questions_batch(
        self,
        contexts: list[str],
        max_new_tokens: int = 256,
        batch_size: int = 8,
        system_prompt: Optional[str] = None,
    ) -> list[str]:
        """Default sequential fallback; subclasses may override with batched generation."""
        return [
            self.answer_question(ctx, max_new_tokens=max_new_tokens)
            for ctx in contexts
        ]

    @abstractmethod
    def reload_model(self):
        pass


class HF_LLM(BaseLLM):
    """HuggingFace Transformers causal LM backend with optional LoRA adapter support."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        device_map: Optional[str] = "auto",
        model: Optional[Any] = None,
        tokenizer: Optional[Any] = None,
        dtype: Optional[Any] = None,
        attn_impl: Optional[str] = None,
        adapter_path: Optional[str] = None,
        load_in_4bit: bool = False,
    ):
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as e:
            raise ImportError(
                "HF_LLM requires `torch` and `transformers`. "
                "Install them with: pip install torch transformers accelerate"
            ) from e

        self.model_path = model_path
        self.device_map = device_map
        self.dtype = dtype
        self.attn_impl = attn_impl
        self.adapter_path = adapter_path
        self.load_in_4bit = load_in_4bit

        if model_path:
            self.model, self.tokenizer = self._load_hf_model()
        else:
            if model is None or tokenizer is None:
                raise ValueError(
                    "Either `model_path` or both `model` and `tokenizer` must be provided."
                )
            self.model = model
            self.tokenizer = tokenizer

        self.device = getattr(self.model, "device", torch.device("cpu"))

    def _load_hf_model(self):
        import inspect
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        # Choose a safe dtype for CPU / MPS / CUDA (only use bf16 on Ampere+ cc >= 8.0).
        if self.dtype is not None:
            torch_dtype = self.dtype
        elif torch.cuda.is_available():
            has_native_bf16 = torch.cuda.get_device_capability(0)[0] >= 8
            torch_dtype = torch.bfloat16 if has_native_bf16 else torch.float16
        else:
            torch_dtype = torch.float32

        import transformers

        dtype_kw = (
            "dtype"
            if int(transformers.__version__.split(".")[0]) >= 5
            else "torch_dtype"
        )
        load_kwargs: dict[str, Any] = {
            dtype_kw: torch_dtype,
            "device_map": self.device_map,
        }
        if self.attn_impl is not None:
            load_kwargs["attn_implementation"] = self.attn_impl

        if self.load_in_4bit:
            try:
                from transformers import BitsAndBytesConfig
            except ImportError as e:
                raise ImportError(
                    "4-bit loading requires `bitsandbytes`. "
                    "Install it with: pip install bitsandbytes"
                ) from e
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch_dtype,
                bnb_4bit_use_double_quant=True,
            )

        model = AutoModelForCausalLM.from_pretrained(self.model_path, **load_kwargs)
        tokenizer = AutoTokenizer.from_pretrained(self.model_path)

        if self.adapter_path:
            try:
                from peft import PeftModel
            except ImportError as e:
                raise ImportError(
                    "Loading a LoRA adapter requires `peft`. "
                    "Install it with: pip install peft"
                ) from e
            logger.info(f"Loading PEFT adapter from {self.adapter_path}")
            model = PeftModel.from_pretrained(model, self.adapter_path)

        model.eval()
        return model, tokenizer

    def _format_chat(self, user_content: str, system_prompt: Optional[str] = None) -> str:
        messages = [{"role": "user", "content": user_content}]
        if system_prompt:
            messages.insert(0, {"role": "system", "content": system_prompt})

        if getattr(self.tokenizer, "chat_template", None):
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        if system_prompt:
            return f"{system_prompt}\n\n{user_content}"
        return user_content

    def _generate(self, prompt: str, max_new_tokens: int, max_input_tokens: int = 6144) -> str:
        import torch

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=max_input_tokens,
        ).to(self.model.device)
        pad_token_id = (
            self.tokenizer.pad_token_id
            if self.tokenizer.pad_token_id is not None
            else self.tokenizer.eos_token_id
        )
        with torch.no_grad():
            res = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                pad_token_id=pad_token_id,
                do_sample=False,
                temperature=None,
                top_k=None,
                top_p=None,
            )
        return self.tokenizer.decode(
            res[0][inputs["input_ids"].shape[1] :],
            skip_special_tokens=True,
        )

    def answer_question(
        self,
        context: str,
        max_new_tokens: int = 256,
        system_prompt: Optional[str] = None,
        verbose: bool = False,
    ) -> str:
        assert context is not None and len(context) > 0, "len(context)==0"
        prompt = self._format_chat(context, system_prompt=system_prompt)
        if verbose:
            logger.info(f"prompt: {prompt}")
        return self._generate(prompt, max_new_tokens)

    def answer_questions_batch(
        self,
        contexts: list[str],
        max_new_tokens: int = 256,
        batch_size: int = 8,
        system_prompt: Optional[str] = None,
    ) -> list[str]:
        """Batched left-padded greedy generation for faster benchmark evaluation."""
        import torch

        if not contexts:
            return []

        orig_padding_side = getattr(self.tokenizer, "padding_side", "right")
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        outputs: list[str] = []
        try:
            for start in range(0, len(contexts), batch_size):
                batch_prompts = [
                    self._format_chat(ctx, system_prompt=system_prompt)
                    for ctx in contexts[start : start + batch_size]
                ]
                inputs = self.tokenizer(
                    batch_prompts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=4096,
                ).to(self.model.device)
                input_len = inputs["input_ids"].shape[1]
                with torch.no_grad():
                    gen = self.model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        pad_token_id=self.tokenizer.pad_token_id,
                        do_sample=False,
                        temperature=None,
                        top_k=None,
                        top_p=None,
                    )
                for row in gen:
                    outputs.append(
                        self.tokenizer.decode(
                            row[input_len:], skip_special_tokens=True
                        ).strip()
                    )
        finally:
            self.tokenizer.padding_side = orig_padding_side
        return outputs

    def summarize(
        self,
        context: str,
        max_new_tokens: int = 512,
        use_chat_template: bool = True,
    ) -> str:
        assert context is not None and len(context) > 0, "len(context)==0"
        instruction = (
            "Write a summary of the following, including as many key details as possible:\n\n"
            f"{context}"
        )
        prompt = self._format_chat(instruction) if use_chat_template else instruction
        text = self._generate(prompt, max_new_tokens)
        return text.strip()

    def summarize_batch(
        self,
        contexts: list[str],
        max_new_tokens: int = 512,
        batch_size: int = 8,
    ) -> list[str]:
        """Batched left-padded summarization for faster hierarchical graph construction."""
        instructions = [
            "Write a summary of the following, including as many key details as possible:\n\n"
            f"{ctx}"
            for ctx in contexts
        ]
        return self.answer_questions_batch(
            instructions,
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
        )

    def reload_model(self):
        import torch

        if not self.model_path:
            logger.warning("reload_model called without model_path; skipping reload.")
            return

        logger.info("Reloading model ...")
        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        self.model, self.tokenizer = self._load_hf_model()
        self.device = getattr(self.model, "device", torch.device("cpu"))
        logger.info("Reloaded model done!")


class MistralLLM(BaseLLM):
    """Native mistral-inference backend."""

    def __init__(
        self,
        model_path: str,
        device_map: str = "cuda:0",
    ):
        import torch
        from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
        from mistral_inference.transformer import Transformer

        logger.info(f"Loading Mistral from {model_path}, device: {device_map}")
        self.tokenizer = MistralTokenizer.from_file(f"{model_path}/tekken.json")
        self.model = Transformer.from_folder(
            model_path,
            dtype=torch.float16,
            device=device_map,
        )
        self.model_path = model_path
        self.device_map = device_map

    def reload_model(self):
        import torch
        from mistral_inference.transformer import Transformer

        logger.info("Reloading Mistral model ...")
        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self.model = Transformer.from_folder(
            self.model_path,
            dtype=torch.float16,
            device=self.device_map,
        )
        logger.info("Reloaded Mistral model done!")

    def answer_question(self, context: str, max_new_tokens: int = 256) -> str:
        from mistral_inference.generate import generate
        from mistral_common.protocol.instruct.messages import UserMessage
        from mistral_common.protocol.instruct.request import ChatCompletionRequest

        assert context is not None and len(context) > 0, "len(context)==0"
        if len(context) > 10000:
            context = context[:10000]
        completion_request = ChatCompletionRequest(
            messages=[UserMessage(content=context)]
        )

        tokens = self.tokenizer.encode_chat_completion(completion_request).tokens
        result = ""
        try:
            out_tokens, _ = generate(
                [tokens],
                self.model,
                max_tokens=max_new_tokens,
                temperature=0,
                eos_id=self.tokenizer.instruct_tokenizer.tokenizer.eos_id,
            )
            result = self.tokenizer.instruct_tokenizer.tokenizer.decode(out_tokens[0])
        except Exception as e:
            logger.warning(f"Mistral generation failed: {e}")
            if "CUDA out of memory" in str(e):
                self.reload_model()

        return result

    def summarize(self, context: str, max_new_tokens: int = 512) -> str:
        assert context is not None and len(context) > 0, "len(context)==0"
        prompt = (
            "Write a summary of the following, including as many key details as possible:\n\n"
            f"{context}"
        )
        result = self.answer_question(prompt, max_new_tokens)
        return result.strip()


class OpenAILLM(BaseLLM):
    """OpenAI-compatible Chat Completions backend (OpenAI, vLLM, Ollama, DeepSeek, etc.)."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: float = 0.0,
    ):
        try:
            from openai import OpenAI
        except ImportError as e:
            raise ImportError(
                "OpenAILLM requires `openai`. Install it with: pip install openai"
            ) from e

        self.model = model
        self.temperature = temperature
        client_kwargs = {}
        if api_key is not None:
            client_kwargs["api_key"] = api_key
        if base_url is not None:
            client_kwargs["base_url"] = base_url
        self.client = OpenAI(**client_kwargs)
        logger.info(f"Initialized OpenAILLM ({model})")

    def answer_question(
        self,
        context: str,
        max_new_tokens: int = 256,
        system_prompt: Optional[str] = None,
        verbose: bool = False,
    ) -> str:
        assert context is not None and len(context) > 0, "len(context)==0"
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": context})
        if verbose:
            logger.info(f"messages: {messages}")

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=max_new_tokens,
            temperature=self.temperature,
        )
        return (response.choices[0].message.content or "").strip()

    def summarize(self, context: str, max_new_tokens: int = 512) -> str:
        assert context is not None and len(context) > 0, "len(context)==0"
        prompt = (
            "Write a summary of the following, including as many key details as possible:\n\n"
            f"{context}"
        )
        return self.answer_question(prompt, max_new_tokens=max_new_tokens)

    def reload_model(self):
        # Stateless HTTP client; nothing to reload.
        pass
