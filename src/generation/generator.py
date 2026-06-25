from src import config


class LocalHFGenerator:
    """
    Loads a Hugging Face model directly into local GPU (or CPU) memory.
    Intended for local dev/testing in VS Code with Qwen2.5-1.5B-Instruct,
    which fits well within a 4GB-VRAM GPU
    """

    def __init__(
        self,
        model_name: str,
        max_new_tokens: int = config.MAX_NEW_TOKENS,
        use_4bit: bool = False,
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.max_new_tokens = max_new_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cpu":
            print(
                "WARNING: No CUDA GPU detected -- running on CPU. This will "
                "be slow (tens of seconds per response) but will still work."
            )

        quantization_config = None
        if use_4bit:
            # Optional: only relevant if you explicitly want to shrink VRAM
            # footprint further (e.g. to run alongside other GPU workloads).
            # Not required for Qwen2.5-1.5B-Instruct on a 4GB card.
            try:
                from transformers import BitsAndBytesConfig
                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.bfloat16,
                    bnb_4bit_use_double_quant=True,
                )
            except Exception as e:
                print(
                    f"4-bit quantization requested but unavailable ({e}). "
                    f"Falling back to fp16 -- this is expected/fine on "
                    f"Windows, where bitsandbytes support is limited."
                )

        load_kwargs = {"device_map": "auto" if device == "cuda" else None}
        if quantization_config is not None:
            load_kwargs["quantization_config"] = quantization_config
        else:
            # fp16 on GPU (half the memory of fp32, no quantization library
            # needed); fp32 on CPU since CPU fp16 kernels are often slower
            # or unsupported depending on hardware.
            load_kwargs["torch_dtype"] = torch.float16 if device == "cuda" else torch.float32

        self.model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
        if device == "cpu":
            self.model = self.model.to(device)

    def generate(self, prompt: str, system_prompt: str | None = None) -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            temperature=config.GENERATION_TEMPERATURE,
            do_sample=config.GENERATION_TEMPERATURE > 0,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        generated_tokens = outputs[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()


class InferenceAPIGenerator:
    """
    Calls the Hugging Face Inference API (serverless, hosted by HF) over
    HTTP. Used by the deployed Streamlit app since it has no GPU.

    Requires an HF_TOKEN.
    """

    def __init__(self, model_name: str, max_new_tokens: int = config.MAX_NEW_TOKENS):
        from huggingface_hub import InferenceClient

        if not config.HF_TOKEN:
            raise EnvironmentError(
                "HF_TOKEN not set. Create a free token at "
                "https://huggingface.co/settings/tokens and set it as an "
                "env var or Streamlit secret."
            )
        self.client = InferenceClient(model=model_name, token=config.HF_TOKEN)
        self.max_new_tokens = max_new_tokens

    def generate(self, prompt: str, system_prompt: str | None = None) -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        response = self.client.chat_completion(
            messages=messages,
            max_tokens=self.max_new_tokens,
            temperature=max(config.GENERATION_TEMPERATURE, 0.01),  # API often rejects exactly 0
        )
        return response.choices[0].message.content.strip()


def build_rag_prompt(query: str, contexts: list[dict]) -> str:
    """
    Assembles the final prompt handed to the generation LLM, including
    numbered context excerpts WITH their citation metadata inline -- this
    is what lets the LLM's answer reference "Section 4.2, IT Security
    Policy, page 7" accurately instead of guessing.
    """
    if not contexts:
        return (
            f"Question: {query}\n\n"
            f"No relevant context was found in the documents. "
            f"Respond that you don't have enough information to answer."
        )

    context_blocks = []
    for i, ctx in enumerate(contexts, start=1):
        heading = ctx.get("section_heading") or "N/A"
        block = (
            f"[Excerpt {i}] Source: {ctx['document_type']} "
            f"(pages {ctx['page_start']}-{ctx['page_end']}, section: {heading})\n"
            f"{ctx['text']}"
        )
        context_blocks.append(block)

    context_str = "\n\n".join(context_blocks)
    return (
        f"Context excerpts from company policy documents:\n\n{context_str}\n\n"
        f"---\n\nQuestion: {query}\n\n"
        f"Answer the question using only the excerpts above. Cite the excerpt "
        f"number(s) and document/section you used."
    )
