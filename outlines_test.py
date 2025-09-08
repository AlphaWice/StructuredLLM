#!/usr/bin/env python3
import os, json, time
from typing import Literal
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer
import outlines

# 1) tame tokenizers + threads (helps on macOS)
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

class Analysis(BaseModel):
    summary: str
    sentiment: Literal["positive", "negative", "neutral"]
    confidence: float = Field(..., ge=0.0, le=1.0)

def main():
    print("Loading Qwen2-1.5B-Instruct...")
    t0 = time.time()

    model_name = "Qwen/Qwen2-1.5B-Instruct"
    hf_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype="auto",            # <- use dtype (not torch_dtype)
        device_map="cpu",
        low_cpu_mem_usage=True,
    )
    hf_tok = AutoTokenizer.from_pretrained(model_name)
    if hf_tok.pad_token is None:
        hf_tok.pad_token = hf_tok.eos_token

    print(f"Loaded in {time.time()-t0:.1f}s")

    # 2) Outlines model
    ol_model = outlines.from_transformers(hf_model, hf_tok)

    # 3) Prompt
    text = "The new AI platform has some impressive features, like speeding up certain tasks, but it also feels unreliable at times and occasionally gives very strange results. Some colleagues think it will transform how we work, while others argue it’s overhyped and could even be risky. Personally, I’m undecided — it seems promising, yet I can’t tell if it’s genuinely positive or if the drawbacks outweigh the benefits."
    prompt = f'Analyze this: "{text}" and respond as JSON. Return confidence as # between 0.0 and 1.0.'

    # 4) Generate with JSON schema constraints (force stable backend)
    result = ol_model(
        prompt,
        output_type=Analysis,     # pass the Pydantic model itself
        max_new_tokens=256,
        do_sample=False,          # greedy decoding
        backend="outlines_core",  # <- avoid xgrammar with Qwen here
    )

    # 5) Parse (Outlines v1 returns a string)
    parsed = Analysis.model_validate_json(result)

    print("\nRESULTS")
    print(f"Summary:    {parsed.summary}")
    print(f"Sentiment:  {parsed.sentiment}")
    print(f"Confidence: {parsed.confidence:.3f}")

    print("\nRaw JSON:")
    print(json.dumps(parsed.model_dump(), indent=2))

if __name__ == "__main__":
    main()