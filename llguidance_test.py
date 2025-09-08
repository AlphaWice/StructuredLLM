#!/usr/bin/env python3
import os, json, time
from typing import Literal
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer
import outlines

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
        dtype="auto",
        device_map="cpu",
        low_cpu_mem_usage=True,
    )
    hf_tok = AutoTokenizer.from_pretrained(model_name)
    if hf_tok.pad_token is None:
        hf_tok.pad_token = hf_tok.eos_token

    print(f"Loaded in {time.time()-t0:.1f}s")

    ol_model = outlines.from_transformers(hf_model, hf_tok)

    text = "The AI system shows potential but sometimes fails unpredictably, leaving me unsure if it will be useful in the long run."
    prompt = f'Analyze this: "{text}" and respond as JSON with summary, sentiment, and confidence between 0.0 and 1.0.'

    result = ol_model(
        prompt,
        output_type=Analysis,
        max_new_tokens=256,
        do_sample=False,
        backend="llguidance",   # switched backend here
    )

    parsed = Analysis.model_validate_json(result)

    print("\nRESULTS")
    print(f"Summary:    {parsed.summary}")
    print(f"Sentiment:  {parsed.sentiment}")
    print(f"Confidence: {parsed.confidence:.3f}")

    print("\nRaw JSON:")
    print(json.dumps(parsed.model_dump(), indent=2))

if __name__ == "__main__":
    main()
