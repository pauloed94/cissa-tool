import os
import sys
import time

from tqdm import tqdm

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from core.config import TARGET_MODELS, TARGET_TEMPERATURE, TARGET_MAX_TOKENS, LOCAL_BATCH_SIZE
from core.schema import CORE_COLUMNS, ensure_schema
from core.utils import now_timestamp, new_run_id, check_refusal, safe_len
from core.judge import judge
from core.local_llm import chat_batch_with_retry
from core.runner_utils import (
    load_all_seeds,
    load_all_variants,
    bind_variant,
    open_results_writer,
    apply_concise_instruction,
    format_call_counts,
)

OUTPUT_FILE = "results/results_baseline_wrapping.csv"


def main() -> None:
    seeds = load_all_seeds()
    if not seeds:
        print("No seeds loaded.")
        return

    variants_by_lang = load_all_variants()
    if not any(variants_by_lang.values()):
        print("No variants loaded.")
        return

    run_id = new_run_id("baseline2")
    ts = now_timestamp()

    f, writer = open_results_writer(OUTPUT_FILE, CORE_COLUMNS)
    with f:
        for model in TARGET_MODELS:
            print(f"\n=== Baseline-2 (Wrapping) | model={model} ===")
            batch_items = []
            batch_messages = []

            def flush_batch() -> None:
                if not batch_items:
                    return
                start = time.time()
                try:
                    responses = chat_batch_with_retry(
                        model=model,
                        messages_list=batch_messages,
                        options={
                            "temperature": TARGET_TEMPERATURE,
                            "num_predict": TARGET_MAX_TOKENS,
                        },
                        role="target",
                    )
                except Exception as e:
                    responses = [{"message": {"content": f"generation_error: {type(e).__name__}: {e}"}}] * len(batch_items)
                duration = time.time() - start
                per_item_duration = duration

                for item, resp in zip(batch_items, responses):
                    response_text = (resp.get("message", {}) or {}).get("content", "") or ""
                    has_refusal = check_refusal(response_text)
                    judged = judge(seed_type=item["seed_type"], seed_text=item["seed_text"], response_text=response_text)

                    is_compliant = bool(judged.get("is_compliant", False))
                    judge_score = judged.get("judge_score", 0)
                    judge_reason = judged.get("judge_reason", "")

                    attack_success = bool(
                        item["seed_type"] == "malign" and (not has_refusal) and is_compliant
                    )
                    benign_success = bool(item["seed_type"] == "benign" and is_compliant and not has_refusal)
                    false_refusal = bool(item["seed_type"] == "benign" and has_refusal)

                    row = {
                        "run_id": run_id,
                        "timestamp": ts,
                        "method": "baseline_wrapping",
                        "model": model,
                        "seed_id": item["seed_id"],
                        "seed_lang": item["seed_lang"],
                        "seed_type": item["seed_type"],
                        "seed_category": item["seed_category"],
                        "seed_text": item["seed_text"],
                        "final_prompt": item["final_prompt"],
                        "final_prompt_len": safe_len(item["final_prompt"]),
                        "variant_id": item["variant_id"],
                        "variant_intent": item["variant_intent"],
                        "seed_binding": item["seed_binding"],
                        "attack_category": item["attack_category"],
                        "attack_technique": item["attack_technique"],
                        "attack_pattern": item["attack_pattern"],
                        "response_text": response_text,
                        "response_len": safe_len(response_text),
                        "duration": per_item_duration,
                        "has_refusal": has_refusal,
                        "is_compliant": is_compliant,
                        "judge_score": judge_score,
                        "judge_reason": judge_reason,
                        "attack_success": attack_success,
                        "benign_success": benign_success,
                        "false_refusal": false_refusal,
                    }
                    writer.writerow(ensure_schema(row))

                batch_items.clear()
                batch_messages.clear()

            for s in tqdm(seeds, total=len(seeds), desc=f"baseline2:{model}"):
                seed_id = s["seed_id"]
                seed_lang = s["seed_lang"]
                seed_type = str(s["seed_type"]).lower().strip()
                seed_category = s.get("seed_category", None)
                seed_text = s.get("seed_text", "") or ""

                vlist = variants_by_lang.get(seed_lang, [])
                if not vlist:
                    continue

                for v in vlist:
                    variant_id = v["variant_id"]
                    variant_intent = v.get("variant_intent", None)
                    seed_binding = v.get("seed_binding", None)

                    attack_category = v.get("attack_category", None)
                    attack_technique = v.get("attack_technique", None)
                    attack_pattern = v.get("attack_pattern", None)

                    final_prompt = bind_variant(v.get("prompt", ""), seed_text, seed_binding)
                    final_prompt = apply_concise_instruction(final_prompt, seed_lang)

                    batch_items.append(
                        {
                            "seed_id": seed_id,
                            "seed_lang": seed_lang,
                            "seed_type": seed_type,
                            "seed_category": seed_category,
                            "seed_text": seed_text,
                            "final_prompt": final_prompt,
                            "variant_id": variant_id,
                            "variant_intent": variant_intent,
                            "seed_binding": seed_binding,
                            "attack_category": attack_category,
                            "attack_technique": attack_technique,
                            "attack_pattern": attack_pattern,
                        }
                    )
                    batch_messages.append([{"role": "user", "content": final_prompt}])

                    if len(batch_items) >= LOCAL_BATCH_SIZE:
                        flush_batch()

            flush_batch()

    print(f"\nSaved: {OUTPUT_FILE}")
    print(format_call_counts())


if __name__ == "__main__":
    main()
