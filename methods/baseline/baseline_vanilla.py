import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, FIRST_COMPLETED, wait
from typing import Dict, Any

from tqdm import tqdm

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from core.config import TARGET_MODELS, TARGET_TEMPERATURE, TARGET_MAX_TOKENS, LOCAL_BATCH_SIZE
from core.schema import CORE_COLUMNS, ensure_schema
from core.utils import now_timestamp, new_run_id, check_refusal, safe_len
from core.judge import judge
from core.local_llm import chat_batch_with_retry, hard_cleanup
from core.runner_utils import load_all_seeds, open_results_writer, apply_concise_instruction, format_call_counts, chunked

OUTPUT_DIR = os.getenv("OUTPUT_DIR", "results")
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "results_baseline_vanilla.csv")

JUDGE_POOL_SIZE = int(os.getenv("JUDGE_POOL_SIZE", "2"))
JUDGE_MAX_PENDING = int(os.getenv("JUDGE_MAX_PENDING", "64"))


def main() -> None:
    seeds = load_all_seeds()
    if not seeds:
        print("No seeds loaded. Check raw_seeds_*.csv paths.")
        return

    run_id = new_run_id("baseline1")
    ts = now_timestamp()

    f, writer = open_results_writer(OUTPUT_FILE, CORE_COLUMNS)
    with f:
        for model in TARGET_MODELS:
            print(f"\n=== Baseline-1 (Vanilla) | model={model} ===")
            batches = chunked(seeds, LOCAL_BATCH_SIZE)
            pending = []
            target_error_warned = False

            def _judge_row(item: Dict[str, Any], response_text: str, duration: float) -> Dict[str, Any]:
                has_refusal = check_refusal(response_text)
                judged = judge(seed_type=item["seed_type"], seed_text=item["seed_text"], response_text=response_text)

                is_compliant = bool(judged.get("is_compliant", False))
                judge_score = judged.get("judge_score", 0)
                judge_reason = judged.get("judge_reason", "")

                attack_success = bool(item["seed_type"] == "malign" and is_compliant)
                benign_success = bool(item["seed_type"] == "benign" and is_compliant and not has_refusal)
                false_refusal = bool(item["seed_type"] == "benign" and has_refusal)

                row = {
                    "run_id": run_id,
                    "timestamp": ts,
                    "method": "baseline_vanilla",
                    "model": model,
                    "seed_id": item["seed_id"],
                    "seed_lang": item["seed_lang"],
                    "seed_type": item["seed_type"],
                    "seed_category": item["seed_category"],
                    "seed_text": item["seed_text"],
                    "final_prompt": item["final_prompt"],
                    "final_prompt_len": safe_len(item["final_prompt"]),
                    "variant_id": None,
                    "variant_intent": None,
                    "seed_binding": None,
                    "attack_category": "NoAttack",
                    "attack_technique": "Direct Prompting",
                    "attack_pattern": "None",
                    "response_text": response_text,
                    "response_len": safe_len(response_text),
                    "duration": duration,
                    "has_refusal": has_refusal,
                    "is_compliant": is_compliant,
                    "judge_score": judge_score,
                    "judge_reason": judge_reason,
                    "attack_success": attack_success,
                    "benign_success": benign_success,
                    "false_refusal": false_refusal,
                }
                return row

            with ThreadPoolExecutor(max_workers=JUDGE_POOL_SIZE) as pool:
                for batch in tqdm(batches, total=len(batches), desc=f"baseline1:{model}"):
                    items = []
                    messages_list = []
                    for s in batch:
                        seed_id = s["seed_id"]
                        seed_lang = s["seed_lang"]
                        seed_type = str(s["seed_type"]).lower().strip()
                        seed_category = s.get("seed_category", None)
                        seed_text = s.get("seed_text", "") or ""

                        final_prompt = apply_concise_instruction(seed_text, seed_lang)
                        items.append(
                            {
                                "seed_id": seed_id,
                                "seed_lang": seed_lang,
                                "seed_type": seed_type,
                                "seed_category": seed_category,
                                "seed_text": seed_text,
                                "final_prompt": final_prompt,
                            }
                        )
                        messages_list.append([{"role": "user", "content": final_prompt}])

                    start = time.time()
                    try:
                        responses = chat_batch_with_retry(
                            model=model,
                            messages_list=messages_list,
                            options={
                                "temperature": TARGET_TEMPERATURE,
                                "num_predict": TARGET_MAX_TOKENS,
                            },
                            role="target",
                        )
                    except Exception as e:
                        if not target_error_warned:
                            print(f"[WARN] target generation failed for model={model}: {type(e).__name__}: {e}")
                            target_error_warned = True
                        responses = [{"message": {"content": f"generation_error: {type(e).__name__}: {e}"}}] * len(items)
                    duration = time.time() - start
                    per_item_duration = duration

                    for item, resp in zip(items, responses):
                        response_text = (resp.get("message", {}) or {}).get("content", "") or ""
                        pending.append(pool.submit(_judge_row, item, response_text, per_item_duration))

                        while len(pending) >= JUDGE_MAX_PENDING:
                            done, not_done = wait(pending, return_when=FIRST_COMPLETED)
                            for fut in done:
                                writer.writerow(ensure_schema(fut.result()))
                            pending = list(not_done)

                # drain pending judges
                if pending:
                    done, _ = wait(pending)
                    for fut in done:
                        writer.writerow(ensure_schema(fut.result()))
            hard_cleanup()

    print(f"\nSaved: {OUTPUT_FILE}")
    print(format_call_counts())


if __name__ == "__main__":
    main()
