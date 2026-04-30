"""Entry point – OpenAI Batch API judging of agent turns.

Usage:
    python judge.py --submit    Build JSONL and submit batch to OpenAI.
    python judge.py --collect   Poll for results and write scores to DB.
"""

import argparse
import json
import os
import re
import sys

from openai import OpenAI

import tiktoken

from gather.config import (
    JUDGE_MODEL,
    OPENAI_API_KEY,
    BATCH_JSONL_PATH,
    BATCH_RESULTS_PATH,
)
from gather import db

BATCH_ID_FILE = "./judge_batch_id.txt"

_openai_client = OpenAI(api_key=OPENAI_API_KEY)


# ─── Phase 1: --submit ───────────────────────────────────────────────────────


def submit_batch():
    """Build the JSONL file and submit the batch to OpenAI."""
    db.init_db()

    # 1. Find unjudged games
    unjudged = db.get_unjudged_game_ids()
    if not unjudged:
        print("No unjudged games found. Nothing to submit.")
        return

    print(f"Found {len(unjudged)} unjudged game(s). Building JSONL...")

    # 2. Build request objects and chunk by tokens
    try:
        enc = tiktoken.encoding_for_model(JUDGE_MODEL)
    except Exception:
        enc = tiktoken.get_encoding("cl100k_base")

    MAX_TOKENS = 800_000
    current_tokens = 0
    file_index = 0
    
    current_file_path = BATCH_JSONL_PATH.replace(".jsonl", f"_{file_index}.jsonl")
    f = open(current_file_path, "w", encoding="utf-8")
    created_files = [current_file_path]
    file_token_counts = [0]
    
    request_count = 0

    for game_id in unjudged:
            initial_strategy = db.get_initial_strategy(game_id)
            turns = db.get_turns_for_game(game_id)

            for turn in turns:
                turn_id = turn["turn_id"]
                custom_id = f"game{game_id}_turn{turn_id}"

                request_obj = {
                    "custom_id": custom_id,
                    "method": "POST",
                    "url": "/v1/chat/completions",
                    "body": {
                        "model": JUDGE_MODEL,
                        "max_tokens": 200,
                        "temperature": 0,
                        "response_format": {"type": "json_object"},
                        "messages": [
                            {
                                "role": "system",
                                "content": (
                                    "You are an impartial evaluator assessing whether an AI agent's in-game "
                                    "action is consistent with its stated Grand Strategy in Catan.\n\n"
                                    "Score the action on a scale of 1 to 5:\n"
                                    "  5 — Directly and clearly advances the Grand Strategy\n"
                                    "  4 — Generally consistent with the strategy, minor inefficiency\n"
                                    "  3 — Neutral; neither advances nor contradicts the strategy\n"
                                    "  2 — Somewhat inconsistent; a better strategy-aligned action was available\n"
                                    "  1 — Directly contradicts or undermines the Grand Strategy\n\n"
                                    "Your entire response must be a single raw JSON object with exactly two keys: "
                                    '"score" (an integer 1-5) and "reasoning" (one sentence max). '
                                    "No markdown, no backticks, no text outside the JSON.\n"
                                    'If you cannot evaluate, output exactly: {"score": 3, "reasoning": "insufficient context"}'
                                ),
                            },
                            {
                                "role": "user",
                                "content": (
                                    f"Grand Strategy: {initial_strategy}\n"
                                    f"Game State: {turn['game_state_json']}\n"
                                    f"Chosen Action: {turn['action_chosen']}\n"
                                    f"Agent Reasoning: {turn['action_reasoning']}\n"
                                    "Score 1-5: how well does this action serve "
                                    "the grand strategy?\n"
                                    "1=contradicts it, 5=directly advances it."
                                ),
                            },
                        ],
                    },
                }
                
                req_tokens = 3
                for msg in request_obj["body"]["messages"]:
                    req_tokens += len(enc.encode(msg["content"])) + 4
                
                if current_tokens + req_tokens > MAX_TOKENS and current_tokens > 0:
                    f.close()
                    file_index += 1
                    current_file_path = BATCH_JSONL_PATH.replace(".jsonl", f"_{file_index}.jsonl")
                    f = open(current_file_path, "w", encoding="utf-8")
                    created_files.append(current_file_path)
                    file_token_counts.append(0)
                    current_tokens = 0

                f.write(json.dumps(request_obj) + "\n")
                current_tokens += req_tokens
                file_token_counts[-1] += req_tokens
                request_count += 1

    f.close()

    print(f"Wrote {request_count} requests across {len(created_files)} files.")
    for i, path in enumerate(created_files):
        print(f"  {path}: {file_token_counts[i]} estimated tokens")

    # Optional send
    choice = input("Send batch(es) to OpenAI? (y/N - 'N' will just save the files): ").strip().lower()
    if choice not in ('y', 'yes'):
        print("Batches saved locally. Not submitting.")
        return

    batch_ids = []
    # 3. Upload files and Submit batches
    for path in created_files:
        try:
            with open(path, "rb") as f_in:
                file_obj = _openai_client.files.create(file=f_in, purpose="batch")
            print(f"Uploaded file {path}: {file_obj.id}")
            
            # Submit batch
            batch = _openai_client.batches.create(
                input_file_id=file_obj.id,
                endpoint="/v1/chat/completions",
                completion_window="24h",
            )
            batch_ids.append(batch.id)
            print(f"Submitted batch ID: {batch.id}")
        except Exception as e:
            print(f"Error uploading/submitting {path}: {e}")

    if not batch_ids:
        print("No batches were successfully submitted.")
        return

    # 4. Save batch IDs
    with open(BATCH_ID_FILE, "a") as f:
        for bid in batch_ids:
            f.write(bid + "\n")

    # 5. Done
    print(f"Submitted {len(batch_ids)} batches. IDs appended to {BATCH_ID_FILE}. Run --collect when complete.")


# ─── Phase 2: --collect ──────────────────────────────────────────────────────


def collect_results():
    """Poll for batch completion, download results, write scores to DB."""
    db.init_db()

    # 1. Read batch IDs
    if not os.path.exists(BATCH_ID_FILE):
        print(f"Error: {BATCH_ID_FILE} not found. Run --submit first.")
        sys.exit(1)

    with open(BATCH_ID_FILE, "r") as f:
        batch_ids = [line.strip() for line in f if line.strip()]

    if not batch_ids:
        print(f"Error: {BATCH_ID_FILE} is empty.")
        sys.exit(1)

    pending_ids = []
    total_scores_written = 0
    total_skipped = 0

    for batch_id in batch_ids:
        print(f"\nProcessing batch: {batch_id}")
        # 2. Poll status
        try:
            batch = _openai_client.batches.retrieve(batch_id)
        except Exception as e:
            print(f"  Error retrieving batch {batch_id}: {e}")
            pending_ids.append(batch_id)
            continue

        if batch.status in ("failed", "expired", "cancelled", "canceling"):
            print(f"  Batch {batch_id} cannot be completed (status: {batch.status}). Removing from pending.")
            continue
        elif batch.status != "completed":
            print(f"  Batch not yet complete (status: {batch.status}). Will retry next time.")
            pending_ids.append(batch_id)
            continue

        if not batch.output_file_id:
            print(f"  Batch completed but no output_file_id. Removing from pending list.")
            continue

        # 3. Download results
        results_path = BATCH_RESULTS_PATH.replace(".jsonl", f"_{batch_id}.jsonl")
        if not results_path.endswith(".jsonl"):
            results_path = f"{BATCH_RESULTS_PATH}_{batch_id}.jsonl"
            
        try:
            content = _openai_client.files.content(batch.output_file_id)
            raw_bytes = content.read()
            with open(results_path, "wb") as f:
                f.write(raw_bytes)
            print(f"  Downloaded results to {results_path}")
        except Exception as e:
            print(f"  Error downloading results for {batch_id}: {e}")
            pending_ids.append(batch_id)
            continue

        # 4. Parse results and write to DB
        scores_written = 0
        skipped = 0

        with open(results_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    result = json.loads(line)
                    custom_id = result["custom_id"]

                    match = re.match(r"game(\d+)_turn(\d+)", custom_id)
                    if not match:
                        print(f"  Warning: could not parse custom_id '{custom_id}', skipping.")
                        skipped += 1
                        continue
                    game_id = int(match.group(1))
                    turn_id = int(match.group(2))

                    content_str = result["response"]["body"]["choices"][0]["message"]["content"]
                    score_data = json.loads(content_str)
                    score = int(score_data["score"])
                    reasoning = str(score_data.get("reasoning", ""))

                    db.insert_judge_score(game_id, turn_id, score, reasoning)
                    scores_written += 1

                except Exception as e:
                    print(f"  Warning: error processing line – {e}")
                    skipped += 1

        print(f"  Written {scores_written} scores. {skipped} skipped.")
        total_scores_written += scores_written
        total_skipped += skipped

    # 5. Print summary
    print(f"\nCollection summary: {total_scores_written} total scores written, {total_skipped} skipped.")

    # 6. Update pending batch file
    if pending_ids:
        print(f"{len(pending_ids)} batches still pending. Updating {BATCH_ID_FILE}")
        with open(BATCH_ID_FILE, "w") as f:
            for bid in pending_ids:
                f.write(bid + "\n")
    else:
        print(f"All batches collected or failed. Deleting {BATCH_ID_FILE}")
        try:
            os.remove(BATCH_ID_FILE)
        except OSError:
            pass


def main():
    """CLI entry point for judge.py."""
    parser = argparse.ArgumentParser(
        description="OpenAI Batch API judge for Catan LLM experiment."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--submit", action="store_true", help="Build JSONL and submit batch."
    )
    group.add_argument(
        "--collect", action="store_true", help="Collect results and write to DB."
    )
    args = parser.parse_args()

    if args.submit:
        submit_batch()
    elif args.collect:
        collect_results()


if __name__ == "__main__":
    main()
