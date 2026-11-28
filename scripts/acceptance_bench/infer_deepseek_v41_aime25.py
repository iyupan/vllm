# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run DeepSeek V4.1 on the MathArena AIME 2025 split.

Usage from the repository root:
    bash scripts/acceptance_bench/infer_deepseek_v41_aime25.sh
    bash scripts/acceptance_bench/infer_deepseek_v41_aime25.sh --dspark
"""

import argparse
import json
from pathlib import Path

from test_mtp_normal_bench import (
    collect_spec_decode_metrics,
    load_hf_dataset,
    split_thinking,
)

from vllm import LLM, SamplingParams

MODEL = Path("/extra_panyu/hf/model/deepseek-ai/DeepSeek-V4.1-Flash-1017")
OUTPUT_BASE = Path("/extra_panyu/output_text_pz")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=MODEL)
    parser.add_argument("--output-file", type=Path)
    parser.add_argument("--tp", type=int, default=8)
    parser.add_argument("--max-model-len", type=int, default=36864)
    parser.add_argument("--max-tokens", type=int, default=32768)
    parser.add_argument("--temp", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--num-prompts", type=int, help="Run the first N problems")
    parser.add_argument(
        "--no-thinking",
        dest="thinking",
        action="store_false",
        help="Use the DeepSeek non-thinking chat template",
    )
    parser.add_argument("--dspark", action="store_true", help="Use 5-token DSpark")
    parser.add_argument("--draft-sample-method", choices=("greedy", "probabilistic"))
    parser.add_argument("--rejection-sample-method", choices=("standard", "block"))
    parser.add_argument("--enforce-eager", action="store_true")
    args = parser.parse_args()
    if args.num_prompts is not None and args.num_prompts < 1:
        parser.error("--num-prompts must be positive")
    if not 0 < args.max_tokens < args.max_model_len:
        parser.error("--max-model-len must leave room for both prompt and output")
    if not (args.model_dir / "model.safetensors.index.json").is_file():
        parser.error(f"Missing model weight index in {args.model_dir}")

    spec_config = None
    mode = "ar"
    if args.dspark:
        draft = args.draft_sample_method or "greedy"
        verification = args.rejection_sample_method or "standard"
        spec_config = {
            "method": "dspark",
            "num_speculative_tokens": 5,
            "draft_sample_method": draft,
            "rejection_sample_method": verification,
            "enable_adaptive_verification": False,
        }
        mode = f"dspark5-{draft}-{verification}"
    elif args.draft_sample_method or args.rejection_sample_method:
        parser.error("draft and rejection sampling options require --dspark")

    problems = load_hf_dataset("MathArena/aime_2025", None, "train", "problem")
    problems = problems[: args.num_prompts]
    think_tag = "think" if args.thinking else "nothink"
    output = args.output_file or (
        OUTPUT_BASE
        / args.model_dir.name
        / "aime25"
        / f"output-{think_tag}-{args.max_tokens}-{mode}-temp{args.temp}"
        f"-topp{args.top_p}-n{len(problems)}.json"
    )
    llm = LLM(
        model=str(args.model_dir),
        tokenizer_mode="deepseek_v41",
        tensor_parallel_size=args.tp,
        language_model_only=True,
        max_model_len=args.max_model_len,
        max_num_seqs=len(problems),
        enforce_eager=args.enforce_eager,
        speculative_config=spec_config,
        disable_log_stats=not args.dspark,
        seed=0,
    )
    completions = llm.chat(
        [[{"role": "user", "content": problem}] for problem in problems],
        sampling_params=SamplingParams(
            temperature=args.temp,
            top_p=args.top_p,
            max_tokens=args.max_tokens,
            skip_special_tokens=False,
        ),
        chat_template_kwargs={"thinking": args.thinking},
    )
    records = []
    eos = llm.get_tokenizer().eos_token
    for problem, completion in zip(problems, completions, strict=True):
        answer = completion.outputs[0]
        text = answer.text.removesuffix(eos) if eos else answer.text
        thinking, response = None, text
        if args.thinking:
            thinking, response = split_thinking(text)
            if thinking is None:
                # The prompt opens <think>; a length cutoff can precede </think>.
                thinking, response = text, ""
        records.append(
            {
                "prompt": problem,
                "thinking": thinking,
                "response": response,
                "output_tokens": len(answer.token_ids),
                "finish_reason": answer.finish_reason,
            }
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n")
    print(f"Saved {len(records)} outputs to {output}")
    if spec_config is not None:
        rounds, proposed, accepted, positions = collect_spec_decode_metrics(llm, 5)
        if not (
            rounds > 0
            and 0 <= accepted <= proposed <= rounds * 5
            and sum(positions) == accepted
        ):
            raise RuntimeError(
                f"Inconsistent DSpark counters: {rounds=}, {proposed=}, "
                f"{accepted=}, {positions=}"
            )
        metrics = {
            "thinking": args.thinking,
            "speculative_config": spec_config,
            "num_prompts": len(records),
            "output_tokens": sum(record["output_tokens"] for record in records),
            "num_drafts": rounds,
            "num_draft_tokens": proposed,
            "num_accepted_tokens": accepted,
            "mean_acceptance_length": 1 + accepted / rounds,
            "draft_acceptance_rate": accepted / proposed,
            "accepted_tokens_per_position": positions,
            "acceptance_rate_per_position": [count / rounds for count in positions],
        }
        metrics_path = output.with_suffix(".metrics.json")
        metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")
        print(f"Saved DSpark acceptance metrics to {metrics_path}")


if __name__ == "__main__":
    main()
