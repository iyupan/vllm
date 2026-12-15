# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Batched multi-turn τ-bench runner (Airline & Retail) with vLLM spec metrics."""

from __future__ import annotations

import json
import sys
import time
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import regex as re

from .metrics import PhaseStats, split_request_spec_metrics

TAU_BENCH_ROOT = Path("/extra_panyu/benchmark/tau-bench")

_TOOL_CALL_JSON_RE = re.compile(
    r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL | re.I
)
_TOOL_CALL_FUNC_RE = re.compile(
    r"<tool_call>\s*<function=([^>\s]+)>\s*(.*?)\s*</function>\s*</tool_call>",
    re.DOTALL | re.I,
)
_TOOL_PARAM_RE = re.compile(
    r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>", re.DOTALL | re.I
)
_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.I)

_USER_SYSTEM_TEMPLATE = (
    "You are a user interacting with an agent.\n\n"
    "Instruction: {instruction}\n\n"
    "Rules:\n"
    "- Just generate one line at a time to simulate the user's message.\n"
    "- Do not give away all the instruction at once. Only provide the information "
    "that is necessary for the current step.\n"
    "- Do not hallucinate information that is not provided in the instruction. "
    "For example, if the agent asks for the order id but it is not mentioned in "
    "the instruction, do not make up an order id, just say you do not remember "
    "or have it.\n"
    "- If the instruction goal is satisfied, generate '###STOP###' as a "
    "standalone message without anything else to end the conversation.\n"
    "- Do not repeat the exact instruction in the conversation. Instead, use "
    "your own words to convey the same information.\n"
    "- Try to make the conversation as natural as possible, and stick to the "
    "personalities in the instruction."
)

_FALLBACK_TOOL_INSTRUCTION = (
    "\nYou have access to the following tools (JSON Schema):\n"
    "{tools_json}\n\n"
    "When you need to call a tool, emit ONLY a single tool call inside:\n"
    "<tool_call>\n"
    '{{"name": "<tool_name>", "arguments": {{...}}}}\n'
    "</tool_call>\n"
    "When responding directly to the user without calling a tool, write your "
    "normal reply directly without <tool_call> tags.\n"
)


def _import_tau_bench():
    """Import official tau-bench envs without requiring litellm to be installed."""
    if str(TAU_BENCH_ROOT) not in sys.path:
        sys.path.insert(0, str(TAU_BENCH_ROOT))
    if "litellm" not in sys.modules:
        stub = types.ModuleType("litellm")
        stub.completion = None  # type: ignore[attr-defined]
        sys.modules["litellm"] = stub
    from tau_bench.envs.airline.env import MockAirlineDomainEnv
    from tau_bench.envs.retail.env import MockRetailDomainEnv
    from tau_bench.types import RESPOND_ACTION_NAME, Action

    return MockAirlineDomainEnv, MockRetailDomainEnv, Action, RESPOND_ACTION_NAME


def _coerce_param_value(raw: str, schema_type: str | None) -> Any:
    text = raw.strip()
    if schema_type == "string":
        return text
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def _build_param_type_map(
    tools_info: list[dict[str, Any]] | None,
) -> dict[str, dict[str, str]]:
    if not tools_info:
        return {}
    mapping: dict[str, dict[str, str]] = {}
    for entry in tools_info:
        fn = entry.get("function", entry)
        name = fn.get("name")
        props = fn.get("parameters", {}).get("properties", {})
        if isinstance(name, str) and isinstance(props, dict):
            mapping[name] = {
                k: str(v.get("type", ""))
                for k, v in props.items()
                if isinstance(v, dict)
            }
    return mapping


def parse_tool_call(
    response_text: str,
    valid_tools: set[str],
    param_types: dict[str, dict[str, str]] | None = None,
) -> tuple[str, dict[str, Any]] | None:
    """Parse a single tool call from assistant response text.

    Supports Qwen3.5/3.8 XML ``<tool_call><function=...><parameter=...>`` tags,
    JSON ``<tool_call>{...}</tool_call>`` tags, fenced JSON, or bare JSON
    objects containing ``{"name": ..., "arguments": ...}``.
    """
    # 1. Qwen3.5/3.8 XML <tool_call><function=name><parameter=k>v</parameter>...
    for fn_name, body in _TOOL_CALL_FUNC_RE.findall(response_text):
        fn_name = fn_name.strip()
        if fn_name not in valid_tools:
            continue
        type_map = (param_types or {}).get(fn_name, {})
        args: dict[str, Any] = {}
        for p_name, p_val in _TOOL_PARAM_RE.findall(body):
            key = p_name.strip()
            args[key] = _coerce_param_value(p_val, type_map.get(key))
        return fn_name, args

    # 2. JSON inside <tool_call>, fenced code block, or standalone JSON object.
    candidates: list[str] = _TOOL_CALL_JSON_RE.findall(response_text)
    if not candidates:
        candidates = _FENCED_JSON_RE.findall(response_text)
    if not candidates:
        stripped = response_text.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            candidates = [stripped]

    for raw in candidates:
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        name = obj.get("name")
        args = obj.get("arguments", obj.get("parameters", {}))
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                continue
        if isinstance(name, str) and name in valid_tools and isinstance(args, dict):
            return name, args
    return None


def _encode_chat(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    *,
    thinking: bool,
    tools: list[dict[str, Any]] | None = None,
) -> list[int]:
    kwargs: dict[str, Any] = {
        "tokenize": True,
        "return_dict": False,
        "add_generation_prompt": True,
        "enable_thinking": thinking,
        "thinking": thinking,
    }
    if tools:
        try:
            ids = tokenizer.apply_chat_template(messages, tools=tools, **kwargs)
        except Exception:
            # Fallback for tokenizers without native `tools=` template support.
            patched: list[dict[str, str]] = []
            for m in messages:
                role = m["role"]
                if role == "tool":
                    patched.append(
                        {
                            "role": "user",
                            "content": f"Tool `{m.get('name', '')}` output:\n"
                            f"{m.get('content', '')}",
                        }
                    )
                elif role == "assistant" and m.get("tool_calls"):
                    tc = m["tool_calls"][0]["function"]
                    payload = json.dumps(
                        {"name": tc["name"], "arguments": tc["arguments"]},
                        ensure_ascii=False,
                    )
                    patched.append(
                        {
                            "role": "assistant",
                            "content": f"<tool_call>\n{payload}\n</tool_call>",
                        }
                    )
                else:
                    patched.append({"role": role, "content": m.get("content", "")})
            tool_note = _FALLBACK_TOOL_INSTRUCTION.format(
                tools_json=json.dumps(tools, ensure_ascii=False)
            )
            if patched and patched[0]["role"] == "system":
                patched[0] = {
                    "role": "system",
                    "content": patched[0]["content"] + "\n" + tool_note,
                }
            else:
                patched.insert(0, {"role": "system", "content": tool_note})
            ids = tokenizer.apply_chat_template(patched, **kwargs)
    else:
        ids = tokenizer.apply_chat_template(messages, **kwargs)
    if isinstance(ids, dict) or hasattr(ids, "input_ids"):
        ids = ids["input_ids"]
    return list(ids)


class _NoopUser:
    """Stub user preventing env.calculate_reward() from reading stdin."""

    def reset(self, instruction: str | None = None) -> str:
        return ""

    def step(self, content: str) -> str:
        return ""

    def get_total_cost(self) -> float:
        return 0.0


@dataclass
class _EpisodeState:
    task_index: int
    env: Any
    agent_messages: list[dict[str, Any]]
    user_messages: list[dict[str, Any]]
    overall: PhaseStats
    thinking: PhaseStats
    response: PhaseStats
    done: bool = False
    reward: float = 0.0
    turns: int = 0
    tool_calls: int = 0
    actions_log: list[dict[str, Any]] = field(default_factory=list)


def run_tau_domain(
    llm: Any,
    tokenizer: Any,
    *,
    domain: str,
    num_spec_tokens: int,
    sampling_kwargs: dict[str, Any],
    context_limit: int,
    max_tokens_per_turn: int,
    thinking: bool,
    marker_ids: list[int] | None,
    max_samples: int | None = None,
    max_turns: int = 30,
    batch_size: int = 64,
) -> dict[str, Any]:
    """Run batched multi-turn τ-bench Airline or Retail evaluation."""
    from vllm import SamplingParams

    AirlineEnv, RetailEnv, Action, RESPOND_ACTION_NAME = _import_tau_bench()
    env_cls = AirlineEnv if domain == "airline" else RetailEnv
    probe_env = env_cls(
        user_strategy="human",
        user_model="vllm",
        user_provider="local",
        task_split="test",
        task_index=0,
    )
    total_tasks = len(probe_env.tasks)
    if max_samples is not None:
        total_tasks = min(total_tasks, max_samples)
    valid_tools = set(probe_env.tools_map.keys())
    tools_info = probe_env.tools_info
    param_types = _build_param_type_map(tools_info)

    user_params = SamplingParams(
        temperature=0.0,
        max_tokens=256,
        seed=int(sampling_kwargs.get("seed", 42)),
    )

    all_records: list[dict[str, Any]] = []
    all_overall: list[PhaseStats] = []
    all_thinking: list[PhaseStats] = []
    all_response: list[PhaseStats] = []

    for start in range(0, total_tasks, batch_size):
        end = min(total_tasks, start + batch_size)
        episodes: list[_EpisodeState] = []
        for task_idx in range(start, end):
            env = env_cls(
                user_strategy="human",
                user_model="vllm",
                user_provider="local",
                task_split="test",
                task_index=task_idx,
            )
            env.data = env.data_load_func()
            env.user = _NoopUser()
            env.actions = []
            user_msgs = [
                {
                    "role": "system",
                    "content": _USER_SYSTEM_TEMPLATE.format(
                        instruction=env.task.instruction
                    ),
                },
                {"role": "user", "content": "Hi! How can I help you today?"},
            ]
            episodes.append(
                _EpisodeState(
                    task_index=task_idx,
                    env=env,
                    agent_messages=[{"role": "system", "content": env.wiki}],
                    user_messages=user_msgs,
                    overall=PhaseStats.empty(num_spec_tokens),
                    thinking=PhaseStats.empty(num_spec_tokens),
                    response=PhaseStats.empty(num_spec_tokens),
                )
            )

        # Initial simulated user opening message (not counted in agent metrics).
        init_prompts = [
            {
                "prompt_token_ids": _encode_chat(
                    tokenizer, ep.user_messages, thinking=False
                )
            }
            for ep in episodes
        ]
        init_outs = llm.generate(init_prompts, user_params, use_tqdm=False)
        for ep, out in zip(episodes, init_outs, strict=True):
            user_msg = out.outputs[0].text.strip()
            ep.user_messages.append({"role": "assistant", "content": user_msg})
            ep.agent_messages.append({"role": "user", "content": user_msg})

        for _turn in range(max_turns):
            active = [ep for ep in episodes if not ep.done]
            if not active:
                break

            # --- Agent turn (counted in speculative acceptance metrics) ---
            agent_prompts = []
            agent_params = []
            runnable: list[_EpisodeState] = []
            for ep in active:
                ids = _encode_chat(
                    tokenizer, ep.agent_messages, thinking=thinking, tools=tools_info
                )
                budget = min(max_tokens_per_turn, context_limit - len(ids) - 16)
                if budget <= 0:
                    ep.done = True
                    continue
                runnable.append(ep)
                agent_prompts.append({"prompt_token_ids": ids})
                agent_params.append(
                    SamplingParams(
                        **sampling_kwargs,
                        max_tokens=budget,
                        skip_special_tokens=False,
                    )
                )
            if not runnable:
                break

            t0 = time.perf_counter()
            agent_outs = llm.generate(agent_prompts, agent_params, use_tqdm=False)
            elapsed = time.perf_counter() - t0
            per_ep_sec = elapsed / len(runnable)

            need_user: list[tuple[_EpisodeState, str]] = []
            for ep, out in zip(runnable, agent_outs, strict=True):
                ep.turns += 1
                comp = out.outputs[0]
                tids = list(comp.token_ids)
                spec_m = comp.spec_decode_metrics
                if num_spec_tokens > 0 and spec_m is not None:
                    split_idx, ov, th, re_s = split_request_spec_metrics(
                        tids,
                        marker_ids,
                        spec_m.per_step_accepted,
                        spec_m.per_step_drafted,
                        num_spec_tokens,
                        thinking_enabled=thinking,
                    )
                else:
                    split_idx = None
                    ov = PhaseStats(tokens=len(tids), positions=[0] * num_spec_tokens)
                    th = PhaseStats.empty(num_spec_tokens)
                    re_s = PhaseStats(tokens=len(tids), positions=[0] * num_spec_tokens)

                ov.seconds = per_ep_sec
                ep.overall = PhaseStats.combine([ep.overall, ov])
                ep.thinking = PhaseStats.combine([ep.thinking, th])
                ep.response = PhaseStats.combine([ep.response, re_s])

                if thinking and split_idx is not None:
                    resp_ids = tids[split_idx:]
                    resp_text = tokenizer.decode(
                        resp_ids, skip_special_tokens=True
                    ).strip()
                else:
                    resp_text = tokenizer.decode(tids, skip_special_tokens=True).strip()
                    if "</think>" in resp_text:
                        resp_text = resp_text.split("</think>", 1)[1].strip()

                parsed = parse_tool_call(resp_text, valid_tools, param_types)
                if parsed is not None:
                    tool_name, tool_args = parsed
                    ep.tool_calls += 1
                    action = Action(name=tool_name, kwargs=tool_args)
                    ep.env.actions.append(action)
                    try:
                        obs = ep.env.tools_map[tool_name].invoke(
                            data=ep.env.data, **tool_args
                        )
                    except Exception as exc:
                        obs = f"Error: {exc}"
                    ep.actions_log.append(
                        {"type": "tool", "name": tool_name, "kwargs": tool_args}
                    )
                    ep.agent_messages.append(
                        {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "type": "function",
                                    "function": {
                                        "name": tool_name,
                                        "arguments": tool_args,
                                    },
                                }
                            ],
                        }
                    )
                    ep.agent_messages.append(
                        {
                            "role": "tool",
                            "name": tool_name,
                            "content": str(obs),
                        }
                    )
                    if tool_name in ep.env.terminate_tools:
                        ep.done = True
                else:
                    action = Action(
                        name=RESPOND_ACTION_NAME, kwargs={"content": resp_text}
                    )
                    ep.env.actions.append(action)
                    ep.actions_log.append({"type": "respond", "content": resp_text})
                    ep.agent_messages.append(
                        {"role": "assistant", "content": resp_text}
                    )
                    need_user.append((ep, resp_text))

            # --- User simulator turn (not counted in agent metrics) ---
            if need_user:
                user_prompts = []
                for ep, agent_reply in need_user:
                    ep.user_messages.append({"role": "user", "content": agent_reply})
                    user_prompts.append(
                        {
                            "prompt_token_ids": _encode_chat(
                                tokenizer, ep.user_messages, thinking=False
                            )
                        }
                    )
                user_outs = llm.generate(user_prompts, user_params, use_tqdm=False)
                for (ep, _), u_out in zip(need_user, user_outs, strict=True):
                    user_reply = u_out.outputs[0].text.strip()
                    ep.user_messages.append(
                        {"role": "assistant", "content": user_reply}
                    )
                    ep.agent_messages.append({"role": "user", "content": user_reply})
                    if "###STOP###" in user_reply:
                        ep.done = True

        for ep in episodes:
            reward_res = ep.env.calculate_reward()
            ep.reward = float(reward_res.reward)
            all_overall.append(ep.overall)
            all_thinking.append(ep.thinking)
            all_response.append(ep.response)
            all_records.append(
                {
                    "index": ep.task_index,
                    "task_id": f"tau_{domain}:{ep.task_index:04d}",
                    "instruction": ep.env.task.instruction,
                    "correct": ep.reward >= 1.0,
                    "reward": ep.reward,
                    "turns": ep.turns,
                    "tool_calls": ep.tool_calls,
                    "done": ep.done,
                    "overall": ep.overall.to_dict(),
                    "thinking": ep.thinking.to_dict(),
                    "response": ep.response.to_dict(),
                }
            )
        print(
            f"[tau_{domain}] finished {end}/{total_tasks} tasks, "
            f"pass^1={sum(r['correct'] for r in all_records)}/{len(all_records)}",
            flush=True,
        )

    overall_comb = PhaseStats.combine(all_overall)
    thinking_comb = PhaseStats.combine(all_thinking)
    response_comb = PhaseStats.combine(all_response)
    if num_spec_tokens > 0:
        overall_comb.check()
    return {
        "dataset": f"tau_{domain}",
        "count": len(all_records),
        "score": sum(r["correct"] for r in all_records),
        "score_unit": f"pass^1 /{len(all_records)}",
        "overall": overall_comb.to_dict(),
        "thinking": thinking_comb.to_dict(),
        "response": response_comb.to_dict(),
        "records": all_records,
    }
