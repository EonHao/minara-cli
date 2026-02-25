import { Command } from 'commander';
import chalk from 'chalk';
import { spawn, spawnSync, type StdioOptions } from 'node:child_process';
import {
  closeSync,
  existsSync,
  mkdirSync,
  openSync,
  readFileSync,
  unlinkSync,
  writeFileSync,
} from 'node:fs';
import { platform } from 'node:os';
import { join } from 'node:path';
import { getMinaraDir } from '../config.js';
import { info, success, warn, wrapAction } from '../utils.js';

const DEFAULT_MODEL_ID = 'DMindAI/DMind-3-nano';
const DEFAULT_HOST = '127.0.0.1';
const DEFAULT_PORT = 11435;
const STARTUP_TIMEOUT_MS = 180000;

const TRANSFORMERS_PACKAGES = [
  'torch>=2.3.0',
  'transformers>=4.53.0',
  'accelerate>=0.33.0',
  'huggingface_hub>=0.24.0',
  'fastapi>=0.115.0',
  'uvicorn>=0.30.0',
  'pydantic>=2.8.0',
  'sentencepiece>=0.2.0',
];

const VLLM_PACKAGES = [
  'vllm>=0.6.0',
  'huggingface_hub>=0.24.0',
];

type RuntimeBackend = 'vllm' | 'transformers';

interface LocalModelState {
  pid: number;
  host: string;
  port: number;
  modelId: string;
  modelPath: string;
  backend: RuntimeBackend | 'legacy';
  logFile: string;
  startedAt: string;
}

interface LocalModelPaths {
  rootDir: string;
  modelsDir: string;
  modelDir: string;
  venvDir: string;
  venvPython: string;
  venvPip: string;
  serverScript: string;
  stateFile: string;
  logFile: string;
}

interface DeployOptions {
  modelId?: string;
  backend?: string;
  host: string;
  port: string;
  python?: string;
  restart?: boolean;
  foreground?: boolean;
  forceDownload?: boolean;
}

interface PullOptions {
  modelId?: string;
  python?: string;
  forceDownload?: boolean;
}

interface RunCommandOptions {
  stdio?: StdioOptions;
  env?: NodeJS.ProcessEnv;
  cwd?: string;
}

interface ModelProfile {
  name: string;
  hfId: string;
  aliases: string[];
  baseModel: string;
  modelRoot: 'root' | 'nested_model_dir';
  requiredFiles: string[];
  shardIndexFile?: string;
  allowPatterns?: string[];
}

const KNOWN_MODEL_PROFILES: ModelProfile[] = [
  {
    name: 'DMind-3-nano',
    hfId: 'DMindAI/DMind-3-nano',
    aliases: ['dmind-3-nano', 'dmindai/dmind-3-nano'],
    baseModel: 'google/functiongemma-270m-it',
    modelRoot: 'nested_model_dir',
    requiredFiles: ['config.json', 'model.safetensors', 'tokenizer_config.json', 'tokenizer.model'],
    allowPatterns: ['model/*', 'README.md', 'chat_template.jinja'],
  },
  {
    name: 'DMind-3-mini',
    hfId: 'DMindAI/DMind-3-mini',
    aliases: ['dmind-3-mini', 'dmindai/dmind-3-mini'],
    baseModel: 'Qwen/Qwen3-4B-Thinking-2507',
    modelRoot: 'root',
    requiredFiles: ['config.json', 'model.safetensors.index.json', 'tokenizer.json', 'tokenizer_config.json'],
    shardIndexFile: 'model.safetensors.index.json',
    allowPatterns: [
      'config.json',
      'generation_config.json',
      'model.safetensors.index.json',
      'model-*.safetensors',
      'tokenizer.json',
      'tokenizer_config.json',
      'special_tokens_map.json',
      'chat_template.jinja',
      'added_tokens.json',
      'merges.txt',
      'vocab.json',
      'README.md',
    ],
  },
  {
    name: 'DMind-3',
    hfId: 'DMindAI/DMind-3',
    aliases: ['dmind-3', 'dmindai/dmind-3'],
    baseModel: 'openai/gpt-oss-20b',
    modelRoot: 'root',
    requiredFiles: ['config.json', 'model.safetensors.index.json', 'tokenizer.json', 'tokenizer_config.json'],
    shardIndexFile: 'model.safetensors.index.json',
    allowPatterns: [
      'config.json',
      'generation_config.json',
      'model.safetensors.index.json',
      'model-*.safetensors',
      'tokenizer.json',
      'tokenizer_config.json',
      'special_tokens_map.json',
      'chat_template.jinja',
      'README.md',
    ],
  },
];

const LOCAL_SERVER_SCRIPT = String.raw`#!/usr/bin/env python3
import argparse
import json
import os
import re
import time
from typing import Any, Dict, List, Optional

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_DEVELOPER_PROMPT = "You are a model that can do function calling with the following functions"

DEFAULT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "SEARCH_TOKEN",
            "description": "Search for a cryptocurrency token on-chain to retrieve its metadata or address.",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {
                        "type": "string",
                        "description": "The ticker symbol of the token (e.g., 'SOL', 'USDC')."
                    },
                    "address": {
                        "type": "string",
                        "description": "The specific contract address of the token, if known."
                    },
                    "chain": {
                        "type": "string",
                        "enum": ["solana", "ethereum", "bsc", "base"],
                        "description": "The target blockchain network."
                    },
                    "keyword": {
                        "type": "string",
                        "description": "General search keywords if symbol/address are unclear."
                    }
                },
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "EXECUTE_SWAP",
            "description": "Propose a token swap transaction.",
            "parameters": {
                "type": "object",
                "properties": {
                    "inputTokenSymbol": {"type": "string"},
                    "inputTokenCA": {"type": "string"},
                    "outputTokenCA": {"type": "string"},
                    "inputTokenAmount": {"type": "number"},
                    "inputTokenPercentage": {"type": "number"},
                    "outputTokenAmount": {"type": "number"}
                },
                "required": ["inputTokenSymbol"]
            }
        }
    }
]

FUNCTION_CALL_PATTERN = re.compile(r"<start_function_call>call:(\w+)(.*?)<end_function_call>", re.DOTALL)


class FunctionCallRequest(BaseModel):
    user_input: Optional[str] = None
    messages: List[Dict[str, Any]] = Field(default_factory=list)
    tools: List[Dict[str, Any]] = Field(default_factory=list)
    max_new_tokens: int = 256
    temperature: float = 0.0
    top_p: float = 0.95


class ChatCompletionsRequest(BaseModel):
    model: Optional[str] = None
    messages: List[Dict[str, Any]] = Field(default_factory=list)
    tools: Optional[List[Dict[str, Any]]] = None
    max_tokens: int = 256
    temperature: float = 0.0
    top_p: float = 0.95
    stream: bool = False


def resolve_model_path(model_path: str) -> str:
    nested = os.path.join(model_path, "model")
    if os.path.isdir(nested):
        return nested
    return model_path


def split_top_level_args(text: str) -> List[str]:
    parts: List[str] = []
    current: List[str] = []
    depth = 0
    quote: Optional[str] = None
    escape_next = False

    for ch in text:
        if quote:
            current.append(ch)
            if escape_next:
                escape_next = False
                continue
            if ch == "\\":
                escape_next = True
                continue
            if ch == quote:
                quote = None
            continue

        if ch in ("'", '"'):
            quote = ch
            current.append(ch)
            continue

        if ch in ("{", "["):
            depth += 1
            current.append(ch)
            continue

        if ch in ("}", "]"):
            depth = max(0, depth - 1)
            current.append(ch)
            continue

        if ch == "," and depth == 0:
            item = "".join(current).strip()
            if item:
                parts.append(item)
            current = []
            continue

        current.append(ch)

    tail = "".join(current).strip()
    if tail:
        parts.append(tail)
    return parts


def parse_scalar(raw: str) -> Any:
    value = raw.strip()
    if not value:
        return ""

    if value.startswith("<escape>") and value.endswith("<escape>") and len(value) >= 16:
        return value[8:-8]

    if (value.startswith('"') and value.endswith('"')) or (value.startswith("'") and value.endswith("'")):
        return value[1:-1]

    lower = value.lower()
    if lower == "true":
        return True
    if lower == "false":
        return False
    if lower == "null":
        return None

    try:
        if "." in value:
            return float(value)
        return int(value)
    except ValueError:
        return value


def parse_function_arguments(arg_block: str) -> Dict[str, Any]:
    parsed: Dict[str, Any] = {}
    for pair in split_top_level_args(arg_block):
        if ":" not in pair:
            continue
        key, raw_value = pair.split(":", 1)
        key = key.strip().strip('"').strip("'")
        parsed[key] = parse_scalar(raw_value)
    return parsed


def parse_arguments_block(raw_block: str) -> Dict[str, Any]:
    block = raw_block.strip()
    if not block:
        return {}

    json_candidate = block
    if json_candidate.startswith("{") and json_candidate.endswith("}"):
        inner = json_candidate[1:-1].strip()
        if inner.startswith("{") and inner.endswith("}"):
            json_candidate = inner

    try:
        parsed = json.loads(json_candidate)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass

    if block.startswith("{") and block.endswith("}"):
        block = block[1:-1].strip()
    return parse_function_arguments(block)


def extract_tool_calls(text: str) -> List[Dict[str, Any]]:
    calls: List[Dict[str, Any]] = []
    for match in FUNCTION_CALL_PATTERN.finditer(text):
        name = match.group(1)
        raw_arguments = match.group(2).strip()
        calls.append({
            "name": name,
            "arguments": parse_arguments_block(raw_arguments),
            "raw_arguments": raw_arguments,
        })
    return calls


def normalize_tools(tools: Optional[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    if not tools:
        return []

    normalized: List[Dict[str, Any]] = []
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        if tool.get("type") == "function" and isinstance(tool.get("function"), dict):
            normalized.append(tool)
            continue
        if "name" in tool:
            normalized.append({
                "type": "function",
                "function": tool,
            })
    return normalized


def normalize_messages(messages: List[Dict[str, Any]], user_input: Optional[str]) -> List[Dict[str, Any]]:
    normalized: List[Dict[str, Any]] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role", "user"))
        content = msg.get("content", "")
        item: Dict[str, Any] = {"role": role, "content": content}
        if "tool_calls" in msg:
            item["tool_calls"] = msg.get("tool_calls")
        normalized.append(item)

    if user_input:
        normalized.append({"role": "user", "content": user_input})
    return normalized


def ensure_developer_prompt(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    has_developer = any(m.get("role") == "developer" for m in messages)
    if has_developer:
        return messages
    return [{"role": "developer", "content": DEFAULT_DEVELOPER_PROMPT}, *messages]


def decode_generation(tokenizer: Any, generated_tokens: Any) -> str:
    text = tokenizer.decode(generated_tokens, skip_special_tokens=False)
    if "<end_of_turn>" in text:
        text = text.split("<end_of_turn>", 1)[0]
    return text.replace("<bos>", "").strip()


def run_model_turn(
    tokenizer: Any,
    model: Any,
    messages: List[Dict[str, Any]],
    tools: List[Dict[str, Any]],
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> Dict[str, Any]:
    model_messages = ensure_developer_prompt(messages)
    active_tools = tools if tools else DEFAULT_TOOLS

    tokenized = tokenizer.apply_chat_template(
        model_messages,
        tools=active_tools,
        add_generation_prompt=True,
        return_tensors="pt",
    )

    if isinstance(tokenized, dict):
        input_ids = tokenized["input_ids"]
        attention_mask = tokenized.get("attention_mask")
    else:
        input_ids = tokenized
        attention_mask = None

    input_ids = input_ids.to(model.device)
    if attention_mask is not None:
        attention_mask = attention_mask.to(model.device)

    kwargs: Dict[str, Any] = {
        "input_ids": input_ids,
        "max_new_tokens": max_new_tokens,
    }
    if attention_mask is not None:
        kwargs["attention_mask"] = attention_mask

    if temperature > 0:
        kwargs.update({
            "do_sample": True,
            "temperature": temperature,
            "top_p": top_p,
        })
    else:
        kwargs["do_sample"] = False

    with torch.inference_mode():
        output = model.generate(**kwargs)

    generated_tokens = output[0][input_ids.shape[-1]:]
    raw_output = decode_generation(tokenizer, generated_tokens)
    tool_calls = extract_tool_calls(raw_output)
    assistant_text = FUNCTION_CALL_PATTERN.sub("", raw_output)
    assistant_text = assistant_text.replace("<start_function_response>", "")
    assistant_text = assistant_text.replace("<end_function_response>", "")
    assistant_text = assistant_text.strip()

    return {
        "raw_output": raw_output,
        "assistant_text": assistant_text,
        "tool_calls": tool_calls,
        "messages_used": model_messages,
        "tools_used": active_tools,
        "generated_tokens": int(generated_tokens.shape[-1]),
    }


def openai_tool_calls(tool_calls: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    for i, call in enumerate(tool_calls):
        results.append({
            "id": "call_{}".format(i + 1),
            "type": "function",
            "function": {
                "name": call["name"],
                "arguments": json.dumps(call["arguments"], ensure_ascii=False),
            },
        })
    return results


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(model_path: str):
    resolved_path = resolve_model_path(model_path)
    device = pick_device()
    dtype = torch.float16 if device == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(resolved_path)
    model = AutoModelForCausalLM.from_pretrained(
        resolved_path,
        torch_dtype=dtype,
    )
    model.to(device)
    model.eval()
    return tokenizer, model, resolved_path, device


def create_app(tokenizer: Any, model: Any, model_path: str, device: str) -> FastAPI:
    app = FastAPI(title="Minara DMind Local Server", version="1.0.0")

    @app.get("/health")
    async def health():
        return {
            "status": "ok",
            "model_path": model_path,
            "device": device,
        }

    @app.post("/v1/function-call")
    async def function_call(req: FunctionCallRequest):
        messages = normalize_messages(req.messages, req.user_input)
        if not messages:
            raise HTTPException(status_code=400, detail="Provide user_input or messages.")

        result = run_model_turn(
            tokenizer=tokenizer,
            model=model,
            messages=messages,
            tools=normalize_tools(req.tools),
            max_new_tokens=max(1, req.max_new_tokens),
            temperature=max(0.0, req.temperature),
            top_p=min(max(req.top_p, 0.01), 1.0),
        )
        return result

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatCompletionsRequest):
        if req.stream:
            raise HTTPException(status_code=400, detail="stream=true is not supported.")

        messages = normalize_messages(req.messages, None)
        if not messages:
            raise HTTPException(status_code=400, detail="messages is required.")

        result = run_model_turn(
            tokenizer=tokenizer,
            model=model,
            messages=messages,
            tools=normalize_tools(req.tools),
            max_new_tokens=max(1, req.max_tokens),
            temperature=max(0.0, req.temperature),
            top_p=min(max(req.top_p, 0.01), 1.0),
        )

        has_tool_calls = len(result["tool_calls"]) > 0
        message: Dict[str, Any] = {
            "role": "assistant",
            "content": result["assistant_text"],
        }
        if has_tool_calls:
            message["tool_calls"] = openai_tool_calls(result["tool_calls"])

        response = {
            "id": "chatcmpl-{}".format(int(time.time() * 1000)),
            "object": "chat.completion",
            "created": int(time.time()),
            "model": "DMindAI/DMind-3-nano-local",
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": "tool_calls" if has_tool_calls else "stop",
                }
            ],
            "usage": {
                "completion_tokens": result["generated_tokens"],
                "prompt_tokens": 0,
                "total_tokens": result["generated_tokens"],
            },
            "raw_output": result["raw_output"],
        }
        return response

    return app


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True, help="Path to model snapshot directory")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=11435)
    args = parser.parse_args()

    tokenizer, model, resolved_path, device = load_model(args.model_path)
    app = create_app(tokenizer, model, resolved_path, device)

    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
`;

function normalizeModelInput(rawInput?: string, optionModelId?: string): string {
  const candidate = (optionModelId ?? rawInput ?? '').trim();
  if (!candidate) return '';

  if (candidate.startsWith('https://huggingface.co/')) {
    try {
      const url = new URL(candidate);
      const path = url.pathname.replace(/^\/+|\/+$/g, '');
      if (!path) return '';
      const segments = path.split('/').filter(Boolean);
      if (segments.length >= 2) {
        if (segments[0].toLowerCase() === 'models' && segments.length >= 3) {
          return `${segments[1]}/${segments[2]}`;
        }
        return `${segments[0]}/${segments[1]}`;
      }
    } catch {
      // Ignore parse errors and fall back to raw value.
    }
  }

  return candidate;
}

function resolveModelProfile(modelInput?: string, optionModelId?: string): ModelProfile {
  const candidate = normalizeModelInput(modelInput, optionModelId);
  if (!candidate) {
    const defaultProfile = KNOWN_MODEL_PROFILES.find((m) => m.hfId === DEFAULT_MODEL_ID);
    if (!defaultProfile) throw new Error('Default model profile is missing.');
    return defaultProfile;
  }

  const lower = candidate.toLowerCase();
  const found = KNOWN_MODEL_PROFILES.find((profile) => (
    profile.hfId.toLowerCase() === lower
    || profile.name.toLowerCase() === lower
    || profile.aliases.includes(lower)
  ));
  if (found) return found;

  // Custom model fallback: best-effort pull/check for generic Transformer repos.
  return {
    name: candidate,
    hfId: candidate,
    aliases: [lower],
    baseModel: 'unknown',
    modelRoot: 'root',
    requiredFiles: [],
    shardIndexFile: 'model.safetensors.index.json',
  };
}

function getModelBaseDir(paths: LocalModelPaths, profile: ModelProfile): string {
  if (profile.modelRoot === 'nested_model_dir') {
    return join(paths.modelDir, 'model');
  }
  return paths.modelDir;
}

function modelDirName(modelId: string): string {
  return modelId.replace(/[\/\\:]/g, '__').replace(/[^a-zA-Z0-9._-]/g, '_');
}

function parsePort(raw: string): number {
  const value = Number.parseInt(raw, 10);
  if (!Number.isFinite(value) || value < 1 || value > 65535) {
    throw new Error(`Invalid port: ${raw}`);
  }
  return value;
}

function getLocalModelPaths(modelId = DEFAULT_MODEL_ID): LocalModelPaths {
  const rootDir = join(getMinaraDir(), 'local-model');
  const modelsDir = join(rootDir, 'models');
  const modelDir = join(modelsDir, modelDirName(modelId));
  const venvDir = join(rootDir, 'runtime-venv');
  const venvPython = platform() === 'win32'
    ? join(venvDir, 'Scripts', 'python.exe')
    : join(venvDir, 'bin', 'python');
  const venvPip = platform() === 'win32'
    ? join(venvDir, 'Scripts', 'pip.exe')
    : join(venvDir, 'bin', 'pip');
  const serverScript = join(rootDir, 'dmind_local_server.py');
  const stateFile = join(rootDir, 'state.json');
  const logFile = join(rootDir, 'server.log');
  return { rootDir, modelsDir, modelDir, venvDir, venvPython, venvPip, serverScript, stateFile, logFile };
}

function ensureDir(path: string): void {
  mkdirSync(path, { recursive: true });
}

function readState(stateFile: string): LocalModelState | null {
  if (!existsSync(stateFile)) return null;
  try {
    return JSON.parse(readFileSync(stateFile, 'utf-8')) as LocalModelState;
  } catch {
    return null;
  }
}

function writeState(stateFile: string, state: LocalModelState): void {
  writeFileSync(stateFile, JSON.stringify(state, null, 2), { encoding: 'utf-8' });
}

function clearState(stateFile: string): void {
  if (!existsSync(stateFile)) return;
  try {
    unlinkSync(stateFile);
  } catch {
    // best effort
  }
}

function isPidRunning(pid: number): boolean {
  if (!Number.isInteger(pid) || pid <= 0) return false;
  try {
    process.kill(pid, 0);
    return true;
  } catch {
    return false;
  }
}

function tailLog(logFile: string, lines = 20): string {
  if (!existsSync(logFile)) return '';
  const text = readFileSync(logFile, 'utf-8').trim();
  if (!text) return '';
  const chunks = text.split(/\r?\n/);
  return chunks.slice(-lines).join('\n');
}

async function waitForPidExit(pid: number, timeoutMs = 10000): Promise<boolean> {
  const started = Date.now();
  while (Date.now() - started < timeoutMs) {
    if (!isPidRunning(pid)) return true;
    await new Promise((resolve) => setTimeout(resolve, 300));
  }
  return !isPidRunning(pid);
}

async function runCommand(
  command: string,
  args: string[],
  label: string,
  options: RunCommandOptions = {},
): Promise<void> {
  await new Promise<void>((resolve, reject) => {
    const child = spawn(command, args, {
      cwd: options.cwd,
      env: options.env,
      stdio: options.stdio ?? 'inherit',
    });

    child.on('error', (err) => {
      reject(new Error(`${label} failed to start: ${err.message}`));
    });

    child.on('close', (code, signal) => {
      if (code === 0) {
        resolve();
        return;
      }
      if (signal) {
        reject(new Error(`${label} terminated by signal ${signal}`));
        return;
      }
      reject(new Error(`${label} failed with exit code ${code ?? 'unknown'}`));
    });
  });
}

function resolvePythonExecutable(explicit?: string): string {
  const candidates = explicit
    ? [explicit]
    : (platform() === 'win32' ? ['python', 'py'] : ['python3', 'python']);

  for (const candidate of candidates) {
    const probe = spawnSync(candidate, ['--version'], { encoding: 'utf-8' });
    if (probe.status === 0) return candidate;
  }

  throw new Error(
    explicit
      ? `Python executable not found: ${explicit}`
      : 'Python 3 is required but was not found. Install Python 3.10+ first.',
  );
}

async function waitForHealth(host: string, port: number, timeoutMs: number): Promise<boolean> {
  const start = Date.now();
  const url = `http://${host}:${port}/health`;

  while (Date.now() - start < timeoutMs) {
    try {
      const ctl = new AbortController();
      const timeout = setTimeout(() => ctl.abort(), 3000);
      const res = await fetch(url, { signal: ctl.signal });
      clearTimeout(timeout);
      if (res.ok) return true;
    } catch {
      // retry
    }
    await new Promise((resolve) => setTimeout(resolve, 1500));
  }

  return false;
}

function resolveRuntimeBackend(profile: ModelProfile, explicit?: string): RuntimeBackend {
  const option = (explicit ?? '').trim().toLowerCase();
  if (option) {
    if (option === 'vllm') return 'vllm';
    if (option === 'transformers' || option === 'functiongemma') return 'transformers';
    throw new Error(`Unsupported backend: ${explicit}. Use "transformers" or "vllm".`);
  }

  // FunctionGemma-family models are best served by the official transformers flow.
  if (profile.baseModel.toLowerCase().includes('functiongemma')) {
    return 'transformers';
  }
  return 'vllm';
}

async function installDependencies(paths: LocalModelPaths, backend: RuntimeBackend): Promise<void> {
  const packages = backend === 'vllm' ? VLLM_PACKAGES : TRANSFORMERS_PACKAGES;
  const label = backend === 'vllm' ? 'vLLM' : 'transformers';
  info(`Installing ${label} runtime dependencies (this may take a while on first run)…`);
  await runCommand(paths.venvPip, ['install', '--upgrade', 'pip'], 'pip upgrade');
  await runCommand(paths.venvPip, ['install', '--upgrade', ...packages], `${label} dependency install`);
}

async function ensureDownloadDependencies(paths: LocalModelPaths): Promise<void> {
  await runCommand(paths.venvPip, ['install', '--upgrade', 'pip'], 'pip upgrade');
  const probe = spawnSync(paths.venvPython, ['-c', 'import huggingface_hub'], { stdio: 'ignore' });
  if (probe.status === 0) return;
  info('Installing model download dependency (huggingface_hub)…');
  await runCommand(paths.venvPip, ['install', '--upgrade', 'huggingface_hub>=0.24.0'], 'download dependency install');
}

function requiredModelFiles(paths: LocalModelPaths, profile: ModelProfile): string[] {
  const baseDir = getModelBaseDir(paths, profile);
  return profile.requiredFiles.map((file) => join(baseDir, file));
}

function getMissingShardFiles(paths: LocalModelPaths, profile: ModelProfile): string[] {
  if (!profile.shardIndexFile) return [];

  const baseDir = getModelBaseDir(paths, profile);
  const indexPath = join(baseDir, profile.shardIndexFile);
  if (!existsSync(indexPath)) return [];

  try {
    const raw = readFileSync(indexPath, 'utf-8');
    const parsed = JSON.parse(raw) as { weight_map?: Record<string, string> };
    const map = parsed.weight_map ?? {};
    const shardFiles = Array.from(new Set(Object.values(map)));
    return shardFiles
      .map((file) => join(baseDir, file))
      .filter((filePath) => !existsSync(filePath));
  } catch {
    return [];
  }
}

function getMissingModelFiles(paths: LocalModelPaths, profile: ModelProfile): string[] {
  const missing = [
    ...requiredModelFiles(paths, profile).filter((file) => !existsSync(file)),
    ...getMissingShardFiles(paths, profile),
  ];
  return Array.from(new Set(missing));
}

async function downloadModel(paths: LocalModelPaths, profile: ModelProfile, forceDownload: boolean): Promise<void> {
  info(`Pulling model snapshot ${profile.hfId} from Hugging Face…`);
  const code = [
    'import sys',
    'import os',
    'import json',
    'os.environ.setdefault("HF_HUB_DISABLE_XET", "1")',
    'from huggingface_hub import snapshot_download',
    'repo_id = sys.argv[1]',
    'local_dir = sys.argv[2]',
    'force_download = sys.argv[3] == "1"',
    'allow_patterns = json.loads(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4] else None',
    'token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN")',
    'kwargs = {"repo_id": repo_id, "local_dir": local_dir, "resume_download": True, "force_download": force_download, "max_workers": 1}',
    'if allow_patterns: kwargs["allow_patterns"] = allow_patterns',
    'if token: kwargs["token"] = token',
    'snapshot_download(',
    '  **kwargs,',
    ')',
    'print(local_dir)',
  ].join('\n');

  ensureDir(paths.modelDir);
  const maxAttempts = 5;
  for (let attempt = 1; attempt <= maxAttempts; attempt += 1) {
    try {
      await runCommand(
        paths.venvPython,
        ['-c', code, profile.hfId, paths.modelDir, forceDownload ? '1' : '0', JSON.stringify(profile.allowPatterns ?? [])],
        'model download',
      );
      return;
    } catch (err) {
      if (attempt >= maxAttempts) throw err;
      const reason = err instanceof Error ? err.message : String(err);
      warn(`Model download attempt ${attempt}/${maxAttempts} failed: ${reason}`);
      info('Retrying with resume support…');
      await new Promise((resolve) => setTimeout(resolve, 1500));
    }
  }
}

function writeServerScript(paths: LocalModelPaths): void {
  writeFileSync(paths.serverScript, LOCAL_SERVER_SCRIPT, { encoding: 'utf-8', mode: 0o755 });
}

function transformersServerArgs(serverScript: string, modelPath: string, host: string, port: number): string[] {
  return [
    serverScript,
    '--model-path',
    modelPath,
    '--host',
    host,
    '--port',
    String(port),
  ];
}

function vllmServerArgs(modelPath: string, host: string, port: number, servedModelName: string): string[] {
  return [
    '-m',
    'vllm.entrypoints.openai.api_server',
    '--model',
    modelPath,
    '--host',
    host,
    '--port',
    String(port),
    '--served-model-name',
    servedModelName,
    '--trust-remote-code',
  ];
}

function serverLaunchArgs(
  paths: LocalModelPaths,
  backend: RuntimeBackend,
  modelPath: string,
  host: string,
  port: number,
  servedModelName: string,
): string[] {
  if (backend === 'transformers') {
    return transformersServerArgs(paths.serverScript, modelPath, host, port);
  }
  return vllmServerArgs(modelPath, host, port, servedModelName);
}

async function runForegroundServer(
  paths: LocalModelPaths,
  pythonPath: string,
  backend: RuntimeBackend,
  modelPath: string,
  host: string,
  port: number,
  servedModelName: string,
): Promise<void> {
  const args = serverLaunchArgs(paths, backend, modelPath, host, port, servedModelName);
  await new Promise<void>((resolve, reject) => {
    const child = spawn(pythonPath, args, {
      stdio: 'inherit',
      env: { ...process.env, PYTHONUNBUFFERED: '1' },
    });

    child.on('error', (err) => {
      reject(new Error(`Failed to launch local server: ${err.message}`));
    });

    child.on('close', (code, signal) => {
      if (code === 0 || code === 130 || signal === 'SIGINT' || signal === 'SIGTERM') {
        resolve();
        return;
      }
      reject(new Error(`Local server exited unexpectedly (code: ${code ?? 'unknown'})`));
    });
  });
}

async function startDetachedServer(
  paths: LocalModelPaths,
  profile: ModelProfile,
  backend: RuntimeBackend,
  host: string,
  port: number,
): Promise<LocalModelState> {
  const modelPath = getModelBaseDir(paths, profile);
  const args = serverLaunchArgs(paths, backend, modelPath, host, port, profile.hfId);
  const logFd = openSync(paths.logFile, 'a');
  try {
    const child = spawn(paths.venvPython, args, {
      detached: true,
      stdio: ['ignore', logFd, logFd],
      env: { ...process.env, PYTHONUNBUFFERED: '1' },
    });
    child.unref();

    if (!child.pid) {
      throw new Error('Failed to start local server process.');
    }

    const healthy = await waitForHealth(host, port, STARTUP_TIMEOUT_MS);
    if (!healthy) {
      if (isPidRunning(child.pid)) {
        process.kill(child.pid, 'SIGTERM');
      }
      const logs = tailLog(paths.logFile);
      const details = logs ? `\n\nLast logs:\n${logs}` : '';
      throw new Error(`Local model server did not become healthy in time.${details}`);
    }

    return {
      pid: child.pid,
      host,
      port,
      modelId: profile.hfId,
      modelPath,
      backend,
      logFile: paths.logFile,
      startedAt: new Date().toISOString(),
    };
  } finally {
    closeSync(logFd);
  }
}

export const localModelCommand = new Command('local-model')
  .alias('model')
  .description('Pull and manage local DMind model assets and inference server');

localModelCommand
  .command('deploy')
  .description('Pull selected model and deploy local inference server (auto backend: FunctionGemma/transformers or vLLM)')
  .argument('[model]', 'Model name or Hugging Face model ID (e.g. DMind-3-nano)')
  .option('--model-id <id>', 'Hugging Face model ID (overrides [model])')
  .option('--backend <backend>', 'Runtime backend: transformers | vllm (default: auto)')
  .option('--host <host>', 'Host for local server', DEFAULT_HOST)
  .option('--port <port>', 'Port for local server', String(DEFAULT_PORT))
  .option('--python <path>', 'Python executable path (default: python3)')
  .option('--restart', 'Stop existing local model server before deploying')
  .option('--foreground', 'Run server in foreground instead of detached mode')
  .option('--force-download', 'Force re-download of model snapshot')
  .action(wrapAction(async (modelInput: string | undefined, opts: DeployOptions) => {
    const profile = resolveModelProfile(modelInput, opts.modelId);
    const backend = resolveRuntimeBackend(profile, opts.backend);
    const modelId = profile.hfId;
    const host = opts.host ?? DEFAULT_HOST;
    const port = parsePort(opts.port ?? String(DEFAULT_PORT));
    const forceDownload = opts.forceDownload === true;

    const paths = getLocalModelPaths(modelId);
    ensureDir(paths.rootDir);
    ensureDir(paths.modelsDir);

    const existing = readState(paths.stateFile);
    if (existing?.pid && isPidRunning(existing.pid)) {
      if (opts.restart) {
        warn(`Stopping existing local model server (pid ${existing.pid})…`);
        process.kill(existing.pid, 'SIGTERM');
        const stopped = await waitForPidExit(existing.pid);
        if (!stopped) {
          throw new Error(`Failed to stop existing local model process ${existing.pid}.`);
        }
      } else {
        success(`Local model server is already running at http://${existing.host}:${existing.port}`);
        const existingBackend = existing.backend ?? 'legacy';
        console.log(`  PID: ${chalk.dim(String(existing.pid))}`);
        console.log(`  Backend: ${chalk.dim(existingBackend)}`);
        console.log(`  Model: ${chalk.dim(existing.modelId)}`);
        console.log(`  Log: ${chalk.dim(existing.logFile)}`);
        console.log(`  Endpoint: ${chalk.cyan(`http://${existing.host}:${existing.port}/v1/chat/completions`)}`);
        return;
      }
    }

    const python = resolvePythonExecutable(opts.python);
    info(`Using Python executable: ${chalk.cyan(python)}`);

    if (!existsSync(paths.venvPython)) {
      info('Creating dedicated runtime virtual environment…');
      await runCommand(python, ['-m', 'venv', paths.venvDir], 'venv creation');
    } else {
      info(`Using existing virtual environment: ${chalk.dim(paths.venvDir)}`);
    }

    await installDependencies(paths, backend);

    const missingFiles = getMissingModelFiles(paths, profile);
    if (missingFiles.length === 0 && !forceDownload) {
      info('Model files already present. Skipping download.');
    } else {
      if (forceDownload) {
        warn('Force-download enabled. Re-downloading model snapshot.');
      } else {
        info('Model files are incomplete. Downloading required artifacts.');
      }
      await downloadModel(paths, profile, forceDownload);
    }

    const missingAfterDownload = getMissingModelFiles(paths, profile);
    if (missingAfterDownload.length > 0) {
      throw new Error(`Model download incomplete. Missing files:\n${missingAfterDownload.join('\n')}`);
    }

    const modelPath = getModelBaseDir(paths, profile);
    if (backend === 'transformers') {
      writeServerScript(paths);
    }

    if (opts.foreground) {
      clearState(paths.stateFile);
      const runtimeLabel = backend === 'vllm' ? 'vLLM' : 'transformers';
      info(`Starting ${runtimeLabel} server in foreground at http://${host}:${port} …`);
      info('Press Ctrl+C to stop.');
      await runForegroundServer(paths, paths.venvPython, backend, modelPath, host, port, profile.hfId);
      return;
    }

    const state = await startDetachedServer(paths, profile, backend, host, port);
    writeState(paths.stateFile, state);

    const runtimeLabel = backend === 'vllm' ? 'vLLM' : 'transformers';
    success(`Local model deployed with ${runtimeLabel} and running at http://${host}:${port}`);
    console.log(`  Backend: ${chalk.dim(runtimeLabel)}`);
    console.log(`  Model: ${chalk.dim(profile.name)}`);
    console.log(`  Model ID: ${chalk.dim(modelId)}`);
    console.log(`  Model Path: ${chalk.dim(modelPath)}`);
    console.log(`  Base Model: ${chalk.dim(profile.baseModel)}`);
    console.log(`  Health: ${chalk.cyan(`http://${host}:${port}/health`)}`);
    console.log(`  OpenAI API: ${chalk.cyan(`http://${host}:${port}/v1/chat/completions`)}`);
    if (backend === 'transformers') {
      console.log(`  Raw function API: ${chalk.cyan(`http://${host}:${port}/v1/function-call`)}`);
    } else {
      console.log(`  Models API: ${chalk.cyan(`http://${host}:${port}/v1/models`)}`);
    }
    console.log(`  Log file: ${chalk.dim(paths.logFile)}`);
  }));

localModelCommand
  .command('pull')
  .description('One-command pull for DMind model weights (DMind-3-nano / mini / DMind-3)')
  .argument('<model>', 'Model name or Hugging Face model ID')
  .option('--model-id <id>', 'Hugging Face model ID (overrides [model])')
  .option('--python <path>', 'Python executable path (default: python3)')
  .option('--force-download', 'Force re-download of model snapshot')
  .action(wrapAction(async (modelInput: string, opts: PullOptions) => {
    const profile = resolveModelProfile(modelInput, opts.modelId);
    const forceDownload = opts.forceDownload === true;
    const paths = getLocalModelPaths(profile.hfId);

    ensureDir(paths.rootDir);
    ensureDir(paths.modelsDir);

    const python = resolvePythonExecutable(opts.python);
    info(`Using Python executable: ${chalk.cyan(python)}`);

    if (!existsSync(paths.venvPython)) {
      info('Creating dedicated runtime virtual environment…');
      await runCommand(python, ['-m', 'venv', paths.venvDir], 'venv creation');
    } else {
      info(`Using existing virtual environment: ${chalk.dim(paths.venvDir)}`);
    }

    await ensureDownloadDependencies(paths);

    const missingFiles = getMissingModelFiles(paths, profile);
    if (missingFiles.length === 0 && !forceDownload) {
      success(`Model already pulled: ${profile.name}`);
    } else {
      if (forceDownload) {
        warn('Force-download enabled. Re-downloading model snapshot.');
      } else {
        info('Model files are incomplete. Downloading required artifacts.');
      }
      await downloadModel(paths, profile, forceDownload);
    }

    const missingAfterDownload = getMissingModelFiles(paths, profile);
    if (missingAfterDownload.length > 0) {
      throw new Error(`Model pull incomplete. Missing files:\n${missingAfterDownload.join('\n')}`);
    }

    success(`Model pull completed: ${profile.name}`);
    console.log(`  Model ID: ${chalk.dim(profile.hfId)}`);
    console.log(`  Base Model: ${chalk.dim(profile.baseModel)}`);
    console.log(`  Local Path: ${chalk.dim(paths.modelDir)}`);
  }));

localModelCommand
  .command('status')
  .description('Check status of local model server')
  .action(wrapAction(async () => {
    const paths = getLocalModelPaths();
    const state = readState(paths.stateFile);
    if (!state) {
      info('No local model deployment found.');
      console.log(chalk.dim('Run `minara model deploy DMind-3-nano` to pull and deploy (auto backend).'));
      return;
    }

    const running = isPidRunning(state.pid);
    if (!running) {
      warn('Local model server is not running.');
      console.log(`  Last known PID: ${chalk.dim(String(state.pid))}`);
      console.log(`  Log file: ${chalk.dim(state.logFile)}`);
      return;
    }

    const healthy = await waitForHealth(state.host, state.port, 3000);
    success(`Local model server is running at http://${state.host}:${state.port}`);
    const backend = state.backend ?? 'legacy';
    console.log(`  PID: ${chalk.dim(String(state.pid))}`);
    console.log(`  Backend: ${chalk.dim(backend)}`);
    console.log(`  Model: ${chalk.dim(state.modelId)}`);
    console.log(`  Started: ${chalk.dim(state.startedAt)}`);
    console.log(`  Health: ${healthy ? chalk.green('ok') : chalk.yellow('responding slowly')}`);
    console.log(`  Log file: ${chalk.dim(state.logFile)}`);
  }));

localModelCommand
  .command('stop')
  .description('Stop local model server')
  .action(wrapAction(async () => {
    const paths = getLocalModelPaths();
    const state = readState(paths.stateFile);
    if (!state) {
      info('No local model server state found.');
      return;
    }

    if (!isPidRunning(state.pid)) {
      warn('Local model process is already stopped.');
      clearState(paths.stateFile);
      return;
    }

    process.kill(state.pid, 'SIGTERM');
    const stopped = await waitForPidExit(state.pid);
    if (!stopped) {
      throw new Error(`Failed to stop local model server (pid ${state.pid}).`);
    }
    clearState(paths.stateFile);
    success(`Stopped local model server (pid ${state.pid}).`);
  }));
