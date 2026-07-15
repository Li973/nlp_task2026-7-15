from __future__ import annotations

import argparse
import json
import re
import sys
import numpy as np
import torch
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

from common.io_utils import append_jsonl, read_json, read_text, read_yaml, write_json, write_text
from common.logging_utils import now_iso
from common.path_utils import resolve_cli_path, resolve_from_file

_MODEL_CACHE: dict[tuple, Tuple[Any, Any]] = {}


def _load_local_llm_bundle(model_path: str, tokenizer_path: str) -> Tuple[Any, Any]:
    cache_key = (str(model_path), str(tokenizer_path), "local_true", "trust_true", "float16")
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    print(f"[B5] Loading independent local LLM: {model_path}...", flush=True)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_path, local_files_only=True, trust_remote_code=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        trust_remote_code=True,
        torch_dtype=torch.float16,
        device_map="auto"
    )
    model.eval()
    _MODEL_CACHE[cache_key] = (tokenizer, model)
    print("[B5] Local LLM loaded successfully.", flush=True)
    return tokenizer, model


class LocalLLMEngine:
    def __init__(self, model_path: str, tokenizer_path: str):
        self.tokenizer, self.model = _load_local_llm_bundle(model_path, tokenizer_path)

    def generate(self, prompt: str, max_new_tokens: int = 1024) -> str:
        messages = [{"role": "user", "content": prompt}]
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False,
                temperature=1.0, pad_token_id=self.tokenizer.eos_token_id
            )
        new_tokens = outputs[0][inputs.input_ids.shape[-1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    def get_embeddings(self, texts: List[str]) -> List[List[float]]:
        """批量获取归一化嵌入向量"""
        if not texts:
            return []
        inputs = self.tokenizer(
            texts, return_tensors="pt", padding=True,
            truncation=True, max_length=512
        ).to(self.model.device)
        with torch.no_grad():
            outputs = self.model(**inputs, output_hidden_states=True)
        last_hidden = outputs.hidden_states[-1]
        mask = inputs['attention_mask'].unsqueeze(-1).expand(last_hidden.size()).float()
        sum_emb = torch.sum(last_hidden * mask, 1)
        sum_mask = torch.clamp(mask.sum(1), min=1e-9)
        mean_emb = sum_emb / sum_mask
        norm = torch.norm(mean_emb, dim=1, keepdim=True)
        normalized = (mean_emb / norm).cpu().tolist()
        torch.cuda.empty_cache()
        return normalized


def _get_llm_engine(paths: dict) -> LocalLLMEngine:
    model_path = paths.get("llm_model_path")
    tokenizer_path = paths.get("llm_tokenizer_path", model_path)
    if not model_path or not Path(model_path).exists():
        raise FileNotFoundError(f"Local LLM path not found: {model_path}. Check memory.yaml")
    return LocalLLMEngine(model_path, tokenizer_path)


class MemoryStore:
    def __init__(self, paths: dict):
        self.paths = paths
        self.index_path = paths["index"]
        self.index = read_json(self.index_path) if self.index_path.exists() else {}

    def _save_index(self):
        write_json(self.index, self.index_path)

    def _ensure_embeddings(self, memory_ids: List[str], batch_size: int = 8):
        missing = [mid for mid in memory_ids if mid in self.index and not self.index[mid].get("embedding")]
        if not missing:
            return
        engine = _get_llm_engine(self.paths)
        for i in range(0, len(missing), batch_size):
            batch = missing[i:i + batch_size]
            texts = []
            for mid in batch:
                meta = self.index[mid]
                text = meta.get("summary", "") or meta.get("title", "")
                if not text:
                    doc_path = (self.paths["root"] / meta["path"]).resolve()
                    if doc_path.exists():
                        text = read_text(doc_path)[:500]
                texts.append(text)
            embeddings = engine.get_embeddings(texts)
            for mid, emb in zip(batch, embeddings):
                self.index[mid]["embedding"] = emb
            self._save_index()
            torch.cuda.empty_cache()

    # ---------- 向量检索 ----------
    def search_vector(self, query_vec: List[float], top_k: int = 5, exclude_ids: Optional[set] = None) -> List[str]:
        valid = [(mid, self.index[mid]["embedding"]) for mid in self.index
                 if self.index[mid].get("embedding")]
        if not valid:
            return []
        ids, vecs = zip(*valid)
        matrix = np.array(vecs, dtype=np.float32)
        if exclude_ids:
            keep = [i for i, mid in enumerate(ids) if mid not in exclude_ids]
            if not keep:
                return []
            ids = [ids[i] for i in keep]
            matrix = matrix[keep]
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        matrix_norm = matrix / np.where(norms == 0, 1, norms)
        q = np.array(query_vec, dtype=np.float32)
        q_norm = np.linalg.norm(q)
        if q_norm > 0:
            q = q / q_norm
        sims = np.dot(matrix_norm, q)
        top_indices = np.argsort(sims)[-top_k:][::-1]
        return [ids[idx] for idx in top_indices]

    # ---------- 图扩展----------
    def search_graph_by_vector(self, seed_id: str, k_hops: int, top_k_expand: int = 10, max_neighbors: int = 2) -> List[str]:
        """从种子节点开始，每跳用向量相似度找 top_k_expand 个候选，取前 max_neighbors 个作为邻居"""
        if seed_id not in self.index:
            return []
        visited = {seed_id}
        queue = [(seed_id, 0)]

        while queue:
            node, depth = queue.pop(0)
            if depth >= k_hops:
                continue
            # 获取当前节点嵌入
            node_emb = self.index[node].get("embedding")
            if not node_emb:
                continue
            # 向量检索候选邻居（排除已访问）
            candidates = self.search_vector(node_emb, top_k=top_k_expand, exclude_ids=visited)
            if not candidates:
                continue
            # 只取前 max_neighbors 个
            neighbors = candidates[:max_neighbors]
            for nb in neighbors:
                if nb not in visited and nb in self.index:
                    visited.add(nb)
                    queue.append((nb, depth + 1))
        return list(visited)


def _memory_paths(config_path: str | Path) -> dict:
    path = Path(config_path).resolve()
    config = read_yaml(path)
    if not isinstance(config, dict) or not isinstance(config.get("memory"), dict):
        raise ValueError("memory.yaml must define a memory object")
    memory = config["memory"]
    required = ["root_dir", "global_memory_dir", "conversation_memory_dir", "index_path", "max_memory_chars"]
    missing = [name for name in required if name not in memory]
    if missing:
        raise ValueError(f"memory.yaml missing: {', '.join(missing)}")
    root = resolve_from_file(memory["root_dir"], path)
    max_chars = memory["max_memory_chars"]
    if not isinstance(max_chars, int) or isinstance(max_chars, bool) or max_chars <= 0:
        raise ValueError("max_memory_chars must be a positive integer")
    return {
        "root": root,
        "global": root / memory["global_memory_dir"],
        "conversations": root / memory["conversation_memory_dir"],
        "index": root / memory["index_path"],
        "max_chars": max_chars,
        "llm_model_path": memory.get("llm_model_path"),
        "llm_tokenizer_path": memory.get("llm_tokenizer_path"),
    }


def _safe_conversation_id(conversation_id: str) -> str:
    if not isinstance(conversation_id, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", conversation_id):
        raise ValueError("conversation_id may only contain letters, numbers, dot, underscore, and hyphen")
    return conversation_id


def load_memory(
        config_path: str,
        selected_memory_ids: list[str] | None = None,
        use_global_memory: bool = False,
        query: str | None = None,
        retrieval_mode: str = "id",
        top_k: int = 5,
        k_hops: int = 1,
        graph_type: str = "llm",  
        outdir: str | None = None,
) -> dict:
    if selected_memory_ids is None:
        selected_memory_ids = []
    if not isinstance(selected_memory_ids, list) or not all(isinstance(item, str) for item in selected_memory_ids):
        raise ValueError("selected_memory_ids must be a list of strings")

    paths = _memory_paths(config_path)
    store = MemoryStore(paths)

    # ---------- 获取目标 ID 列表 ----------
    if retrieval_mode == "id":
        ordered_ids = []
        if use_global_memory:
            ordered_ids.extend(sorted(key for key, item in store.index.items() if item.get("memory_type") == "global"))
        ordered_ids.extend(selected_memory_ids)
        ordered_ids = list(dict.fromkeys(ordered_ids))
    elif retrieval_mode == "vector":
        if not query:
            raise ValueError("Vector retrieval requires --query")
        store._ensure_embeddings(list(store.index.keys()))
        q_vec = _get_llm_engine(paths).get_embeddings([query])[0]
        ordered_ids = store.search_vector(q_vec, top_k=top_k)
    else:  # graph
        if not query:
            raise ValueError("Graph retrieval requires --query")
        store._ensure_embeddings(list(store.index.keys()))
        q_vec = _get_llm_engine(paths).get_embeddings([query])[0]
        seeds = store.search_vector(q_vec, top_k=1)
        if seeds:
            ordered_ids = store.search_graph_by_vector(seeds[0], k_hops=k_hops, top_k_expand=10, max_neighbors=2)
        else:
            ordered_ids = []

    docs = []
    errors = []
    remaining = int(paths["max_chars"])
    any_truncated = False

    for memory_id in ordered_ids:
        meta = store.index.get(memory_id)
        if not isinstance(meta, dict):
            errors.append({"memory_id": memory_id, "type": "MemoryNotFound", "message": "memory_id does not exist"})
            continue
        relative_path = meta.get("path")
        if not isinstance(relative_path, str):
            errors.append({"memory_id": memory_id, "type": "InvalidMetadata", "message": "memory path is missing"})
            continue
        document_path = (paths["root"] / relative_path).resolve()
        try:
            document_path.relative_to(paths["root"].resolve())
        except ValueError:
            errors.append({"memory_id": memory_id, "type": "InvalidPath", "message": "memory path escapes root"})
            continue
        if not document_path.is_file():
            errors.append({"memory_id": memory_id, "type": "FileNotFoundError", "message": f"memory file not found: {relative_path}"})
            continue

        original = read_text(document_path)
        included = original[:remaining] if remaining > 0 else ""
        truncated = len(included) < len(original)
        any_truncated = any_truncated or truncated
        if included:
            docs.append({
                "memory_id": memory_id,
                "memory_type": meta.get("memory_type"),
                "title": meta.get("title", memory_id),
                "path": relative_path,
                "content": included,
                "original_chars": len(original),
                "included_chars": len(included),
                "truncated": truncated,
            })
            remaining -= len(included)

    if errors and docs:
        status = "partial"
    elif errors:
        status = "error"
    else:
        status = "success"

    result = {
        "status": status,
        "query": query,
        "retrieval_mode": retrieval_mode,
        "selected_memory_docs": docs,
        "max_memory_chars": paths["max_chars"],
        "total_chars": sum(item["included_chars"] for item in docs),
        "truncated": any_truncated,
        "errors": errors,
    }
    if outdir:
        output_dir = Path(outdir)
        write_json(result, output_dir / "selected_memory.json")
        append_jsonl(
            {
                "timestamp": now_iso(),
                "operation": "load",
                "status": status,
                "retrieval_mode": retrieval_mode,
                "selected_ids": [item["memory_id"] for item in docs],
                "errors": errors,
            },
            output_dir / "memory_log.jsonl",
        )
    return result


def save_memory(
        config_path: str,
        conversation_id: str,
        save_type: str,
        messages_path: str,
        trace_path: str,
        answer_path: str,
        outdir: str | None = None,
) -> dict:
    conversation_id = _safe_conversation_id(conversation_id)
    if save_type not in {"conversation", "global"}:
        raise ValueError("save_type must be conversation or global")

    paths = _memory_paths(config_path)
    messages = read_json(messages_path)
    trace = read_json(trace_path)
    answer = read_text(answer_path).strip()
    if not isinstance(messages, list) or not isinstance(trace, dict):
        raise ValueError("messages must be an array and trace must be an object")

    now = now_iso()
    memory_id = f"mem_{save_type}_{conversation_id}"
    target_dir = paths["conversations"] if save_type == "conversation" else paths["global"]
    relative_dir = "conversations" if save_type == "conversation" else "global"
    target_path = Path(target_dir) / f"{conversation_id}.md"
    relative_path = f"{relative_dir}/{conversation_id}.md"
    title = f"{save_type.title()} {conversation_id}"
    summary = answer[:200]

    markdown = (
        f"# {title}\n\n"
        f"- memory_id: `{memory_id}`\n"
        f"- conversation_id: `{conversation_id}`\n"
        f"- created_or_updated_at: `{now}`\n\n"
        "## Final Answer\n\n"
        f"{answer}\n\n"
        "## Messages\n\n```json\n"
        f"{json.dumps(messages, ensure_ascii=False, indent=2)}\n```\n\n"
        "## Trace\n\n```json\n"
        f"{json.dumps(trace, ensure_ascii=False, indent=2)}\n```\n"
    )
    write_text(markdown, target_path)

    index = read_json(paths["index"]) if paths["index"].exists() else {}
    existing = index.get(memory_id, {})
    created_at = existing.get("created_at", now)
    index[memory_id] = {
        "memory_id": memory_id,
        "memory_type": save_type,
        "title": title,
        "summary": summary,
        "path": relative_path,
        "conversation_id": conversation_id,
        "created_at": created_at,
        "updated_at": now,
    }
    write_json(index, paths["index"])

    result = {
        "status": "success",
        "memory_id": memory_id,
        "memory_type": save_type,
        "conversation_id": conversation_id,
        "title": title,
        "summary": summary,
        "path": relative_path,
        "index_path": Path(paths["index"]).name,
        "created_at": created_at,
        "updated_at": now,
        "source_paths": {
            "messages": str(messages_path),
            "trace": str(trace_path),
            "answer": str(answer_path),
        },
    }
    if outdir:
        output_dir = Path(outdir)
        write_json(result, output_dir / "saved_memory.json")
        append_jsonl(
            {"timestamp": now, "operation": "save", "status": "success", "memory_id": memory_id},
            output_dir / "memory_log.jsonl",
        )
    return result


# 自检功能保留（可选）
def self_check_memory(config_path: str, memory_id: str, outdir: str) -> dict:
    paths = _memory_paths(config_path)
    store = MemoryStore(paths)
    meta = store.index.get(memory_id)
    if not meta:
        return {"status": "error", "message": "Not found"}
    content = read_text((paths["root"] / meta["path"]).resolve())
    prompt = (
        "评估以下记忆的质量(准确性、完整性、相关性)，输出0-100的置信度和理由。\n"
        "格式：\n置信度: <分数>\n理由: <理由>\n\n"
        f"内容：\n{content}"
    )
    llm_output = _get_llm_engine(paths).generate(prompt, max_new_tokens=512)
    confidence = 0
    for line in llm_output.split('\n'):
        if '置信度' in line or 'confidence' in line.lower():
            nums = re.findall(r'\d+', line)
            if nums:
                confidence = int(nums[0])
                break
    result = {"status": "success", "memory_id": memory_id, "confidence": confidence, "llm_reasoning": llm_output}
    if outdir:
        write_json(result, Path(outdir) / "self_check_result.json")
    return result


def parse_bool(value: str) -> bool:
    lowered = value.lower()
    if lowered in {"true", "1", "yes"}: return True
    if lowered in {"false", "0", "no"}: return False
    raise argparse.ArgumentTypeError("expected true or false")


def build_parser():
    parser = argparse.ArgumentParser(description="B5 Memory: Pure Vector Graph Retrieval (Ultra-fast)")
    parser.add_argument("--config", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--select_memory_ids", nargs="*", default=[])
    parser.add_argument("--use_global_memory", type=parse_bool, default=False)
    parser.add_argument("--query", type=str, default="")
    parser.add_argument("--save_type", choices=["conversation", "global"])
    parser.add_argument("--save_input_path")
    parser.add_argument("--retrieval_mode", choices=["id", "vector", "graph"], default="id")
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--k_hops", type=int, default=1)
    parser.add_argument("--graph_type", choices=["llm"], default="llm")  # 保留参数，无实际影响
    parser.add_argument("--self_check_id")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        config_path = resolve_cli_path(args.config)
        outdir = resolve_cli_path(args.outdir)
        if args.self_check_id:
            self_check_memory(str(config_path), args.self_check_id, str(outdir))
            print(Path(outdir) / "self_check_result.json")
        elif args.save_type:
            if not args.save_input_path:
                raise ValueError("--save_input_path is required")
            input_path = resolve_cli_path(args.save_input_path)
            payload = read_json(input_path)
            if payload.get("save_type") != args.save_type:
                raise ValueError("CLI save_type must match memory_save_input.json")
            base = input_path.parent
            save_memory(
                str(config_path),
                payload["conversation_id"],
                args.save_type,
                str((base / payload["messages_path"]).resolve()),
                str((base / payload["trace_path"]).resolve()),
                str((base / payload["answer_path"]).resolve()),
                str(outdir),
            )
            print(Path(outdir) / "saved_memory.json")
        else:
            load_memory(
                str(config_path),
                args.select_memory_ids,
                args.use_global_memory,
                args.query,
                args.retrieval_mode,
                args.top_k,
                args.k_hops,
                args.graph_type,
                str(outdir),
            )
            print(Path(outdir) / "selected_memory.json")
        return 0
    except Exception as e:
        print(f"fatal: {type(e).__name__}: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

# python b5_memory.py --config ../configs/memory.yaml --select_memory_ids mem_conversation_conv_000 --use_global_memory true --query "Agent 系统如何调用工具？" --outdir ../outputs/B5_memory

#python b5_memory.py --config ../configs/memory.yaml --outdir ../outputs/B5_memory --retrieval_mode vector --query "用户上周讨论过的机器学习项目进展" --top_k 5

#python b5_memory.py --config ../configs/memory.yaml --outdir ../outputs/B5_memory --retrieval_mode graph --query "用户上次提到的部署问题" --top_k 5 --graph_type llm

#python b5_memory.py --config ../configs/memory.yaml --save_type conversation --save_input_path ../data/memory_inputs/memory_save_input.json --outdir ../outputs/B5_memory
