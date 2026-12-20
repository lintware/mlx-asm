import argparse
import hashlib
import http.client
import json
import math
import os
import platform
import re
import signal
import socket
import statistics
import subprocess
import sys
import time
import urllib.parse
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from dsh_watch_corpus import (
    DSH_SYSTEM_PROMPT,
    DSH_TOOLS,
    DSH_TOOL_SCHEMAS,
    TIER_DEFINITIONS,
    build_context_bundle,
    build_watch_project_files,
    mock_execute_tool,
)

FORBIDDEN_TAG_SUBSTRINGS = [
    "[THINK]",
    "[/THINK]",
    "[TOOL_CALLS]",
    "[ARGS]",
    "[CALL_ID]",
    "[TOOL_RESULTS]",
    "[/TOOL_RESULTS]",
    "[TOOL_CONTENT]",
]

CORRUPT_TOOL_NAME_PATTERNS = [
    "_arcall_",
    "type=",
    "\"unused\"",
    "{",
    "}",
    "\"",
    "[",
    "]",
]

DEFAULT_BASE_SYS_TOOLS_TOKENS = 1472
DEFAULT_CHARS_PER_TOKEN = 2.75


class HostLockDir:
    def __init__(self, lock_dir: Optional[str], poll_sec: float = 1.5, max_wait_sec: float = 900.0):
        self.lock_dir = lock_dir
        self.poll_sec = poll_sec
        self.max_wait_sec = max_wait_sec
        self.acquired = False

    def __enter__(self) -> "HostLockDir":
        if not self.lock_dir:
            return self
        t0 = time.monotonic()
        announced = False
        while True:
            try:
                os.mkdir(self.lock_dir)
                self.acquired = True
                return self
            except FileExistsError:
                if not announced:
                    print(f"[lock] waiting for {self.lock_dir} ...", file=sys.stderr, flush=True)
                    announced = True
                if time.monotonic() - t0 > self.max_wait_sec:
                    raise TimeoutError(f"Timed out waiting for lock dir {self.lock_dir}")
                time.sleep(self.poll_sec)

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.release()

    def release(self) -> None:
        if not self.acquired or not self.lock_dir:
            return
        try:
            os.rmdir(self.lock_dir)
        except OSError:
            pass
        self.acquired = False


def percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(rank))
    hi = min(len(ordered) - 1, lo + 1)
    frac = rank - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def safe_median(values: List[float]) -> float:
    return statistics.median(values) if values else 0.0


def run_cmd_capture(cmd: List[str], timeout_sec: float = 5.0) -> str:
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=timeout_sec,
            check=False,
        )
        return proc.stdout.decode("utf-8", errors="replace").strip()
    except Exception:
        return ""


def detect_external_clients(port: int) -> List[str]:
    out = run_cmd_capture(["lsof", "-nP", f"-iTCP:{port}", "-sTCP:ESTABLISHED"])
    external: List[str] = []
    if not out:
        return external
    for line in out.splitlines()[1:]:
        if "->" not in line:
            continue
        peer = line.split("->", 1)[1].split()[0]
        if peer.startswith("127.0.0.1:") or peer.startswith("[::1]:") or peer.startswith("localhost:"):
            continue
        external.append(line.strip())
    return external


def collect_machine_state(target_url: str) -> Dict[str, Any]:
    parsed = urllib.parse.urlparse(target_url)
    host = (parsed.hostname or "").lower()
    port = parsed.port or (443 if (parsed.scheme or "http") == "https" else 80)
    is_local = host in ("127.0.0.1", "localhost", "0.0.0.0", "::1")
    state: Dict[str, Any] = {
        "client_platform": platform.platform(),
        "client_machine": platform.machine(),
        "client_python": platform.python_version(),
        "target_url": target_url,
        "target_is_local": is_local,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if is_local:
        state["uptime"] = run_cmd_capture(["uptime"])
        if sys.platform == "darwin":
            state["hw_ncpu"] = run_cmd_capture(["sysctl", "-n", "hw.ncpu"])
            state["hw_memsize_bytes"] = run_cmd_capture(["sysctl", "-n", "hw.memsize"])
        else:
            state["hw_ncpu"] = str(os.cpu_count() or 0)
        ext_clients = detect_external_clients(port)
        state["external_clients"] = ext_clients
        state["external_client_detected"] = len(ext_clients) > 0
        ps_out = run_cmd_capture(["ps", "aux"])
        active_mlx: List[Dict[str, Any]] = []
        busy_non_target = 0
        target_port_str = f"--port {port}"
        mlx_bin_re = re.compile(r"(?:^|/)mlx-asm(?:\.[A-Za-z0-9_-]+)?(?:\s|$)")
        for line in ps_out.splitlines():
            cols = line.split(None, 10)
            if len(cols) < 11:
                continue
            cmd_text = cols[10].strip()
            argv0 = cmd_text.split(None, 1)[0] if cmd_text else ""
            if not mlx_bin_re.search(argv0):
                continue
            try:
                cpu_pct = float(cols[2])
            except ValueError:
                cpu_pct = 0.0
            is_target = target_port_str in cmd_text
            if not is_target and (cpu_pct > 5.0 or "--serve" not in cmd_text):
                busy_non_target += 1
            active_mlx.append({
                "pid": cols[1],
                "cpu_pct": cpu_pct,
                "rss_kb": cols[5],
                "is_target_server": is_target,
                "cmd": cmd_text[:180],
            })
        state["active_mlx_asm_processes"] = active_mlx
        state["gpu_contention_detected"] = busy_non_target > 0
        state["busy_other_mlx_count"] = busy_non_target
    else:
        state["external_clients"] = []
        state["external_client_detected"] = False
        state["gpu_contention_detected"] = False
        state["busy_other_mlx_count"] = 0
    return state


def http_get_text(base_url: str, path: str, timeout_sec: float = 15.0) -> Tuple[int, str]:
    parsed = urllib.parse.urlparse(base_url)
    scheme = parsed.scheme or "http"
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if scheme == "https" else 80)
    conn_cls = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(host, port, timeout=timeout_sec)
    try:
        conn.request("GET", path, headers={"Accept": "*/*", "Connection": "close"})
        resp = conn.getresponse()
        body = resp.read().decode("utf-8", errors="replace")
        return resp.status, body
    finally:
        conn.close()


def fetch_server_health(base_url: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    try:
        st, body = http_get_text(base_url, "/health")
        if st == 200:
            out["health"] = json.loads(body)
        else:
            out["health_status"] = st
    except Exception as exc:
        out["health_error"] = str(exc)
    try:
        st, body = http_get_text(base_url, "/v1/models")
        if st == 200:
            out["models"] = json.loads(body)
        else:
            out["models_status"] = st
    except Exception as exc:
        out["models_error"] = str(exc)
    return out


def fetch_server_metrics(base_url: str) -> Dict[str, float]:
    metrics: Dict[str, float] = {}
    try:
        st, body = http_get_text(base_url, "/metrics")
        if st != 200:
            return metrics
        for line in body.splitlines():
            parts = line.strip().split()
            if len(parts) == 2:
                try:
                    metrics[parts[0]] = float(parts[1])
                except ValueError:
                    pass
    except Exception:
        pass
    return metrics


def stream_chat_completion(
    base_url: str,
    payload: Dict[str, Any],
    timeout_sec: float,
    keep_alive: bool = False,
    conn_holder: Optional[List[Optional[http.client.HTTPConnection]]] = None,
) -> Dict[str, Any]:
    parsed = urllib.parse.urlparse(base_url)
    scheme = parsed.scheme or "http"
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if scheme == "https" else 80)
    endpoint = parsed.path.rstrip("/") + "/v1/chat/completions"
    body_bytes = json.dumps(payload, separators=(",", ":")).encode("utf-8")

    conn_cls = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
    reused_conn = keep_alive and conn_holder is not None and len(conn_holder) > 0 and conn_holder[0] is not None
    conn = conn_holder[0] if reused_conn and conn_holder is not None else conn_cls(host, port, timeout=timeout_sec)

    t_req_start = time.perf_counter()
    t_first_token: Optional[float] = None
    t_first_content: Optional[float] = None
    t_last_token: Optional[float] = None
    chunk_times: List[float] = []
    keepalive_count = 0
    sse_done = False
    json_errors: List[str] = []
    first_chunk_was_tool_only = False

    reasoning_parts: List[str] = []
    content_parts: List[str] = []
    tool_calls_by_idx: Dict[int, Dict[str, Any]] = {}
    finish_reason: Optional[str] = None
    usage: Dict[str, Any] = {}
    mlx_stats: Dict[str, Any] = {}
    http_status = 0
    should_close = not keep_alive

    try:
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "Connection": "keep-alive" if keep_alive else "close",
        }
        try:
            if conn.sock is None:
                conn.connect()
                if conn.sock is not None:
                    try:
                        conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    except OSError:
                        pass
            conn.request("POST", endpoint, body=body_bytes, headers=headers)
            resp = conn.getresponse()
        except (http.client.HTTPException, OSError):
            if not reused_conn:
                raise
            try:
                conn.close()
            except Exception:
                pass
            conn = conn_cls(host, port, timeout=timeout_sec)
            conn.connect()
            if conn.sock is not None:
                try:
                    conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                except OSError:
                    pass
            t_req_start = time.perf_counter()
            conn.request("POST", endpoint, body=body_bytes, headers=headers)
            resp = conn.getresponse()

        conn_hdr = (resp.getheader("Connection") or "").lower()
        if "close" in conn_hdr or resp.will_close:
            should_close = True
        http_status = resp.status
        if http_status != 200:
            err_body = resp.read().decode("utf-8", errors="replace")
            t_done = time.perf_counter()
            should_close = True
            return {
                "http_status": http_status,
                "error": f"HTTP {http_status}: {err_body[:400]}",
                "sse_done": False,
                "json_errors": [f"http_status_{http_status}"],
                "total_wall_ms": (t_done - t_req_start) * 1000.0,
                "ttft_ms": 0.0,
                "first_content_ms": 0.0,
                "decode_wall_ms": 0.0,
                "first_chunk_was_tool_only": False,
                "chunk_times": [],
                "keepalive_count": 0,
                "reasoning_content": "",
                "content": "",
                "tool_calls": [],
                "finish_reason": None,
                "usage": {},
                "mlx_asm_stats": {},
            }

        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            now = time.perf_counter()
            line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
            if not line:
                continue
            if line.startswith(":"):
                keepalive_count += 1
                continue
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                sse_done = True
                if keep_alive and not should_close:
                    try:
                        resp.read()
                    except Exception:
                        should_close = True
                break
            try:
                evt = json.loads(data_str)
            except json.JSONDecodeError as exc:
                json_errors.append(f"sse_json_decode: {exc}")
                continue

            if "usage" in evt and isinstance(evt["usage"], dict):
                usage = evt["usage"]
            if "mlx_asm_stats" in evt and isinstance(evt["mlx_asm_stats"], dict):
                mlx_stats = evt["mlx_asm_stats"]

            choices = evt.get("choices") or []
            if not choices:
                continue
            ch0 = choices[0]
            if ch0.get("finish_reason") is not None:
                finish_reason = ch0.get("finish_reason")
            delta = ch0.get("delta") or {}

            rc_piece = delta.get("reasoning_content")
            ct_piece = delta.get("content")
            tc_list = delta.get("tool_calls")

            got_rc = isinstance(rc_piece, str) and len(rc_piece) > 0
            got_ct = isinstance(ct_piece, str) and len(ct_piece) > 0
            got_tc = isinstance(tc_list, list) and len(tc_list) > 0

            if got_rc or got_ct or got_tc:
                if t_first_token is None:
                    t_first_token = now
                    if got_tc and not got_rc and not got_ct:
                        first_chunk_was_tool_only = True
                if (got_ct or got_tc) and t_first_content is None:
                    t_first_content = now
                t_last_token = now
                chunk_times.append(now)

            if got_rc:
                reasoning_parts.append(rc_piece)
            if got_ct:
                content_parts.append(ct_piece)
            if got_tc:
                for item in tc_list:
                    idx = int(item.get("index", len(tool_calls_by_idx)))
                    slot = tool_calls_by_idx.setdefault(
                        idx,
                        {
                            "id": "",
                            "type": "function",
                            "function": {"name": "", "arguments": ""},
                        },
                    )
                    if item.get("id"):
                        slot["id"] = str(item["id"])
                    if item.get("type"):
                        slot["type"] = str(item["type"])
                    fn = item.get("function") or {}
                    if fn.get("name"):
                        slot["function"]["name"] += str(fn["name"])
                    if fn.get("arguments"):
                        slot["function"]["arguments"] += str(fn["arguments"])
    finally:
        if should_close or not keep_alive or conn_holder is None:
            try:
                conn.close()
            except Exception:
                pass
            if conn_holder is not None:
                conn_holder[0] = None
        else:
            conn_holder[0] = conn

    t_done = time.perf_counter()
    ordered_tcs = [tool_calls_by_idx[k] for k in sorted(tool_calls_by_idx.keys())]
    t_end_decode = t_last_token if t_last_token is not None else t_done
    ttft_ms = ((t_first_token - t_req_start) * 1000.0) if t_first_token is not None else ((t_done - t_req_start) * 1000.0)
    first_content_ms = ((t_first_content - t_req_start) * 1000.0) if t_first_content is not None else ttft_ms
    decode_wall_ms = ((t_end_decode - t_first_token) * 1000.0) if (t_first_token is not None and t_end_decode >= t_first_token) else 0.0

    return {
        "http_status": http_status,
        "error": None,
        "sse_done": sse_done,
        "json_errors": json_errors,
        "total_wall_ms": (t_done - t_req_start) * 1000.0,
        "ttft_ms": ttft_ms,
        "first_content_ms": first_content_ms,
        "decode_wall_ms": decode_wall_ms,
        "first_chunk_was_tool_only": first_chunk_was_tool_only,
        "chunk_times": chunk_times,
        "keepalive_count": keepalive_count,
        "reasoning_content": "".join(reasoning_parts),
        "content": "".join(content_parts),
        "tool_calls": ordered_tcs,
        "finish_reason": finish_reason,
        "usage": usage,
        "mlx_asm_stats": mlx_stats,
    }


def check_json_type(value: Any, expected_type: str) -> bool:
    if expected_type == "string":
        return isinstance(value, str)
    if expected_type == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected_type == "boolean":
        return isinstance(value, bool)
    if expected_type == "array":
        return isinstance(value, list)
    if expected_type == "object":
        return isinstance(value, dict)
    return True


def validate_tool_calls(
    tool_calls: List[Dict[str, Any]],
    expected_tools: List[str],
    require_tool: bool,
) -> Tuple[bool, List[str], List[Tuple[str, Dict[str, Any], str]]]:
    errors: List[str] = []
    parsed_calls: List[Tuple[str, Dict[str, Any], str]] = []

    if require_tool and not tool_calls:
        errors.append(f"missing_required_tool_call(expected={expected_tools})")
        return False, errors, parsed_calls

    for i, tc in enumerate(tool_calls):
        tc_id = str(tc.get("id", "")).strip()
        tc_type = str(tc.get("type", "")).strip()
        fn = tc.get("function") or {}
        name = str(fn.get("name", ""))
        args_raw = fn.get("arguments", "")

        if not tc_id:
            errors.append(f"tc[{i}]:empty_id")
        if tc_type != "function":
            errors.append(f"tc[{i}]:bad_type({tc_type})")
        for bad in CORRUPT_TOOL_NAME_PATTERNS:
            if bad in name:
                errors.append(f"tc[{i}]:corrupt_tool_name_pattern({bad!r}) in {name!r}")
        for tag in FORBIDDEN_TAG_SUBSTRINGS:
            if tag in name or tag in str(args_raw):
                errors.append(f"tc[{i}]:tag_leak({tag})")
        if name not in DSH_TOOL_SCHEMAS:
            errors.append(f"tc[{i}]:unknown_tool({name!r})")
            continue

        parsed_args: Dict[str, Any] = {}
        if isinstance(args_raw, dict):
            parsed_args = args_raw
        elif isinstance(args_raw, str):
            try:
                obj = json.loads(args_raw)
                if not isinstance(obj, dict):
                    errors.append(f"tc[{i}]:arguments_not_object")
                    continue
                parsed_args = obj
            except json.JSONDecodeError as exc:
                errors.append(f"tc[{i}]:invalid_json_arguments({exc})")
                continue
        else:
            errors.append(f"tc[{i}]:invalid_arguments_type")
            continue

        schema = DSH_TOOL_SCHEMAS[name]
        req_keys = schema.get("required") or []
        props = schema.get("properties") or {}
        for rk in req_keys:
            if rk not in parsed_args:
                errors.append(f"tc[{i}]:{name}:missing_required({rk})")
        for k, v in parsed_args.items():
            if k in props:
                prop_schema = props[k]
                p_type = prop_schema.get("type")
                if p_type and not check_json_type(v, p_type):
                    errors.append(f"tc[{i}]:{name}:wrong_type({k}, expected={p_type}, got={type(v).__name__})")
                if "enum" in prop_schema and v not in prop_schema["enum"]:
                    errors.append(f"tc[{i}]:{name}:invalid_enum({k}={v!r})")
                if p_type == "array" and isinstance(v, list):
                    if len(v) == 0 and k in req_keys:
                        errors.append(f"tc[{i}]:{name}:empty_required_array({k})")
                    item_schema = prop_schema.get("items") or {}
                    item_type = item_schema.get("type")
                    for j, elem in enumerate(v):
                        if item_type and not check_json_type(elem, item_type):
                            errors.append(f"tc[{i}]:{name}:bad_array_item({k}[{j}])")
        parsed_calls.append((name, parsed_args, tc_id or f"call_bench_{i}"))

    if require_tool and expected_tools and parsed_calls:
        called_names = [c[0] for c in parsed_calls]
        if not any(n in expected_tools for n in called_names):
            errors.append(f"unexpected_tool(expected={expected_tools}, got={called_names})")

    return len(errors) == 0, errors, parsed_calls


def detect_tag_leaks(reasoning: str, content: str, tool_calls: List[Dict[str, Any]]) -> List[str]:
    leaks: List[str] = []
    for tag in FORBIDDEN_TAG_SUBSTRINGS:
        if tag in reasoning:
            leaks.append(f"reasoning:{tag}")
        if tag in content:
            leaks.append(f"content:{tag}")
        for idx, tc in enumerate(tool_calls):
            fn = tc.get("function") or {}
            if tag in str(fn.get("name", "")):
                leaks.append(f"tool_name[{idx}]:{tag}")
            if tag in str(fn.get("arguments", "")):
                leaks.append(f"tool_args[{idx}]:{tag}")
    return leaks


def validate_code_output(
    content: str,
    reasoning: str,
    gen_tokens: int,
    markers: List[str],
    decode_budget: int = 1024,
    finish_reason: Optional[str] = None,
) -> Tuple[bool, List[str]]:
    errors: List[str] = []
    ct = content.strip()
    rc = reasoning.strip()
    combined = ct if len(ct) > 0 else rc
    if gen_tokens < 64:
        errors.append(f"too_few_gen_tokens({gen_tokens})")
    if len(ct) + len(rc) < 250:
        errors.append(f"short_output(content={len(ct)}, reasoning={len(rc)})")
    if finish_reason == "stop" and len(ct) < 200:
        errors.append(f"stopped_with_short_content({len(ct)} chars)")
    if len(ct) >= 200:
        matched = sum(1 for m in markers if m in content)
        if matched < min(2, len(markers)):
            errors.append(f"missing_expected_code_markers(matched={matched}/{len(markers)})")
    elif finish_reason != "length":
        errors.append(f"missing_content_without_length_cap(finish={finish_reason})")
    lines = [ln.strip() for ln in combined.splitlines() if len(ln.strip()) >= 8]
    if len(lines) >= 16:
        unique_ratio = len(set(lines)) / float(len(lines))
        if unique_ratio < 0.35:
            errors.append(f"suspected_repetition_loop(unique_line_ratio={unique_ratio:.2f})")
    void_budget = decode_budget
    if void_budget < 0:
        errors.append("invalid_decode_budget")
    return len(errors) == 0, errors


def canonical_tool_calls_signature(tool_calls: List[Dict[str, Any]]) -> str:
    norm: List[Dict[str, Any]] = []
    for tc in tool_calls:
        fn = tc.get("function") or {}
        name = str(fn.get("name", ""))
        args_raw = fn.get("arguments", "")
        parsed_args: Any = args_raw
        if isinstance(args_raw, str):
            try:
                parsed_args = json.loads(args_raw)
            except json.JSONDecodeError:
                parsed_args = args_raw
        norm.append({"name": name, "arguments": parsed_args})
    return json.dumps(norm, sort_keys=True, separators=(",", ":"))


def compute_output_digest(reasoning: str, content: str, tool_calls: List[Dict[str, Any]]) -> str:
    payload = json.dumps(
        {
            "reasoning": reasoning,
            "content": content,
            "tools": canonical_tool_calls_signature(tool_calls),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def longest_common_prefix_len(a: str, b: str) -> int:
    limit = min(len(a), len(b))
    idx = 0
    while idx < limit and a[idx] == b[idx]:
        idx += 1
    return idx


def compare_parity_trials(ref_turns: List[Dict[str, Any]], cand_turns: List[Dict[str, Any]]) -> Dict[str, Any]:
    ref_map = {(t["tier"], t["turn_kind"]): t for t in ref_turns}
    per_turn: List[Dict[str, Any]] = []
    exact_count = 0
    tool_sem_exact = 0
    tool_total = 0
    min_lcp_ratio = 1.0

    for ct in cand_turns:
        key = (ct["tier"], ct["turn_kind"])
        rt = ref_map.get(key)
        if rt is None:
            continue
        exact = (ct.get("output_sha256") == rt.get("output_sha256")) and bool(ct.get("output_sha256"))
        if exact:
            exact_count += 1
        ref_txt = str(rt.get("full_reasoning", "")) + "\n" + str(rt.get("full_content", ""))
        cand_txt = str(ct.get("full_reasoning", "")) + "\n" + str(ct.get("full_content", ""))
        max_len = max(len(ref_txt), len(cand_txt), 1)
        lcp = longest_common_prefix_len(ref_txt, cand_txt)
        lcp_ratio = 1.0 if exact else (lcp / float(max_len))
        if lcp_ratio < min_lcp_ratio:
            min_lcp_ratio = lcp_ratio

        tc_sem_ok = True
        if ct["turn_kind"] == "tool":
            tool_total += 1
            tc_sem_ok = ct.get("tool_calls_canonical") == rt.get("tool_calls_canonical")
            if tc_sem_ok:
                tool_sem_exact += 1

        per_turn.append({
            "tier": ct["tier"],
            "turn_kind": ct["turn_kind"],
            "exact_match": exact,
            "lcp_char_ratio": round(lcp_ratio, 4),
            "tool_semantic_match": tc_sem_ok,
            "ref_gen_tokens": rt.get("gen_tokens", 0),
            "cand_gen_tokens": ct.get("gen_tokens", 0),
        })

    compared = len(per_turn)
    return {
        "compared_turns": compared,
        "exact_match_turns": exact_count,
        "exact_match_pct": round(100.0 * exact_count / max(1, compared), 1),
        "tool_semantic_exact_turns": tool_sem_exact,
        "tool_turns_compared": tool_total,
        "min_lcp_char_ratio": round(min_lcp_ratio, 4) if compared > 0 else 0.0,
        "all_exact": (compared > 0 and exact_count == compared),
        "per_turn": per_turn,
    }


def flush_server_cache(
    base_url: str,
    timeout_sec: float,
    keep_alive: bool = False,
    conn_holder: Optional[List[Optional[http.client.HTTPConnection]]] = None,
) -> None:
    payload = {
        "model": "nemochonk-nano",
        "messages": [{"role": "user", "content": "Reply with OK."}],
        "max_tokens": 1,
        "temperature": 0.0,
        "seed": 1,
        "stream": True,
    }
    stream_chat_completion(base_url, payload, timeout_sec, keep_alive=keep_alive, conn_holder=conn_holder)


def summarize_turn(
    tier: str,
    turn_kind: str,
    turn_idx: int,
    target_tokens: int,
    stream_res: Dict[str, Any],
    require_tool: bool,
    expected_tools: List[str],
    code_markers: List[str],
    min_expected_cache_pct: float,
    prev_prompt_tokens: int = 0,
    save_outputs: bool = False,
    decode_budget: int = 1024,
) -> Tuple[Dict[str, Any], List[Tuple[str, Dict[str, Any], str]]]:
    usage = stream_res.get("usage") or {}
    stats = stream_res.get("mlx_asm_stats") or {}
    prompt_details = usage.get("prompt_tokens_details") or {}

    prompt_tokens = int(stats.get("prompt_tokens", usage.get("prompt_tokens", 0)) or 0)
    cached_tokens = int(stats.get("cached_tokens", prompt_details.get("cached_tokens", 0)) or 0)
    gen_tokens = int(stats.get("gen_tokens", usage.get("completion_tokens", 0)) or 0)
    new_tokens = max(0, prompt_tokens - cached_tokens)
    cache_hit_pct = (100.0 * cached_tokens / prompt_tokens) if prompt_tokens > 0 else 0.0

    server_prefill_tps = float(stats.get("prefill_tps", 0.0) or 0.0)
    server_decode_tps = float(stats.get("decode_tps", 0.0) or 0.0)
    gpu_decode_tps = float(stats.get("gpu_decode_tps", 0.0) or 0.0)
    accept_rate = float(stats.get("accept_rate", 0.0) or 0.0)
    assistant_turn_cached_tokens = max(0, cached_tokens - prev_prompt_tokens) if prev_prompt_tokens > 0 else 0
    assistant_turn_cached = (prev_prompt_tokens > 0 and cached_tokens > prev_prompt_tokens)

    total_wall_ms = float(stream_res.get("total_wall_ms", 0.0) or 0.0)
    ttft_ms = float(stream_res.get("ttft_ms", 0.0) or 0.0)
    first_content_ms = float(stream_res.get("first_content_ms", 0.0) or 0.0)
    decode_wall_ms = float(stream_res.get("decode_wall_ms", 0.0) or 0.0)
    first_chunk_tool_only = bool(stream_res.get("first_chunk_was_tool_only", False))
    chunk_times: List[float] = stream_res.get("chunk_times") or []
    buffered_tool_only = first_chunk_tool_only and len(chunk_times) <= 2

    server_prefill_ms = (new_tokens / server_prefill_tps * 1000.0) if (server_prefill_tps > 0.0 and new_tokens > 0) else 0.0
    client_prefill_tps = (new_tokens / (ttft_ms / 1000.0)) if (ttft_ms > 0.0 and new_tokens > 0 and not buffered_tool_only) else 0.0

    dec_steps = max(1, gen_tokens - 1) if gen_tokens > 0 else 0
    if decode_wall_ms > 0.0 and dec_steps > 0 and not buffered_tool_only:
        client_decode_tps = dec_steps / (decode_wall_ms / 1000.0)
    else:
        client_decode_tps = 0.0

    e2e_tps = (gen_tokens / (total_wall_ms / 1000.0)) if (total_wall_ms > 0.0 and gen_tokens > 0) else 0.0
    sse_gap_pct = (
        (server_decode_tps - client_decode_tps) / server_decode_tps * 100.0
        if (server_decode_tps > 0.0 and client_decode_tps > 0.0)
        else 0.0
    )

    itls_ms = [(chunk_times[i] - chunk_times[i - 1]) * 1000.0 for i in range(1, len(chunk_times))]

    reasoning = str(stream_res.get("reasoning_content", ""))
    content = str(stream_res.get("content", ""))
    tool_calls = stream_res.get("tool_calls") or []

    tag_leaks = detect_tag_leaks(reasoning, content, tool_calls)
    think_present = len(reasoning.strip()) > 0
    think_split_ok = len(tag_leaks) == 0

    tc_valid, tc_errors, parsed_calls = validate_tool_calls(tool_calls, expected_tools, require_tool)

    code_valid = True
    code_errors: List[str] = []
    if turn_kind == "decode":
        code_valid, code_errors = validate_code_output(
            content,
            reasoning,
            gen_tokens,
            code_markers,
            decode_budget=decode_budget,
            finish_reason=stream_res.get("finish_reason"),
        )

    cache_errors: List[str] = []
    if min_expected_cache_pct > 0.0 and cache_hit_pct < min_expected_cache_pct:
        cache_errors.append(f"low_cache_hit({cache_hit_pct:.1f}% < {min_expected_cache_pct:.1f}%)")

    transport_ok = (
        stream_res.get("http_status") == 200
        and bool(stream_res.get("sse_done"))
        and len(stream_res.get("json_errors") or []) == 0
        and gen_tokens > 0
    )

    turn_passed = (
        transport_ok
        and think_split_ok
        and (tc_valid if require_tool else len(tc_errors) == 0)
        and code_valid
        and len(cache_errors) == 0
    )

    record: Dict[str, Any] = {
        "tier": tier,
        "turn_kind": turn_kind,
        "turn_index": turn_idx,
        "target_prompt_tokens": target_tokens,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "assistant_turn_cached_tokens": assistant_turn_cached_tokens,
        "assistant_turn_cached": assistant_turn_cached,
        "new_tokens": new_tokens,
        "cache_hit_pct": round(cache_hit_pct, 2),
        "gen_tokens": gen_tokens,
        "reasoning_chars": len(reasoning),
        "content_chars": len(content),
        "tool_calls_count": len(tool_calls),
        "tool_call_names": [str((tc.get("function") or {}).get("name", "")) for tc in tool_calls],
        "tool_calls_raw": tool_calls,
        "tool_calls_canonical": canonical_tool_calls_signature(tool_calls),
        "output_sha256": compute_output_digest(reasoning, content, tool_calls),
        "reasoning_preview": reasoning[:240],
        "content_preview": content[:240],
        "finish_reason": stream_res.get("finish_reason"),
        "http_status": stream_res.get("http_status"),
        "sse_done": bool(stream_res.get("sse_done")),
        "sse_chunk_count": len(chunk_times),
        "keepalive_count": int(stream_res.get("keepalive_count", 0)),
        "first_chunk_was_tool_only": first_chunk_tool_only,
        "total_wall_ms": round(total_wall_ms, 2),
        "ttft_ms": round(ttft_ms, 2),
        "first_content_ms": round(first_content_ms, 2),
        "decode_wall_ms": round(decode_wall_ms, 2),
        "server_prefill_ms": round(server_prefill_ms, 2),
        "server_prefill_tps": round(server_prefill_tps, 2),
        "client_prefill_tps": round(client_prefill_tps, 2),
        "server_decode_tps": round(server_decode_tps, 2),
        "gpu_decode_tps": round(gpu_decode_tps, 2),
        "client_decode_tps": round(client_decode_tps, 2),
        "sse_gap_pct": round(sse_gap_pct, 2),
        "e2e_tps": round(e2e_tps, 2),
        "accept_rate": round(accept_rate, 1),
        "itl_p50_ms": round(percentile(itls_ms, 50.0), 2),
        "itl_p95_ms": round(percentile(itls_ms, 95.0), 2),
        "itl_p99_ms": round(percentile(itls_ms, 99.0), 2),
        "think_present": think_present,
        "content_code_emitted": len(content.strip()) >= 200,
        "think_split_ok": think_split_ok,
        "tag_leaks": tag_leaks,
        "tool_call_expected": require_tool,
        "tool_call_valid": tc_valid,
        "tool_call_errors": tc_errors,
        "code_valid": code_valid,
        "code_errors": code_errors,
        "cache_errors": cache_errors,
        "transport_ok": transport_ok,
        "json_errors": stream_res.get("json_errors") or [],
        "error": stream_res.get("error"),
        "passed": turn_passed,
    }
    if save_outputs:
        record["full_reasoning"] = reasoning
        record["full_content"] = content
    return record, parsed_calls


def run_single_trial(
    base_url: str,
    contexts: List[str],
    decode_tokens: int,
    tool_max_tokens: int,
    temperature: float,
    seed: int,
    timeout_sec: float,
    do_flush: bool,
    trial_idx: int,
    verbose: bool,
    keep_alive: bool = False,
    save_outputs: bool = False,
    reasoning_effort: Optional[str] = None,
    session_tag: str = "dsh-watch-fixed",
    workload: str = "realistic",
) -> Dict[str, Any]:
    health_info = fetch_server_health(base_url)
    max_ctx = int((health_info.get("health") or {}).get("max_ctx", 65536))
    metrics_before = fetch_server_metrics(base_url)
    conn_holder: List[Optional[http.client.HTTPConnection]] = [None]

    if do_flush:
        flush_server_cache(base_url, timeout_sec, keep_alive=keep_alive, conn_holder=conn_holder)

    metrics_after_flush = fetch_server_metrics(base_url)

    project_files = build_watch_project_files()
    file_cursor = 0
    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": DSH_SYSTEM_PROMPT},
    ]

    est_tokens = DEFAULT_BASE_SYS_TOOLS_TOKENS
    chars_per_tok = DEFAULT_CHARS_PER_TOKEN
    prev_prompt_tokens = 0
    turn_records: List[Dict[str, Any]] = []
    turn_counter = 0

    for tier_idx, tier_key in enumerate(contexts):
        spec = TIER_DEFINITIONS[tier_key]
        target_tok = int(spec["target_tokens"])
        if target_tok + decode_tokens + 256 >= max_ctx:
            if verbose:
                print(
                    f"[trial {trial_idx}] skipping {tier_key} (target {target_tok} exceeds server max_ctx {max_ctx})",
                    file=sys.stderr,
                    flush=True,
                )
            continue

        prompt_overhead = int(len(spec["tool_prompt"]) / chars_per_tok) + 64
        needed_tok = max(320, target_tok - est_tokens - prompt_overhead)
        target_chars = int(needed_tok * chars_per_tok)
        bundle_text, file_cursor, included_files = build_context_bundle(
            project_files, file_cursor, target_chars
        )

        header = (
            f"Session: {session_tag}\n"
            f"Workspace Snapshot (Tier {tier_key.upper()}, files loaded: {len(included_files)}):\n"
            f"Files: {', '.join(included_files[:12])}"
            + (f" (+{len(included_files) - 12} more)" if len(included_files) > 12 else "")
            + "\n\n"
        )
        user_turn_text = header + bundle_text + "\n\n" + spec["tool_prompt"]
        messages.append({"role": "user", "content": user_turn_text})

        turn_counter += 1
        tool_payload: Dict[str, Any] = {
            "model": "nemochonk-nano",
            "messages": messages,
            "tools": DSH_TOOLS,
            "stream": True,
            "temperature": temperature,
            "top_p": 1.0,
            "max_tokens": tool_max_tokens,
            "seed": seed,
        }
        if reasoning_effort:
            tool_payload["reasoning_effort"] = reasoning_effort
        if verbose:
            print(
                f"[trial {trial_idx}] {tier_key}.tool sending (~{target_tok} target tok, {len(user_turn_text)} new chars)...",
                file=sys.stderr,
                flush=True,
            )
        t_res = stream_chat_completion(
            base_url, tool_payload, timeout_sec, keep_alive=keep_alive, conn_holder=conn_holder
        )
        t_rec, parsed_calls = summarize_turn(
            tier=tier_key,
            turn_kind="tool",
            turn_idx=turn_counter,
            target_tokens=target_tok,
            stream_res=t_res,
            require_tool=True,
            expected_tools=spec["expected_tools"],
            code_markers=spec["code_markers"],
            min_expected_cache_pct=35.0 if tier_idx > 0 else 0.0,
            prev_prompt_tokens=prev_prompt_tokens,
            save_outputs=save_outputs,
        )
        turn_records.append(t_rec)

        if verbose:
            print(
                f"  -> {tier_key}.tool: prompt={t_rec['prompt_tokens']} cached={t_rec['cached_tokens']} "
                f"({t_rec['cache_hit_pct']:.1f}%) gen={t_rec['gen_tokens']} "
                f"ttft={t_rec['ttft_ms']:.0f}ms pf={t_rec['server_prefill_tps']:.1f} "
                f"dec={t_rec['server_decode_tps']:.1f} (cli={t_rec['client_decode_tps']:.1f}) "
                f"acc={t_rec['accept_rate']:.1f}% tools={t_rec['tool_call_names']} "
                f"valid={t_rec['tool_call_valid']} leaks={len(t_rec['tag_leaks'])}",
                file=sys.stderr,
                flush=True,
            )

        if t_rec["prompt_tokens"] > 0:
            if tier_idx == 0 and t_rec["prompt_tokens"] > DEFAULT_BASE_SYS_TOOLS_TOKENS + 500:
                body_toks = max(1, t_rec["prompt_tokens"] - DEFAULT_BASE_SYS_TOOLS_TOKENS)
                observed_cpt = len(user_turn_text) / float(body_toks)
                chars_per_tok = min(4.5, max(2.0, observed_cpt))
            elif t_rec["new_tokens"] > 500:
                observed_cpt = len(user_turn_text) / float(t_rec["new_tokens"])
                chars_per_tok = min(4.5, max(2.0, 0.5 * chars_per_tok + 0.5 * observed_cpt))
            est_tokens = t_rec["prompt_tokens"] + t_rec["gen_tokens"]
            prev_prompt_tokens = t_rec["prompt_tokens"]

        asst_msg: Dict[str, Any] = {
            "role": "assistant",
            "content": t_res.get("content") or "",
        }
        if t_res.get("reasoning_content"):
            asst_msg["reasoning_content"] = t_res["reasoning_content"]
        if t_res.get("tool_calls"):
            asst_msg["tool_calls"] = t_res["tool_calls"]
        messages.append(asst_msg)

        if parsed_calls:
            for tc_name, tc_args, tc_id in parsed_calls:
                mock_out = mock_execute_tool(tc_name, tc_args, tier_key)
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "content": mock_out,
                })
        elif t_res.get("tool_calls"):
            for i, raw_tc in enumerate(t_res["tool_calls"]):
                tc_id = str(raw_tc.get("id") or f"call_fallback_{i}")
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "content": f"Tool execution error: malformed tool call recorded for tier {tier_key}.",
                })

        decode_instr = (
            spec["decode_followup_instruction_realistic"]
            if workload == "realistic"
            else spec["decode_followup_instruction"]
        )
        decode_markers = (
            spec["code_markers_realistic"]
            if workload == "realistic"
            else spec["code_markers"]
        )
        messages.append({
            "role": "user",
            "content": decode_instr,
        })

        turn_counter += 1
        decode_payload: Dict[str, Any] = {
            "model": "nemochonk-nano",
            "messages": messages,
            "tools": DSH_TOOLS,
            "stream": True,
            "temperature": temperature,
            "top_p": 1.0,
            "max_tokens": decode_tokens,
            "seed": seed,
        }
        if reasoning_effort:
            decode_payload["reasoning_effort"] = reasoning_effort
        if verbose:
            print(
                f"[trial {trial_idx}] {tier_key}.decode sending (warm cache steady-state, max_tokens={decode_tokens})...",
                file=sys.stderr,
                flush=True,
            )
        d_res = stream_chat_completion(
            base_url, decode_payload, timeout_sec, keep_alive=keep_alive, conn_holder=conn_holder
        )
        d_rec, _ = summarize_turn(
            tier=tier_key,
            turn_kind="decode",
            turn_idx=turn_counter,
            target_tokens=target_tok,
            stream_res=d_res,
            require_tool=False,
            expected_tools=[],
            code_markers=decode_markers,
            min_expected_cache_pct=85.0,
            prev_prompt_tokens=prev_prompt_tokens,
            save_outputs=save_outputs,
            decode_budget=decode_tokens,
        )
        turn_records.append(d_rec)

        if verbose:
            print(
                f"  -> {tier_key}.decode: prompt={d_rec['prompt_tokens']} cached={d_rec['cached_tokens']} "
                f"({d_rec['cache_hit_pct']:.1f}%) gen={d_rec['gen_tokens']} "
                f"ttft={d_rec['ttft_ms']:.0f}ms dec={d_rec['server_decode_tps']:.1f} "
                f"(cli={d_rec['client_decode_tps']:.1f}) e2e={d_rec['e2e_tps']:.1f} "
                f"acc={d_rec['accept_rate']:.1f}% think={d_rec['think_present']} "
                f"code_ok={d_rec['code_valid']} leaks={len(d_rec['tag_leaks'])}",
                file=sys.stderr,
                flush=True,
            )

        if d_rec["prompt_tokens"] > 0:
            est_tokens = d_rec["prompt_tokens"] + d_rec["gen_tokens"] + 40
            prev_prompt_tokens = d_rec["prompt_tokens"]

        d_asst_msg: Dict[str, Any] = {
            "role": "assistant",
            "content": d_res.get("content") or "",
        }
        if d_res.get("reasoning_content"):
            d_asst_msg["reasoning_content"] = d_res["reasoning_content"]
        if d_res.get("tool_calls"):
            d_asst_msg["tool_calls"] = d_res["tool_calls"]
        messages.append(d_asst_msg)

    if conn_holder[0] is not None:
        try:
            conn_holder[0].close()
        except Exception:
            pass
        conn_holder[0] = None

    metrics_after = fetch_server_metrics(base_url)
    metrics_delta: Dict[str, float] = {}
    for k in (
        "mlxasm_requests_total",
        "mlxasm_prompt_tokens_total",
        "mlxasm_cached_tokens_total",
        "mlxasm_generated_tokens_total",
    ):
        if k in metrics_after and k in metrics_after_flush:
            metrics_delta[k] = metrics_after[k] - metrics_after_flush[k]

    client_sum_prompt = sum(t["prompt_tokens"] for t in turn_records)
    client_sum_cached = sum(t["cached_tokens"] for t in turn_records)
    client_sum_gen = sum(t["gen_tokens"] for t in turn_records)

    work_verified = (
        len(turn_records) > 0
        and all(t["transport_ok"] for t in turn_records)
        and (
            not metrics_delta
            or (
                metrics_delta.get("mlxasm_requests_total", 0) >= len(turn_records)
                and metrics_delta.get("mlxasm_generated_tokens_total", 0) >= client_sum_gen
            )
        )
    )

    decode_turns = [t for t in turn_records if t["turn_kind"] == "decode"]
    tool_turns = [t for t in turn_records if t["turn_kind"] == "tool"]

    total_gen = sum(t["gen_tokens"] for t in turn_records)
    total_wall_s = sum(t["total_wall_ms"] for t in turn_records) / 1000.0
    decode_gen = sum(t["gen_tokens"] for t in decode_turns)
    decode_wall_s = sum(t["total_wall_ms"] for t in decode_turns) / 1000.0

    summary = {
        "trial_index": trial_idx,
        "turns_total": len(turn_records),
        "turns_passed": sum(1 for t in turn_records if t["passed"]),
        "tool_turns_valid": sum(1 for t in tool_turns if t["tool_call_valid"]),
        "tool_turns_total": len(tool_turns),
        "tool_validity_pct": round(
            100.0 * sum(1 for t in tool_turns if t["tool_call_valid"]) / max(1, len(tool_turns)),
            1,
        ),
        "think_turns_present": sum(1 for t in turn_records if t["think_present"]),
        "total_tag_leaks": sum(len(t["tag_leaks"]) for t in turn_records),
        "warm_cache_hit_avg_pct": round(
            sum(t["cache_hit_pct"] for t in decode_turns) / max(1, len(decode_turns)),
            2,
        ),
        "steady_decode_server_min_tps": round(
            min((t["server_decode_tps"] for t in decode_turns), default=0.0), 2
        ),
        "steady_decode_server_median_tps": round(
            safe_median([t["server_decode_tps"] for t in decode_turns]), 2
        ),
        "steady_decode_client_min_tps": round(
            min((t["client_decode_tps"] for t in decode_turns if t["client_decode_tps"] > 0), default=0.0),
            2,
        ),
        "steady_decode_client_median_tps": round(
            safe_median([t["client_decode_tps"] for t in decode_turns if t["client_decode_tps"] > 0]),
            2,
        ),
        "warm_e2e_tps": round(decode_gen / decode_wall_s, 2) if decode_wall_s > 0 else 0.0,
        "session_e2e_tps": round(total_gen / total_wall_s, 2) if total_wall_s > 0 else 0.0,
        "mean_accept_rate": round(
            sum(t["accept_rate"] for t in decode_turns) / max(1, len(decode_turns)), 1
        ),
        "work_verified": work_verified,
        "metrics_before": metrics_before,
        "metrics_delta": metrics_delta,
        "client_totals": {
            "requests": len(turn_records),
            "prompt_tokens": client_sum_prompt,
            "cached_tokens": client_sum_cached,
            "gen_tokens": client_sum_gen,
        },
    }

    return {
        "trial_index": trial_idx,
        "server_info": health_info,
        "turns": turn_records,
        "summary": summary,
    }


def aggregate_trials(
    trials: List[Dict[str, Any]],
    contexts: List[str],
    target_tps: float,
    machine_state: Dict[str, Any],
) -> Dict[str, Any]:
    per_tier: Dict[str, Dict[str, Any]] = {}
    for tier in contexts:
        d_turns = [
            t
            for tr in trials
            for t in tr["turns"]
            if t["tier"] == tier and t["turn_kind"] == "decode"
        ]
        tool_turns = [
            t
            for tr in trials
            for t in tr["turns"]
            if t["tier"] == tier and t["turn_kind"] == "tool"
        ]
        if not d_turns and not tool_turns:
            continue

        srv_dec = [t["server_decode_tps"] for t in d_turns]
        cli_dec = [t["client_decode_tps"] for t in d_turns if t["client_decode_tps"] > 0]
        e2e_vals = [t["e2e_tps"] for t in d_turns]
        ttft_vals = [t["ttft_ms"] for t in d_turns]
        cache_vals = [t["cache_hit_pct"] for t in d_turns]
        acc_vals = [t["accept_rate"] for t in d_turns]
        pf_vals = [t["server_prefill_tps"] for t in tool_turns if t["server_prefill_tps"] > 0]
        cold_ttft_vals = [t["ttft_ms"] for t in tool_turns]
        prompt_vals = [t["prompt_tokens"] for t in d_turns]

        per_tier[tier] = {
            "target_tokens": TIER_DEFINITIONS[tier]["target_tokens"],
            "trials": len(d_turns),
            "prompt_tokens_median": int(round(safe_median([float(x) for x in prompt_vals]))),
            "warm_cache_hit_median_pct": round(safe_median(cache_vals), 2),
            "prefill_tps_median": round(safe_median(pf_vals), 2),
            "tool_ttft_median_ms": round(safe_median(cold_ttft_vals), 1),
            "warm_ttft_median_ms": round(safe_median(ttft_vals), 1),
            "server_decode_tps_median": round(safe_median(srv_dec), 2),
            "server_decode_tps_min": round(min(srv_dec), 2) if srv_dec else 0.0,
            "server_decode_tps_max": round(max(srv_dec), 2) if srv_dec else 0.0,
            "client_decode_tps_median": round(safe_median(cli_dec), 2),
            "client_decode_tps_min": round(min(cli_dec), 2) if cli_dec else 0.0,
            "client_decode_tps_max": round(max(cli_dec), 2) if cli_dec else 0.0,
            "warm_e2e_tps_median": round(safe_median(e2e_vals), 2),
            "accept_rate_median": round(safe_median(acc_vals), 1),
            "tool_valid_count": sum(1 for t in tool_turns if t["tool_call_valid"]),
            "tool_total_count": len(tool_turns),
            "tag_leaks_total": sum(len(t["tag_leaks"]) for t in d_turns + tool_turns),
            "code_valid_count": sum(1 for t in d_turns if t["code_valid"]),
            "meets_target_tps": safe_median(srv_dec) >= target_tps if srv_dec else False,
        }

    all_turns = [t for tr in trials for t in tr["turns"]]
    all_tool_turns = [t for t in all_turns if t["turn_kind"] == "tool"]
    all_decode_turns = [t for t in all_turns if t["turn_kind"] == "decode"]

    tier_medians_srv = [v["server_decode_tps_median"] for v in per_tier.values()]
    tier_medians_cli = [v["client_decode_tps_median"] for v in per_tier.values() if v["client_decode_tps_median"] > 0]
    floor_srv = min(tier_medians_srv) if tier_medians_srv else 0.0
    floor_cli = min(tier_medians_cli) if tier_medians_cli else 0.0
    long_tiers = [v for k, v in per_tier.items() if k in ("16k", "32k", "48k")]
    long_floor_srv = min((v["server_decode_tps_median"] for v in long_tiers), default=floor_srv)
    long_floor_cli = min((v["client_decode_tps_median"] for v in long_tiers if v["client_decode_tps_median"] > 0), default=floor_cli)

    tool_valid_total = sum(1 for t in all_tool_turns if t["tool_call_valid"])
    tool_total = len(all_tool_turns)
    tag_leaks_total = sum(len(t["tag_leaks"]) for t in all_turns)
    code_valid_total = sum(1 for t in all_decode_turns if t["code_valid"])
    all_work_verified = all(tr["summary"]["work_verified"] for tr in trials)
    contention = bool(machine_state.get("gpu_contention_detected", False))

    correctness_ok = (
        len(all_turns) > 0
        and all(t["transport_ok"] for t in all_turns)
        and tool_valid_total == tool_total
        and code_valid_total == len(all_decode_turns)
        and tag_leaks_total == 0
        and all_work_verified
    )

    if contention:
        gate_verdict = "INCONCLUSIVE_GPU_CONTENTION"
    elif not correctness_ok:
        gate_verdict = "FAIL_CORRECTNESS"
    elif floor_srv >= target_tps and floor_cli >= target_tps * 0.95:
        gate_verdict = "PASS_TARGET_TPS"
    else:
        gate_verdict = "BELOW_TARGET_TPS"

    return {
        "trials_count": len(trials),
        "target_steady_tps": target_tps,
        "per_tier": per_tier,
        "steady_decode_floor_server_tps": round(floor_srv, 2),
        "steady_decode_floor_client_tps": round(floor_cli, 2),
        "steady_decode_floor_16k_48k_server_tps": round(long_floor_srv, 2),
        "steady_decode_floor_16k_48k_client_tps": round(long_floor_cli, 2),
        "warm_cache_hit_overall_median_pct": round(
            safe_median([t["cache_hit_pct"] for t in all_decode_turns]), 2
        ),
        "assistant_turn_cached_turns": sum(1 for t in all_decode_turns if t["assistant_turn_cached"]),
        "assistant_turn_cached_total": len(all_decode_turns),
        "session_e2e_tps_median": round(
            safe_median([tr["summary"]["session_e2e_tps"] for tr in trials]), 2
        ),
        "warm_e2e_tps_median": round(
            safe_median([tr["summary"]["warm_e2e_tps"] for tr in trials]), 2
        ),
        "tool_valid_total": tool_valid_total,
        "tool_total": tool_total,
        "tool_validity_pct": round(100.0 * tool_valid_total / max(1, tool_total), 1),
        "code_valid_total": code_valid_total,
        "code_content_emitted_total": sum(1 for t in all_decode_turns if t.get("content_code_emitted")),
        "code_total": len(all_decode_turns),
        "tag_leaks_total": tag_leaks_total,
        "think_present_total": sum(1 for t in all_turns if t["think_present"]),
        "turns_total": len(all_turns),
        "work_verified": all_work_verified,
        "gpu_contention_detected": contention,
        "correctness_ok": correctness_ok,
        "gate_verdict": gate_verdict,
    }


def format_markdown_report(result: Dict[str, Any]) -> str:
    agg = result["aggregate"]
    ms = result["machine_state"]
    health = (result["trials"][0]["server_info"].get("health") or {}) if result["trials"] else {}

    lines: List[str] = [
        "# DSH Agentic Benchmark Report (3D Watch / Coding / Tool-Calling)",
        "",
        f"- Target URL: `{result['target_url']}`" + (f" | Ref: `{result['git_ref']}`" if result.get("git_ref") else ""),
        f"- Device / Engine: `{health.get('device', 'unknown')}` | `{health.get('model', 'unknown')}` | `{health.get('quant', 'unknown')}` | MTP={health.get('mtp', 'unknown')} (draft={health.get('n_draft', 'unknown')}) | max_ctx={health.get('max_ctx', 'unknown')}",
        f"- Trials: {agg['trials_count']} | Workload: {result['config'].get('workload', 'realistic')} | Temp: {result['config']['temperature']} | Seed: {result['config']['seed']} | Target Steady-State Floor: {agg['target_steady_tps']:.1f} tok/s",
        f"- GPU Contention Detected: {agg['gpu_contention_detected']} | Work Verified: {agg['work_verified']}",
        f"- Gate Verdict: **{agg['gate_verdict']}**",
        f"- Steady-State Decode Floor (all tiers): **{agg['steady_decode_floor_server_tps']:.2f} tok/s** server / **{agg['steady_decode_floor_client_tps']:.2f} tok/s** client (16K-48K floor: **{agg['steady_decode_floor_16k_48k_server_tps']:.2f}** srv / **{agg['steady_decode_floor_16k_48k_client_tps']:.2f}** cli)",
        f"- Warm E2E Median: {agg['warm_e2e_tps_median']:.2f} tok/s | Full Session E2E Median: {agg['session_e2e_tps_median']:.2f} tok/s",
        f"- Warm Cache Hit Median: {agg['warm_cache_hit_overall_median_pct']:.2f}% (assistant-turn post-decode cached: {agg['assistant_turn_cached_turns']}/{agg['assistant_turn_cached_total']})",
        f"- Tool-Call Validity: {agg['tool_valid_total']}/{agg['tool_total']} ({agg['tool_validity_pct']:.1f}%) | Code Valid: {agg['code_valid_total']}/{agg['code_total']} (content emitted: {agg['code_content_emitted_total']}/{agg['code_total']}) | Tag Leaks: {agg['tag_leaks_total']}",
        "",
        "## Per-Context Tier Summary (Median Across Trials)",
        "",
        "| Tier | Prompt Tok | Warm Cache % | Prefill tok/s | Warm TTFT ms | Server Decode tok/s (min-max) | Client Decode tok/s | Warm E2E tok/s | MTP3 Accept % | Tool Valid | Tag Leaks |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for tier, v in agg["per_tier"].items():
        srv_rng = f"{v['server_decode_tps_median']:.1f} ({v['server_decode_tps_min']:.1f}-{v['server_decode_tps_max']:.1f})"
        lines.append(
            f"| {tier.upper()} | {v['prompt_tokens_median']} | {v['warm_cache_hit_median_pct']:.1f}% | "
            f"{v['prefill_tps_median']:.1f} | {v['warm_ttft_median_ms']:.0f} | {srv_rng} | "
            f"{v['client_decode_tps_median']:.1f} | {v['warm_e2e_tps_median']:.1f} | "
            f"{v['accept_rate_median']:.1f}% | {v['tool_valid_count']}/{v['tool_total_count']} | {v['tag_leaks_total']} |"
        )

    lines.extend([
        "",
        "## Latest Trial Turn-by-Turn Telemetry",
        "",
        "| # | Tier | Kind | Prompt | Cached % | Gen | RC/CT Chars | TTFT ms | Prefill tok/s | Srv Dec tok/s | Cli Dec tok/s | E2E tok/s | ITL p50/p95 ms | Accept % | Tools | Pass |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ])
    if result["trials"]:
        for t in result["trials"][-1]["turns"]:
            tools_s = ",".join(t["tool_call_names"]) if t["tool_call_names"] else "-"
            pass_s = "PASS" if t["passed"] else "FAIL"
            lines.append(
                f"| {t['turn_index']} | {t['tier'].upper()} | {t['turn_kind']} | {t['prompt_tokens']} | "
                f"{t['cache_hit_pct']:.1f}% | {t['gen_tokens']} | {t['reasoning_chars']}/{t['content_chars']} | "
                f"{t['ttft_ms']:.0f} | {t['server_prefill_tps']:.1f} | {t['server_decode_tps']:.1f} | "
                f"{t['client_decode_tps']:.1f} | {t['e2e_tps']:.1f} | "
                f"{t['itl_p50_ms']:.1f}/{t['itl_p95_ms']:.1f} | {t['accept_rate']:.1f}% | {tools_s} | {pass_s} |"
            )

    if result["trials"]:
        failures: List[str] = []
        for t in result["trials"][-1]["turns"]:
            reasons = list(t.get("tool_call_errors") or []) + list(t.get("tag_leaks") or []) + list(t.get("code_errors") or []) + list(t.get("cache_errors") or []) + list(t.get("json_errors") or [])
            if t.get("error"):
                reasons.append(str(t["error"]))
            if reasons:
                failures.append(f"- Turn {t['turn_index']} ({t['tier'].upper()}.{t['turn_kind']}): " + "; ".join(reasons))
        if failures:
            lines.extend(["", "## Validation Diagnostics", ""] + failures)

    if result.get("parity_report"):
        pr = result["parity_report"]
        lines.extend([
            "",
            "## Lossless Output Parity vs Baseline",
            "",
            f"- Exact SHA-256 Match: **{pr['exact_match_turns']}/{pr['compared_turns']} ({pr['exact_match_pct']:.1f}%)** | Tool Semantic Exact: {pr['tool_semantic_exact_turns']}/{pr['tool_turns_compared']} | Min LCP Ratio: {pr['min_lcp_char_ratio']:.4f}",
        ])

    if ms.get("uptime"):
        lines.extend(["", f"Host uptime: `{ms['uptime']}`"])
    return "\n".join(lines) + "\n"


def format_compare_report(res_a: Dict[str, Any], res_b: Dict[str, Any], label_a: str, label_b: str) -> str:
    agg_a = res_a["aggregate"]
    agg_b = res_b["aggregate"]
    lines: List[str] = [
        f"# Interleaved A/B DSH Agentic Benchmark: {label_a} vs {label_b}",
        "",
        "| Tier | A Server Decode tok/s | B Server Decode tok/s | Speedup | A Warm TTFT ms | B Warm TTFT ms | A Tool Valid | B Tool Valid |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    tiers = [t for t in agg_a["per_tier"].keys() if t in agg_b["per_tier"]]
    speedups: List[float] = []
    for tier in tiers:
        va = agg_a["per_tier"][tier]
        vb = agg_b["per_tier"][tier]
        sa = va["server_decode_tps_median"]
        sb = vb["server_decode_tps_median"]
        sp = (sb / sa) if sa > 0 else 0.0
        if sp > 0:
            speedups.append(sp)
        lines.append(
            f"| {tier.upper()} | {sa:.1f} ({va['server_decode_tps_min']:.1f}-{va['server_decode_tps_max']:.1f}) | "
            f"{sb:.1f} ({vb['server_decode_tps_min']:.1f}-{vb['server_decode_tps_max']:.1f}) | "
            f"{sp:.2f}x | {va['warm_ttft_median_ms']:.0f} | {vb['warm_ttft_median_ms']:.0f} | "
            f"{va['tool_valid_count']}/{va['tool_total_count']} | {vb['tool_valid_count']}/{vb['tool_total_count']} |"
        )
    if not agg_a["correctness_ok"] or not agg_b["correctness_ok"] or agg_a["gpu_contention_detected"] or agg_b["gpu_contention_detected"]:
        verdict = "inconclusive"
    elif speedups and min(speedups) > 1.03:
        verdict = "faster"
    elif speedups and max(speedups) < 0.97:
        verdict = "slower"
    else:
        verdict = "no measurable difference"
    parity_ab = None
    if res_a.get("trials") and res_b.get("trials"):
        parity_ab = compare_parity_trials(res_a["trials"][0]["turns"], res_b["trials"][0]["turns"])
    lines.extend([
        "",
        f"Verdict ({label_b} vs {label_a}): **{verdict}**",
        f"Steady-state floor: {agg_a['steady_decode_floor_server_tps']:.2f} -> {agg_b['steady_decode_floor_server_tps']:.2f} tok/s (16K-48K: {agg_a['steady_decode_floor_16k_48k_server_tps']:.2f} -> {agg_b['steady_decode_floor_16k_48k_server_tps']:.2f} tok/s)",
    ])
    if parity_ab is not None:
        lines.append(
            f"A/B Lossless Output Parity: {parity_ab['exact_match_turns']}/{parity_ab['compared_turns']} exact ({parity_ab['exact_match_pct']:.1f}%), tool semantic exact {parity_ab['tool_semantic_exact_turns']}/{parity_ab['tool_turns_compared']}, min LCP ratio {parity_ab['min_lcp_char_ratio']:.4f}"
        )
    return "\n".join(lines) + "\n"


def parse_args(argv: List[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Realistic DeepSeek Harness (DSH) 3D Watch Agentic Benchmark Suite for mlxasm_serve_nemochonk"
    )
    parser.add_argument("--url", default="http://127.0.0.1:8082", help="Server base URL")
    parser.add_argument("--compare-url", default=None, help="Optional second server URL for alternating A/B trials")
    parser.add_argument("--label-a", default="baseline", help="Label for primary URL")
    parser.add_argument("--label-b", default="candidate", help="Label for compare URL")
    parser.add_argument("--contexts", default="8k,16k,32k,48k", help="Comma-separated context tiers (8k,16k,32k,48k)")
    parser.add_argument("--decode-tokens", type=int, default=1024, help="Max tokens for steady-state code generation turns")
    parser.add_argument("--tool-max-tokens", type=int, default=768, help="Max tokens for tool-calling turns")
    parser.add_argument("--reasoning-effort", default="low", help="Optional reasoning_effort setting (low, medium, high, off, none)")
    parser.add_argument("--workload", default="realistic", choices=["realistic", "greenfield"], help="Decode workload mode: realistic (in-context DSH file upgrade + codegen) or greenfield (from-scratch algorithm design)")
    parser.add_argument("--session-id", default=None, help="Fixed session tag (auto-unique per trial when omitted and not parity-checking)")
    parser.add_argument("--trials", type=int, default=1, help="Number of full session trials (use 3-5 for final verification)")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (0.0 for deterministic greedy)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--target-tps", type=float, default=100.0, help="Steady-state decode tok/s pass floor")
    parser.add_argument("--timeout", type=float, default=600.0, help="Per-request HTTP timeout seconds")
    parser.add_argument("--no-flush", action="store_true", help="Do not flush server prefix cache before each trial")
    parser.add_argument("--keep-alive", action="store_true", help="Reuse HTTP/1.1 persistent connection with chunked SSE across turns")
    parser.add_argument("--save-outputs", action="store_true", help="Store full reasoning and content text in JSON output for parity checks")
    parser.add_argument("--parity-baseline-json", default=None, help="Compare trial-1 outputs against a saved baseline JSON for lossless parity")
    parser.add_argument("--require-exact-parity", action="store_true", help="Fail gate unless 100 percent exact output parity matches baseline")
    parser.add_argument("--lock-dir", default="/tmp/hc_95b.lock", help="Host serialization lockdir (empty string disables)")
    parser.add_argument("--require-quiet", action="store_true", help="Abort if other busy mlx-asm processes are detected")
    parser.add_argument("--allow-external-clients", action="store_true", help="Allow running even when non-localhost clients are connected to target port")
    parser.add_argument("--ignore-contention", action="store_true", help="Ignore other mlx-asm processes when computing verdict (mock tests only)")
    parser.add_argument("--output-json", default=None, help="Write complete JSON telemetry to path")
    parser.add_argument("--output-md", default=None, help="Write Markdown report to path")
    parser.add_argument("--git-ref", default=None, help="Optional branch or commit label recorded in report")
    parser.add_argument("--fail-on-gate", action="store_true", help="Exit nonzero unless gate_verdict is PASS_TARGET_TPS")
    parser.add_argument("--quiet", action="store_true", help="Suppress progress stderr logs")
    return parser.parse_args(argv)


def main(argv: List[str]) -> int:
    args = parse_args(argv)
    contexts = [c.strip().lower() for c in args.contexts.split(",") if c.strip()]
    for c in contexts:
        if c not in TIER_DEFINITIONS:
            print(f"Unknown context tier '{c}'. Valid: {', '.join(TIER_DEFINITIONS.keys())}", file=sys.stderr)
            return 2

    lock_path = args.lock_dir if args.lock_dir and args.lock_dir.lower() != "none" else None
    lock = HostLockDir(lock_path)

    def _handle_sig(signum: int, _frame: Any) -> None:
        lock.release()
        sys.exit(128 + signum)

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    with lock:
        ms_a = collect_machine_state(args.url)
        if not args.allow_external_clients and ms_a.get("external_client_detected"):
            print(
                f"Aborting: live external client(s) connected to {args.url}: {ms_a.get('external_clients')}. "
                "Use a dedicated staging port or pass --allow-external-clients.",
                file=sys.stderr,
            )
            return 4
        if args.require_quiet and ms_a.get("gpu_contention_detected"):
            print(
                f"Aborting: GPU contention detected ({ms_a.get('busy_other_mlx_count')} other busy mlx-asm processes).",
                file=sys.stderr,
            )
            return 3

        trials_a: List[Dict[str, Any]] = []
        trials_b: List[Dict[str, Any]] = []
        ms_b = collect_machine_state(args.compare_url) if args.compare_url else None

        save_outputs_flag = bool(args.save_outputs or args.parity_baseline_json or args.compare_url)
        use_fixed_session = bool(args.session_id or args.parity_baseline_json or args.save_outputs or args.compare_url)
        run_nonce = int(time.time()) & 0xffffff
        eff_arg = args.reasoning_effort if (args.reasoning_effort and args.reasoning_effort.lower() != "default") else None
        for t_idx in range(1, args.trials + 1):
            if args.session_id:
                s_tag = args.session_id if t_idx == 1 else f"{args.session_id}-t{t_idx}"
            elif use_fixed_session:
                s_tag = f"dsh-watch-fixed-t{t_idx}"
            else:
                s_tag = f"dsh-watch-{run_nonce:06x}-t{t_idx}"
            tr_a = run_single_trial(
                base_url=args.url,
                contexts=contexts,
                decode_tokens=args.decode_tokens,
                tool_max_tokens=args.tool_max_tokens,
                temperature=args.temperature,
                seed=args.seed,
                timeout_sec=args.timeout,
                do_flush=not args.no_flush,
                trial_idx=t_idx,
                verbose=not args.quiet,
                keep_alive=args.keep_alive,
                save_outputs=save_outputs_flag,
                reasoning_effort=eff_arg,
                session_tag=s_tag,
                workload=args.workload,
            )
            trials_a.append(tr_a)
            if args.compare_url:
                tr_b = run_single_trial(
                    base_url=args.compare_url,
                    contexts=contexts,
                    decode_tokens=args.decode_tokens,
                    tool_max_tokens=args.tool_max_tokens,
                    temperature=args.temperature,
                    seed=args.seed,
                    timeout_sec=args.timeout,
                    do_flush=not args.no_flush,
                    trial_idx=t_idx,
                    verbose=not args.quiet,
                    keep_alive=args.keep_alive,
                    save_outputs=save_outputs_flag,
                    reasoning_effort=eff_arg,
                    session_tag=s_tag,
                    workload=args.workload,
                )
                trials_b.append(tr_b)

    if args.ignore_contention:
        ms_a["gpu_contention_detected"] = False
        if ms_b is not None:
            ms_b["gpu_contention_detected"] = False
    agg_a = aggregate_trials(trials_a, contexts, args.target_tps, ms_a)
    parity_report = None
    if args.parity_baseline_json and trials_a:
        base_doc = json.loads(open(args.parity_baseline_json, "r", encoding="utf-8").read())
        base_trials = base_doc.get("trials") or (base_doc.get("a") or {}).get("trials") or []
        if base_trials:
            parity_report = compare_parity_trials(base_trials[0]["turns"], trials_a[0]["turns"])
            if args.require_exact_parity and not parity_report["all_exact"]:
                agg_a["correctness_ok"] = False
                agg_a["gate_verdict"] = "FAIL_PARITY_MISMATCH"

    res_a = {
        "schema_version": 1,
        "label": args.label_a,
        "git_ref": args.git_ref,
        "target_url": args.url,
        "config": {
            "contexts": contexts,
            "decode_tokens": args.decode_tokens,
            "tool_max_tokens": args.tool_max_tokens,
            "trials": args.trials,
            "temperature": args.temperature,
            "seed": args.seed,
            "target_tps": args.target_tps,
            "keep_alive": args.keep_alive,
            "reasoning_effort": args.reasoning_effort,
            "workload": args.workload,
        },
        "machine_state": ms_a,
        "trials": trials_a,
        "aggregate": agg_a,
        "parity_report": parity_report,
    }

    if args.compare_url and ms_b is not None:
        agg_b = aggregate_trials(trials_b, contexts, args.target_tps, ms_b)
        res_b = {
            "schema_version": 1,
            "label": args.label_b,
            "target_url": args.compare_url,
            "config": res_a["config"],
            "machine_state": ms_b,
            "trials": trials_b,
            "aggregate": agg_b,
        }
        payload_out: Any = {"a": res_a, "b": res_b}
        md_report = (
            format_compare_report(res_a, res_b, args.label_a, args.label_b)
            + "\n"
            + format_markdown_report(res_a)
            + "\n"
            + format_markdown_report(res_b)
        )
    else:
        payload_out = res_a
        md_report = format_markdown_report(res_a)

    if args.output_json:
        out_dir = os.path.dirname(os.path.abspath(args.output_json))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as fh:
            json.dump(payload_out, fh, indent=2)

    if args.output_md:
        out_dir = os.path.dirname(os.path.abspath(args.output_md))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.output_md, "w", encoding="utf-8") as fh:
            fh.write(md_report)

    print(md_report, end="")
    if args.fail_on_gate:
        final_agg = agg_b if (args.compare_url and ms_b is not None) else agg_a
        if final_agg.get("gate_verdict") != "PASS_TARGET_TPS":
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
