import http.server
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List

HERE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE_DIR)
BENCH_DIR = os.path.join(REPO_ROOT, "bench") if os.path.isdir(os.path.join(REPO_ROOT, "bench")) else HERE_DIR
if BENCH_DIR not in sys.path:
    sys.path.insert(0, BENCH_DIR)

import dsh_agentic_bench as bench
import dsh_watch_corpus as corpus


class MockServerState:
    def __init__(self, corrupt_tool: bool = False, decode_tps: float = 128.5):
        self.corrupt_tool = corrupt_tool
        self.decode_tps = decode_tps
        self.req_count = 0
        self.total_prompt = 0
        self.total_cached = 0
        self.total_gen = 0
        self.last_prompt_tokens = 0


def make_handler(state: MockServerState) -> Any:
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/health":
                body = json.dumps({
                    "status": "ok",
                    "engine": "mlx-asm",
                    "model": "nemochonk-nano",
                    "quant": "Q8+MXFP4",
                    "mtp": True,
                    "n_draft": 3,
                    "max_ctx": 65536,
                    "device": "Mock M3 Ultra",
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/v1/models":
                body = json.dumps({
                    "object": "list",
                    "data": [{"id": "nemochonk-nano", "object": "model"}],
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/metrics":
                body = (
                    f"mlxasm_requests_total {state.req_count}\n"
                    f"mlxasm_prompt_tokens_total {state.total_prompt}\n"
                    f"mlxasm_cached_tokens_total {state.total_cached}\n"
                    f"mlxasm_generated_tokens_total {state.total_gen}\n"
                    f"mlxasm_last_prefill_tps 1450.00\n"
                    f"mlxasm_last_decode_tps {state.decode_tps:.2f}\n"
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            req = json.loads(raw.decode("utf-8"))
            msgs = req.get("messages") or []
            total_chars = sum(len(json.dumps(m)) for m in msgs) + len(json.dumps(req.get("tools") or []))
            prompt_toks = max(10, int(total_chars / 2.65))

            is_flush = len(msgs) == 1 and msgs[0].get("content") == "Reply with OK."
            if is_flush:
                state.last_prompt_tokens = 0
                cached = 0
                gen_toks = 1
            else:
                cached = state.last_prompt_tokens if state.last_prompt_tokens > 0 and state.last_prompt_tokens < prompt_toks else 0
                state.last_prompt_tokens = prompt_toks
                gen_toks = 96

            state.req_count += 1
            state.total_prompt += prompt_toks
            state.total_cached += cached
            state.total_gen += gen_toks

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()

            if is_flush:
                evt = {
                    "id": "cmpl-flush",
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": "OK"}, "finish_reason": None}],
                }
                self.wfile.write(f"data: {json.dumps(evt)}\n\n".encode("utf-8"))
                fin = {
                    "id": "cmpl-flush",
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": prompt_toks, "completion_tokens": 1, "total_tokens": prompt_toks + 1, "prompt_tokens_details": {"cached_tokens": 0}},
                    "mlx_asm_stats": {"prompt_tokens": prompt_toks, "cached_tokens": 0, "gen_tokens": 1, "prefill_tps": 900.0, "decode_tps": state.decode_tps, "accept_rate": 65.0},
                }
                self.wfile.write(f"data: {json.dumps(fin)}\n\ndata: [DONE]\n\n".encode("utf-8"))
                self.wfile.flush()
                return

            last_user = str(msgs[-1].get("content", ""))
            is_tool_turn = "issue ONLY the" in last_user
            self.wfile.write(
                (
                    "data: "
                    + json.dumps({
                        "id": "cmpl-1",
                        "object": "chat.completion.chunk",
                        "choices": [{"index": 0, "delta": {"role": "assistant", "reasoning_content": "Verifying Caliber HT-01 optical and mechanical parameters."}, "finish_reason": None}],
                    })
                    + "\n\n"
                ).encode("utf-8")
            )
            self.wfile.flush()
            time.sleep(0.01)

            if is_tool_turn:
                if "web_search" in last_user:
                    tname = "web_search_arcall_262d05_0\" type=\"string\" \"unused\":null}" if state.corrupt_tool else "web_search"
                    targs = json.dumps({"queries": ["three.js r168 MeshPhysicalMaterial ior dispersion sapphire", "three.js clearcoat watch crystal"]})
                elif "bash" in last_user:
                    tname = "bash"
                    targs = json.dumps({"description": "Run TypeScript check and kinematics tests", "command": "npx tsc --noEmit && npm run test:kinematics", "workdir": "/workspace/horology-tourbillon-3d"})
                elif "edit" in last_user:
                    tname = "edit"
                    targs = json.dumps({"file_path": "src/watch/tourbillonCage.ts", "old_string": "return this.params.impulseTorqueNm * -1.0;", "new_string": "return this.params.impulseTorqueNm * 1.0;"})
                else:
                    tname = "write"
                    targs = json.dumps({"file_path": "src/watch/chronoConfig.ts", "content": "export interface ChronoSpec { readonly beatHz: number; }\nexport const HT01_CHRONO_SPEC: ChronoSpec = { beatHz: 4.0 };\n"})
                mid = max(1, len(targs) // 2)
                tc_id = f"aB3dE5fG{state.req_count % 10}"
                self.wfile.write(
                    (
                        "data: "
                        + json.dumps({
                            "id": "cmpl-1",
                            "object": "chat.completion.chunk",
                            "choices": [{
                                "index": 0,
                                "delta": {
                                    "tool_calls": [{
                                        "index": 0,
                                        "id": tc_id,
                                        "type": "function",
                                        "function": {"name": tname, "arguments": targs[:mid]},
                                    }]
                                },
                                "finish_reason": None,
                            }],
                        })
                        + "\n\n"
                    ).encode("utf-8")
                )
                self.wfile.flush()
                time.sleep(0.005)
                self.wfile.write(
                    (
                        "data: "
                        + json.dumps({
                            "id": "cmpl-1",
                            "object": "chat.completion.chunk",
                            "choices": [{
                                "index": 0,
                                "delta": {
                                    "tool_calls": [{
                                        "index": 0,
                                        "function": {"arguments": targs[mid:]},
                                    }]
                                },
                                "finish_reason": None,
                            }],
                        })
                        + "\n\n"
                    ).encode("utf-8")
                )
                finish = "tool_calls"
            else:
                code_chunks = [
                    "import * as THREE from 'three';\n",
                    "export interface EscapementState { readonly angleRad: number; readonly ior: number; }\n",
                    "export class TourbillonKinematicsEngine {\n",
                    "  public readonly mat = new THREE.MeshPhysicalMaterial({ ior: 1.77, dispersion: 0.018 });\n",
                    "  public readonly GUILLOCHE_DIAL_FRAGMENT = 'uniform float uExposure; varying vec3 vN; void main() { gl_FragColor = vec4(vN, 1.0); }';\n",
                    "  public reset(): void { void this.mat; }\n",
                    "  public dispose(): void { this.mat.dispose(); }\n",
                    "}\n",
                    "export function createWatchMaterialLibrary() { return null; }\n",
                    "export function disposeWatchMaterialLibrary() { return; }\n",
                    "export function createGuillocheUniforms() { return { uExposure: { value: 1.0 } }; }\n",
                    "export const useWatchStore = { lastSplitLapSec: 0.0, chronographElapsedSec: 0.0, recordSplitLap: () => {} };\n",
                ]
                for ch in code_chunks:
                    time.sleep(0.005)
                    self.wfile.write(
                        (
                            "data: "
                            + json.dumps({
                                "id": "cmpl-1",
                                "object": "chat.completion.chunk",
                                "choices": [{"index": 0, "delta": {"content": ch}, "finish_reason": None}],
                            })
                            + "\n\n"
                        ).encode("utf-8")
                    )
                    self.wfile.flush()
                finish = "stop"

            fin = {
                "id": "cmpl-1",
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
                "usage": {
                    "prompt_tokens": prompt_toks,
                    "completion_tokens": gen_toks,
                    "total_tokens": prompt_toks + gen_toks,
                    "prompt_tokens_details": {"cached_tokens": cached},
                },
                "mlx_asm_stats": {
                    "prompt_tokens": prompt_toks,
                    "cached_tokens": cached,
                    "gen_tokens": gen_toks,
                    "prefill_tps": 1620.0,
                    "decode_tps": state.decode_tps,
                    "accept_rate": 72.4,
                },
            }
            self.wfile.write(f"data: {json.dumps(fin)}\n\ndata: [DONE]\n\n".encode("utf-8"))
            self.wfile.flush()

    return Handler


def test_validators() -> None:
    ok, errs, parsed = bench.validate_tool_calls(
        [{
            "id": "call_1",
            "type": "function",
            "function": {
                "name": "web_search_arcall_262d05_0\" type=\"string\" \"unused\":null}",
                "arguments": "{\"queries\":[\"three.js sapphire\"]}",
            },
        }],
        ["web_search"],
        True,
    )
    assert not ok
    assert any("corrupt_tool_name_pattern" in e for e in errs)
    assert not parsed

    ok2, errs2, parsed2 = bench.validate_tool_calls(
        [{
            "id": "call_2",
            "type": "function",
            "function": {
                "name": "web_search",
                "arguments": "{\"queries\":[\"three.js sapphire ior\"]}",
            },
        }],
        ["web_search"],
        True,
    )
    assert ok2 and not errs2 and len(parsed2) == 1

    leaks = bench.detect_tag_leaks("thinking", "code [TOOL_CALLS] leak", [])
    assert leaks == ["content:[TOOL_CALLS]"]

    rep_ok, rep_errs = bench.validate_code_output(
        "\n".join(["const sameLineRepeated = 123456789;"] * 30),
        "",
        200,
        ["const"],
    )
    assert not rep_ok and any("repetition" in e for e in rep_errs)


def test_end_to_end_mock() -> None:
    st_clean = MockServerState(corrupt_tool=False, decode_tps=132.4)
    srv_clean = http.server.ThreadingHTTPServer(("127.0.0.1", 0), make_handler(st_clean))
    port_clean = srv_clean.server_address[1]
    th_clean = threading.Thread(target=srv_clean.serve_forever, daemon=True)
    th_clean.start()

    st_bad = MockServerState(corrupt_tool=True, decode_tps=48.0)
    srv_bad = http.server.ThreadingHTTPServer(("127.0.0.1", 0), make_handler(st_bad))
    port_bad = srv_bad.server_address[1]
    th_bad = threading.Thread(target=srv_bad.serve_forever, daemon=True)
    th_bad.start()

    try:
        with tempfile.TemporaryDirectory() as tmpd:
            out_json = os.path.join(tmpd, "clean.json")
            out_md = os.path.join(tmpd, "clean.md")
            lock_dir = os.path.join(tmpd, "test.lock")
            proc = subprocess.run(
                [
                    sys.executable,
                    os.path.join(BENCH_DIR, "dsh_agentic_bench.py"),
                    "--url", f"http://127.0.0.1:{port_clean}",
                    "--contexts", "8k,16k,32k,48k",
                    "--trials", "2",
                    "--target-tps", "100.0",
                    "--lock-dir", lock_dir,
                    "--ignore-contention",
                    "--save-outputs",
                    "--output-json", out_json,
                    "--output-md", out_md,
                    "--quiet",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )
            assert proc.returncode == 0, proc.stderr.decode()
            assert not os.path.exists(lock_dir)
            data = json.loads(open(out_json, "r", encoding="utf-8").read())
            agg = data["aggregate"]
            assert agg["gate_verdict"] == "PASS_TARGET_TPS", agg
            assert agg["tool_valid_total"] == 8 and agg["tool_total"] == 8
            assert agg["tag_leaks_total"] == 0
            assert agg["work_verified"] is True
            assert agg["warm_cache_hit_overall_median_pct"] > 90.0
            assert agg["steady_decode_floor_16k_48k_server_tps"] == 132.4

            par_json = os.path.join(tmpd, "parity.json")
            proc_par = subprocess.run(
                [
                    sys.executable,
                    os.path.join(BENCH_DIR, "dsh_agentic_bench.py"),
                    "--url", f"http://127.0.0.1:{port_clean}",
                    "--contexts", "8k,16k,32k,48k",
                    "--trials", "1",
                    "--target-tps", "100.0",
                    "--lock-dir", "",
                    "--ignore-contention",
                    "--keep-alive",
                    "--parity-baseline-json", out_json,
                    "--require-exact-parity",
                    "--fail-on-gate",
                    "--output-json", par_json,
                    "--quiet",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )
            assert proc_par.returncode == 0, proc_par.stderr.decode()
            par_data = json.loads(open(par_json, "r", encoding="utf-8").read())
            assert par_data["parity_report"]["all_exact"] is True
            assert par_data["parity_report"]["exact_match_turns"] == 8

            st_drift = MockServerState(corrupt_tool=False, decode_tps=215.0)
            srv_drift = http.server.ThreadingHTTPServer(("127.0.0.1", 0), make_handler(st_drift))
            port_drift = srv_drift.server_address[1]
            threading.Thread(target=srv_drift.serve_forever, daemon=True).start()
            try:
                fake_base = json.loads(open(out_json, "r", encoding="utf-8").read())
                fake_base["trials"][0]["turns"][1]["output_sha256"] = "0" * 64
                fake_base["trials"][0]["turns"][1]["full_content"] = "drifted"
                fake_base_path = os.path.join(tmpd, "fake_base.json")
                open(fake_base_path, "w", encoding="utf-8").write(json.dumps(fake_base))
                drift_json = os.path.join(tmpd, "drift.json")
                proc_drift = subprocess.run(
                    [
                        sys.executable,
                        os.path.join(BENCH_DIR, "dsh_agentic_bench.py"),
                        "--url", f"http://127.0.0.1:{port_drift}",
                        "--contexts", "8k",
                        "--trials", "1",
                        "--target-tps", "200.0",
                        "--lock-dir", "",
                        "--ignore-contention",
                        "--parity-baseline-json", fake_base_path,
                        "--require-exact-parity",
                        "--fail-on-gate",
                        "--output-json", drift_json,
                        "--quiet",
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    check=False,
                )
                assert proc_drift.returncode == 1
                drift_data = json.loads(open(drift_json, "r", encoding="utf-8").read())
                assert drift_data["aggregate"]["gate_verdict"] == "FAIL_PARITY_MISMATCH"
            finally:
                srv_drift.shutdown()

            bad_json = os.path.join(tmpd, "bad.json")
            proc_bad = subprocess.run(
                [
                    sys.executable,
                    os.path.join(BENCH_DIR, "dsh_agentic_bench.py"),
                    "--url", f"http://127.0.0.1:{port_bad}",
                    "--contexts", "8k",
                    "--trials", "1",
                    "--lock-dir", "",
                    "--ignore-contention",
                    "--fail-on-gate",
                    "--output-json", bad_json,
                    "--quiet",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )
            assert proc_bad.returncode == 1
            bad_data = json.loads(open(bad_json, "r", encoding="utf-8").read())
            assert bad_data["aggregate"]["gate_verdict"] == "FAIL_CORRECTNESS"
            assert bad_data["aggregate"]["tool_valid_total"] == 0

            ab_json = os.path.join(tmpd, "ab.json")
            proc_ab = subprocess.run(
                [
                    sys.executable,
                    os.path.join(BENCH_DIR, "dsh_agentic_bench.py"),
                    "--url", f"http://127.0.0.1:{port_bad}",
                    "--compare-url", f"http://127.0.0.1:{port_clean}",
                    "--label-a", "base",
                    "--label-b", "opt",
                    "--contexts", "8k,16k",
                    "--trials", "2",
                    "--lock-dir", "",
                    "--ignore-contention",
                    "--fail-on-gate",
                    "--output-json", ab_json,
                    "--quiet",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )
            assert proc_ab.returncode == 0, proc_ab.stderr.decode()
            ab_data = json.loads(open(ab_json, "r", encoding="utf-8").read())
            assert ab_data["b"]["aggregate"]["gate_verdict"] == "PASS_TARGET_TPS"
    finally:
        srv_clean.shutdown()
        srv_bad.shutdown()


def main() -> int:
    assert len(corpus.build_watch_project_files()) >= 35
    test_validators()
    test_end_to_end_mock()
    print("ALL_DSH_BENCH_TESTS_PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
