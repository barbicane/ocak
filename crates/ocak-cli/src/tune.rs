//! `ocak tune`: empirical model-backed hardware calibration generating `exact`, `balanced`, and
//! `turbo` profiles in `<models-dir>/ocak-profiles.ini`.
//!
//! Each candidate configuration runs in a clean child subprocess (`ocak tune-probe`, hidden) so
//! `ocak-vk` and `ocak-engine` process-global `OnceLock` settings never bleed across trials and
//! VRAM/RAM measurements stay completely isolated.

use crate::profiles::{canonical_model_id, format_ctx_tag, format_env_snippets, ProfileEntry, ProfileMeta, ProfileStore, TuneProfile};
use anyhow::{bail, Context, Result};
use ocak_engine::fit::{self, FreeMem, Verdict};
use ocak_engine::{BackendKind, EngineOptions, GenRequest, NativeEngine, SamplerParams};
use ocak_gguf::GgufFile;
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap};
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const PROBE_SENTINEL: &str = "OCAK_TUNE_JSON:";

/// Every `OCAK_*` variable explored by `ocak tune`. All of them are stripped from the child
/// probe's environment before injecting a candidate's exact overrides so shell state cannot skew
/// benchmark comparisons.
const MANAGED_TUNING_VARS: &[&str] = &[
    "OCAK_PROFILE",
    "OCAK_KV_QUANT",
    "OCAK_EXPERT_DISK_CACHE",
    "OCAK_EXPERT_DIRECT_IO",
    "OCAK_EXPERT_PREFILL_DIRECT_IO",
    "OCAK_EXPERT_SIDECAR",
    "OCAK_EXPERT_CACHE",
    "OCAK_RBA_KV",
    "OCAK_RBA_COLD",
    "OCAK_RBA_DIRECT_IO",
    "OCAK_QWEN4_IDX_F16",
    "OCAK_QWEN4_PB",
    "OCAK_QWEN4_MTP",
    "OCAK_QWEN4_MTP_CACHE",
    "OCAK_QWEN4_GROW",
    "OCAK_MTP_DRAFTS",
    "OCAK_MTP_EXPERT_K_ACTIVE",
    "OCAK_MTP_CACHE_ROUTE_BIAS",
    "OCAK_CACHE_ROUTE_BIAS",
    "OCAK_MISS_SKIP_THRESH",
    "OCAK_EXPERT_K_ACTIVE",
    "OCAK_EXPERT_K_ACTIVE_MIN_LAYER",
    "OCAK_EXPERT_L3_PRUNE_THRESH",
    "OCAK_ATTN_ROWS",
    "OCAK_QMM_COOPMAT",
    "OCAK_QMM_TN16",
    "OCAK_CPU_FFN",
    "OCAK_PREFILL_Q256",
];

pub struct TuneOpts {
    pub model: Option<String>,
    pub models_dir: PathBuf,
    pub ctxs: Vec<usize>,
    pub backend: BackendKind,
    pub allow_disk_write: bool,
    pub profiles: Vec<TuneProfile>,
    pub prompt_tokens: Option<usize>,
    pub decode_tokens: usize,
    pub dry_run: bool,
    pub print_env: bool,
    pub show: bool,
    pub show_profile: Option<TuneProfile>,
    pub timeout_secs: u64,
}

pub struct ProbeOpts {
    pub model: PathBuf,
    pub ctx: usize,
    pub prompt_tokens: usize,
    pub decode_tokens: usize,
    pub backend: BackendKind,
}

#[derive(Debug, Clone)]
struct ProbeResult {
    ok: bool,
    load_ms: f64,
    actual_ctx: usize,
    kv_capacity: usize,
    prefill_tps: f64,
    decode_tps: f64,
    mtp_accepted: usize,
    mtp_drafted: usize,
    tokens: Vec<u32>,
    avail_ram_mb: u64,
    error: Option<String>,
}

/// Model + hardware metadata gathered once (header-only, < 0.2 s) to prune irrelevant candidates.
#[derive(Debug, Clone)]
struct TuneContext {
    arch: String,
    file_bytes: u64,
    ctx: usize,
    is_moe: bool,
    spills_vram: bool,
    has_mtp: bool,
    has_sidecar: bool,
    supports_kv_quant: bool,
    vram_bytes: u64,
    is_apu: bool,
    is_amd: bool,
    is_nvidia: bool,
    is_rdna4: bool,
    is_windows: bool,
    backend: BackendKind,
    allow_disk_write: bool,
}

#[derive(Debug, Clone)]
struct Candidate {
    label: String,
    vars: BTreeMap<String, String>,
}

/// Deterministic realistic mixed code + technical prose prompt (~`target_tokens` tokens) ending
/// with a concrete analytical question so greedy decode exercises real MoE routing and realistic
/// MTP acceptance (unlike trivial `"Counting: 1, 2, 3..."` sequences).
fn build_tune_prompt(target_tokens: usize) -> String {
    let mut s = String::from("You are reviewing a systems architecture document and Rust code snippets for a local inference engine.\n\n");
    // ~45 tokens per block on Qwen/Llama BPE tokenizers; add enough blocks to cover `target_tokens`
    // and let the probe trim to an exact token count if needed.
    let blocks = (target_tokens / 42).max(4) + 2;
    for i in 0..blocks {
        let stage = match i % 4 {
            0 => "scheduler",
            1 => "kv_pager",
            2 => "vulkan_dispatch",
            _ => "disk_cache",
        };
        let _ = std::fmt::Write::write_fmt(
            &mut s,
            format_args!(
                "### Module {i:03} ({stage})\n```rust\npub fn step_{i}(acc: u64, lane: u32) -> u64 {{ \
                 let m = acc.wrapping_mul(0x9e3779b97f4a7c15).rotate_left({}); m ^ ((lane as u64) << {}) }}\n```\n\
                 Latency target: {} us, queue depth: {}, checksum: 0x{:08x}.\n\n",
                (i % 29) + 1,
                (i % 13) + 3,
                12 + (i % 19) * 3,
                8 + (i % 24),
                (i as u32).wrapping_mul(2654435761),
            ),
        );
    }
    s.push_str(
        "Summarize in three concise bullet points the main bottlenecks between the scheduler, kv_pager, and disk_cache modules, and write a 4-line Rust helper that computes their combined latency budget:\n",
    );
    s
}

/// Hidden child probe executed by `ocak tune` in an isolated subprocess.
pub fn run_probe(opts: ProbeOpts) -> Result<()> {
    let t0 = Instant::now();
    let kv_pages = (opts.ctx.div_ceil(16) + 16).max(128);
    let eng_res = NativeEngine::load(
        &opts.model,
        EngineOptions {
            backend: opts.backend,
            max_ctx: opts.ctx,
            kv_pages,
        },
    );
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let mut eng = match eng_res {
        Ok(e) => e,
        Err(e) => {
            emit_probe_json(&json!({
                "ok": false,
                "load_ms": load_ms,
                "error": e.to_string(),
            }));
            return Ok(());
        }
    };

    // Generate `warmup` extra tokens before measuring steady-state decode so cold L1 expert caches
    // and GPU clocks settle before timing (matching real chat/agent sessions).
    let warmup = if opts.decode_tokens >= 32 { 16usize } else { 0usize };
    let total_decode = opts.decode_tokens + warmup;

    // Trim synthetic prompt to near `opts.prompt_tokens` characters/tokens so prefill length stays
    // consistent across models while guaranteeing it fits inside `opts.ctx - total_decode - 32`.
    let raw_prompt = build_tune_prompt(opts.prompt_tokens);
    let max_prompt = opts.ctx.saturating_sub(total_decode + 32).max(64);
    let want_prompt = opts.prompt_tokens.min(max_prompt);
    let prompt = trim_prompt_to_tokens(&eng, &raw_prompt, want_prompt);

    let mut tok_times: Vec<Instant> = Vec::with_capacity(total_decode);
    let gr = match eng.generate(
        &GenRequest {
            prompt: prompt.as_str().into(),
            parse_special: false,
            max_tokens: total_decode,
            sampler: SamplerParams::greedy(),
            stop: Vec::new(),
            json_mode: false,
            json_schema: None,
            forced_call: None,
            logprobs: None,
            thinking: None,
            images: Vec::new(),
            hiddens: None,
            call_tokens: None,
        },
        |_, _| {
            tok_times.push(Instant::now());
            true
        },
    ) {
        Ok(g) => g,
        Err(e) => {
            emit_probe_json(&json!({
                "ok": false,
                "load_ms": load_ms,
                "error": e.to_string(),
            }));
            return Ok(());
        }
    };

    let decode_tps = steady_decode_tps(&tok_times, warmup).unwrap_or(gr.timings.predicted_per_second);
    let avail_ram_mb = ocak_sysfs::amdgpu::host_memory().available_bytes >> 20;
    emit_probe_json(&json!({
        "ok": true,
        "load_ms": load_ms,
        "actual_ctx": eng.max_ctx(),
        "kv_capacity": eng.kv_capacity(),
        "prompt_n": gr.timings.prompt_n,
        "decode_n": gr.timings.predicted_n,
        "prefill_tps": gr.timings.prompt_per_second,
        "decode_tps": decode_tps,
        "mtp_accepted": gr.timings.mtp_accepted,
        "mtp_drafted": gr.timings.mtp_drafted,
        "tokens": gr.tokens,
        "avail_ram_mb": avail_ram_mb,
        "error": Value::Null,
    }));
    Ok(())
}

/// Steady-state decode speed (tok/s) excluding the first `>= warmup` tokens, aligned to an exact
/// decode/MTP verify-step boundary (the last token right before a `> 1 ms` inter-token gap) so
/// multi-token MTP bursts never skew the boundary.
fn steady_decode_tps(tok_times: &[Instant], warmup: usize) -> Option<f64> {
    if warmup == 0 || tok_times.len() <= warmup + 16 {
        return None;
    }
    let last = tok_times.len() - 1;
    let mut start_idx = None;
    for i in warmup..last {
        if tok_times[i + 1].duration_since(tok_times[i]) > Duration::from_millis(1) {
            start_idx = Some(i);
            break;
        }
    }
    let i0 = start_idx?;
    let n_toks = last.saturating_sub(i0);
    if n_toks < 16 {
        return None;
    }
    let secs = tok_times[last].duration_since(tok_times[i0]).as_secs_f64();
    if secs < 0.05 {
        return None;
    }
    Some(n_toks as f64 / secs)
}

fn trim_prompt_to_tokens(eng: &NativeEngine, text: &str, want: usize) -> String {
    let toks = eng.tokenizer.encode(text, false, false);
    if toks.len() <= want {
        return text.to_string();
    }
    // Keep the opening intro, trim middle module blocks proportionally, and keep the closing question.
    let tail_marker = "Summarize in three concise bullet points";
    let (head, tail) = match text.rfind(tail_marker) {
        Some(idx) => (&text[..idx], &text[idx..]),
        None => (text, ""),
    };
    let tail_toks = eng.tokenizer.encode(tail, false, false).len();
    let head_budget = want.saturating_sub(tail_toks + 4).max(32);
    let head_toks = eng.tokenizer.encode(head, false, false).len().max(1);
    let ratio = (head_budget as f64 / head_toks as f64).clamp(0.05, 1.0);
    let mut cut = ((head.len() as f64) * ratio) as usize;
    while cut > 0 && !head.is_char_boundary(cut) {
        cut -= 1;
    }
    if let Some(nl) = head[..cut].rfind('\n') {
        cut = nl + 1;
    }
    format!("{}\n{}", &head[..cut], tail)
}

fn emit_probe_json(v: &Value) {
    println!("{PROBE_SENTINEL}{v}");
    let _ = std::io::stdout().flush();
}

fn parse_probe_output(stdout: &str, stderr: &str, success: bool) -> ProbeResult {
    for line in stdout.lines().rev() {
        if let Some(raw) = line.strip_prefix(PROBE_SENTINEL) {
            if let Ok(v) = serde_json::from_str::<Value>(raw) {
                let ok = v.get("ok").and_then(Value::as_bool).unwrap_or(false);
                let tokens = v
                    .get("tokens")
                    .and_then(Value::as_array)
                    .map(|arr| arr.iter().filter_map(|x| x.as_u64().map(|n| n as u32)).collect())
                    .unwrap_or_default();
                return ProbeResult {
                    ok,
                    load_ms: v.get("load_ms").and_then(Value::as_f64).unwrap_or(0.0),
                    actual_ctx: v.get("actual_ctx").and_then(Value::as_u64).unwrap_or(0) as usize,
                    kv_capacity: v.get("kv_capacity").and_then(Value::as_u64).unwrap_or(0) as usize,
                    prefill_tps: v.get("prefill_tps").and_then(Value::as_f64).unwrap_or(0.0),
                    decode_tps: v.get("decode_tps").and_then(Value::as_f64).unwrap_or(0.0),
                    mtp_accepted: v.get("mtp_accepted").and_then(Value::as_u64).unwrap_or(0) as usize,
                    mtp_drafted: v.get("mtp_drafted").and_then(Value::as_u64).unwrap_or(0) as usize,
                    tokens,
                    avail_ram_mb: v.get("avail_ram_mb").and_then(Value::as_u64).unwrap_or(0),
                    error: v.get("error").and_then(Value::as_str).map(String::from),
                };
            }
        }
    }
    let last_err = stderr.lines().rev().find(|l| !l.trim().is_empty()).unwrap_or(if success {
        "missing probe output"
    } else {
        "probe process crashed"
    });
    ProbeResult {
        ok: false,
        load_ms: 0.0,
        actual_ctx: 0,
        kv_capacity: 0,
        prefill_tps: 0.0,
        decode_tps: 0.0,
        mtp_accepted: 0,
        mtp_drafted: 0,
        tokens: Vec::new(),
        avail_ram_mb: 0,
        error: Some(last_err.to_string()),
    }
}

/// Weighted chat/agent turn throughput (higher is better): models a realistic prefix-cached turn of
/// `prompt_tokens.clamp(64, 4096)` newly prefilled tokens + 256 decode tokens. Capping the prefill
/// term at 4096 keeps decode meaningful even when calibrating with 20K+ sparse-RBA probe prompts.
pub fn turn_score(prompt_tokens: usize, prefill_tps: f64, decode_tps: f64) -> f64 {
    if prefill_tps <= 0.0 || decode_tps <= 0.0 {
        return 0.0;
    }
    const REPLY_TOKENS: f64 = 256.0;
    const MAX_TURN_PREFILL: usize = 4096;
    let p = prompt_tokens.clamp(64, MAX_TURN_PREFILL) as f64;
    let turn_s = (p / prefill_tps) + (REPLY_TOKENS / decode_tps);
    (p + REPLY_TOKENS) / turn_s
}

/// True when every variable in `vars` affects decode only (never prefill), such as MTP draft
/// depth or MTP-only drafter routing. Judging decode-only candidates on `decode_tps` prevents
/// random prefill jitter on long prompts from electing a slower-decode setting.
fn is_decode_only_candidate(vars: &BTreeMap<String, String>) -> bool {
    !vars.is_empty()
        && vars.keys().all(|k| {
            matches!(
                k.as_str(),
                "OCAK_MTP_DRAFTS" | "OCAK_MTP_EXPERT_K_ACTIVE" | "OCAK_MTP_CACHE_ROUTE_BIAS"
            )
        })
}

/// Detects degenerate single-token or 2-token repetition loops (a sign of broken KV/pruning).
pub fn is_degenerate_output(tokens: &[u32]) -> bool {
    if tokens.len() < 12 {
        return tokens.is_empty();
    }
    let mut max_run = 1usize;
    let mut cur = 1usize;
    for w in tokens.windows(2) {
        if w[0] == w[1] {
            cur += 1;
            max_run = max_run.max(cur);
        } else {
            cur = 1;
        }
    }
    if max_run >= 10 {
        return true;
    }
    // Check 2-token ping-pong loop over the last 16 tokens.
    let tail = &tokens[tokens.len().saturating_sub(16)..];
    if tail.len() >= 12 {
        let a = tail[0];
        let b = tail[1];
        if tail.chunks(2).all(|c| c[0] == a && (c.len() == 1 || c[1] == b)) {
            return true;
        }
    }
    false
}

/// Normalized Longest Common Subsequence (LCS) similarity between candidate and baseline greedy
/// token sequences (`0.0..=1.0`). Unlike raw positional zip, LCS handles 1-token insertion/spacing
/// shifts cleanly without collapsing to `0%` on nearly identical continuations.
pub fn token_agreement(base: &[u32], cand: &[u32]) -> f64 {
    let n = base.len();
    let m = cand.len();
    if n == 0 || m == 0 {
        return 0.0;
    }
    let mut prev = vec![0usize; m + 1];
    let mut curr = vec![0usize; m + 1];
    for &a in base {
        for (j, &b) in cand.iter().enumerate() {
            curr[j + 1] = if a == b { prev[j] + 1 } else { prev[j + 1].max(curr[j]) };
        }
        std::mem::swap(&mut prev, &mut curr);
        curr.fill(0);
    }
    prev[m] as f64 / n.max(m) as f64
}

fn has_mtp_for_model(g: &GgufFile, arch: &str) -> bool {
    if std::env::var("OCAK_DISABLE_MTP").is_ok_and(|v| v != "0") {
        return false;
    }
    if std::env::var_os("OCAK_MTP_FROM").is_some() || std::env::var_os("OCAK_MTP_MODEL").is_some() {
        return true;
    }
    // Embedded MTP/NextN block: `block_count` includes `nextn_predict_layers` trailing blocks
    // (matches `qwen4_exec::has_embedded_mtp`, `mtp::MtpDrafter::try_load`, and `xing_exec`).
    if let (Some(bc), Some(nextn)) = (g.arch_u64("block_count"), g.arch_u64("nextn_predict_layers")) {
        if nextn >= 1
            && bc >= nextn
            && (g.tensor(&format!("blk.{}.nextn.eh_proj.weight", bc - 1)).is_some()
                || g.tensor(&format!("blk.{}.nextn.eh_proj.weight", bc - nextn)).is_some())
        {
            return true;
        }
    }
    if g.tensor("mtp.fc.weight").is_some() || g.tensor("nextn.eh_proj.weight").is_some() {
        return true;
    }
    // Sibling `mtp-<file>` next to the path or canonicalized symlink target.
    for path in [Some(g.path.clone()), std::fs::canonicalize(&g.path).ok()].into_iter().flatten() {
        if let (Some(dir), Some(fname)) = (path.parent(), path.file_name().and_then(|s| s.to_str())) {
            if dir.join(format!("mtp-{fname}")).is_file() {
                return true;
            }
            if let Some((prefix, _, _)) = ocak_gguf::split_name(&path) {
                if dir.join(format!("mtp-{prefix}.gguf")).is_file() {
                    return true;
                }
            }
            if arch == "nemochonk" {
                if let Ok(rd) = std::fs::read_dir(dir) {
                    for ent in rd.flatten() {
                        if let Some(n) = ent.file_name().to_str() {
                            let nl = n.to_ascii_lowercase();
                            if nl.starts_with("mtp-") && nl.contains("nemochonk") && nl.ends_with(".gguf") {
                                return true;
                            }
                        }
                    }
                }
            }
        }
    }
    false
}

fn has_ocak_exp_magic(path: &std::path::Path) -> bool {
    use std::io::Read;
    let Ok(mut f) = std::fs::File::open(path) else {
        return false;
    };
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic).is_ok() && &magic == b"OCAKEXP1"
}

/// True when a verified `.ocak-exp` sidecar already exists beside `g` (either as a companion
/// `<model>.ocak-exp` or referenced via `ocak.experts_sidecar` on a split backbone GGUF).
fn has_sidecar_for_model(g: &GgufFile) -> bool {
    if let Some(sc_name) = g.get_str("ocak.experts_sidecar") {
        // Mirror `StrippedExpertManifest::from_gguf`: the sidecar must be a plain filename next to the backbone.
        if !sc_name.contains(['/', '\\', ':']) {
            let full = g.path.parent().unwrap_or_else(|| std::path::Path::new(".")).join(sc_name);
            if has_ocak_exp_magic(&full) {
                return true;
            }
        }
    }
    let mut os = g.path.as_os_str().to_os_string();
    os.push(".ocak-exp");
    has_ocak_exp_magic(std::path::Path::new(&os))
}

/// Generic `VkExec` / `HipExec` architectures (`!spec.custom_exec`) use the paged KV cache
/// (`OCAK_KV_QUANT`) and generic attention kernels (`OCAK_ATTN_ROWS`). Custom executors
/// (`qwen4exp`, `nemochonk`, `xing4_0`, `deepseek2`, `inkling2_loop`, etc.) manage their own KV
/// and attention shaders and ignore those variables.
fn is_generic_vk_arch(arch: &str) -> bool {
    ocak_engine::arch::arch_spec(arch).is_some_and(|s| !s.custom_exec)
}

fn supports_kv_quant(arch: &str) -> bool {
    is_generic_vk_arch(arch)
}

/// Builds the ordered coordinate-descent axes for `exact` (100% lossless knobs only).
fn plan_exact_axes(tc: &TuneContext) -> Vec<Vec<Candidate>> {
    let mut axes: Vec<Vec<Candidate>> = Vec::new();
    let is_vk = matches!(tc.backend, BackendKind::Vulkan);
    if !is_vk {
        return axes;
    }

    // Axis 1: MoE offload storage tier (`DiskCached` buffered vs direct I/O), UMA APU cache
    // toggle (avoiding redundant GTT->VRAM copies on unified memory), or dense CPU FFN.
    if tc.is_moe && tc.spills_vram && !tc.is_apu {
        let mut cands = Vec::new();
        let mut m_buf = BTreeMap::new();
        m_buf.insert("OCAK_EXPERT_DISK_CACHE".into(), "1".into());
        m_buf.insert("OCAK_EXPERT_DIRECT_IO".into(), "0".into());
        cands.push(Candidate {
            label: "disk-buf".into(),
            vars: m_buf,
        });
        let mut m_dio = BTreeMap::new();
        m_dio.insert("OCAK_EXPERT_DISK_CACHE".into(), "1".into());
        m_dio.insert("OCAK_EXPERT_DIRECT_IO".into(), "1".into());
        cands.push(Candidate {
            label: "disk-dio".into(),
            vars: m_dio,
        });
        axes.push(cands);
    } else if tc.is_moe && tc.is_apu && tc.arch == "qwen4exp" {
        let mut m_apu = BTreeMap::new();
        m_apu.insert("OCAK_EXPERT_CACHE".into(), "0".into());
        if tc.has_mtp {
            m_apu.insert("OCAK_QWEN4_MTP_CACHE".into(), "0".into());
        }
        axes.push(vec![Candidate {
            label: "apu-nocache".into(),
            vars: m_apu,
        }]);
    } else if !tc.is_moe && tc.spills_vram && !tc.is_apu {
        let mut m0 = BTreeMap::new();
        m0.insert("OCAK_CPU_FFN".into(), "0".into());
        let mut m1 = BTreeMap::new();
        m1.insert("OCAK_CPU_FFN".into(), "1".into());
        axes.push(vec![
            Candidate {
                label: "cpu-ffn-0".into(),
                vars: m0,
            },
            Candidate {
                label: "cpu-ffn-1".into(),
                vars: m1,
            },
        ]);
    }

    // Axis 2: Lossless Qwen4 RBA KV tier (`Off` vs `GTT` vs opt-in `NVMe` when `--allow-disk-write`).
    // On `<= 8.5 GiB` discrete GPUs, dense KV (`RBA_KV=0`) is only viable up to `64K` (`> 64K`
    // exceeds 5 GiB KV alone), so skip doomed `rba-off` probes at `128K+`.
    if tc.arch == "qwen4exp" && tc.ctx > 17_408 {
        let mut rba_cands = Vec::new();
        if !tc.is_apu {
            if tc.vram_bytes <= (17u64 << 29) {
                if tc.ctx <= 65_536 {
                    let mut m_off = BTreeMap::new();
                    m_off.insert("OCAK_RBA_KV".into(), "0".into());
                    rba_cands.push(Candidate {
                        label: "rba-off".into(),
                        vars: m_off,
                    });
                }
            } else {
                let mut m_gtt = BTreeMap::new();
                m_gtt.insert("OCAK_RBA_KV".into(), "1".into());
                m_gtt.insert("OCAK_RBA_COLD".into(), "gtt".into());
                rba_cands.push(Candidate {
                    label: "rba-gtt".into(),
                    vars: m_gtt,
                });
            }
        }
        // Phase 2 NVMe cold KV is 100% bit-exact lossless (same FP16 pages), strictly opt-in via
        // `--allow-disk-write` so SSDs stay read-only by default.
        if tc.allow_disk_write {
            let mut m_nvme = BTreeMap::new();
            m_nvme.insert("OCAK_RBA_KV".into(), "1".into());
            m_nvme.insert("OCAK_RBA_COLD".into(), "nvme".into());
            rba_cands.push(Candidate {
                label: "rba-nvme".into(),
                vars: m_nvme,
            });
        }
        if !rba_cands.is_empty() {
            axes.push(rba_cands);
        }
    }

    // Axis 3: Lossless MTP draft depth (1 vs 3 against default 2).
    if tc.has_mtp {
        let mut d1 = BTreeMap::new();
        d1.insert("OCAK_MTP_DRAFTS".into(), "1".into());
        let mut d3 = BTreeMap::new();
        d3.insert("OCAK_MTP_DRAFTS".into(), "3".into());
        axes.push(vec![
            Candidate {
                label: "mtp-1".into(),
                vars: d1,
            },
            Candidate {
                label: "mtp-3".into(),
                vars: d3,
            },
        ]);
    }

    // Axis 4: Qwen4 lossless MTP-only drafter routing speedup (strictly lossless because
    // target-model verify still validates every draft token against the full model).
    if tc.has_mtp && tc.arch == "qwen4exp" {
        let mut mf = BTreeMap::new();
        mf.insert("OCAK_MTP_EXPERT_K_ACTIVE".into(), "4".into());
        mf.insert("OCAK_MTP_CACHE_ROUTE_BIAS".into(), "0.5".into());
        axes.push(vec![Candidate {
            label: "mtp-fast".into(),
            vars: mf,
        }]);
    }

    // Axis 5: Hardware-specific lossless kernel knobs.
    let mut kern = Vec::new();
    if tc.is_nvidia || tc.is_rdna4 {
        let mut cm = BTreeMap::new();
        cm.insert("OCAK_QMM_COOPMAT".into(), "1".into());
        kern.push(Candidate {
            label: "coopmat".into(),
            vars: cm,
        });
    }
    if tc.is_moe && tc.spills_vram && !matches!(tc.arch.as_str(), "qwen4exp" | "nemochonk") {
        let mut ec = BTreeMap::new();
        ec.insert("OCAK_EXPERT_CACHE".into(), "40".into());
        kern.push(Candidate {
            label: "exp-cache-40".into(),
            vars: ec,
        });
    }
    if !kern.is_empty() {
        axes.push(kern);
    }

    axes
}

/// Builds the coordinate-descent axes for `balanced` (quasi-lossless KV/indexer compression, zero
/// expert pruning; NVMe cold KV only when `allow_disk_write` is explicitly enabled).
fn plan_balanced_axes(tc: &TuneContext) -> Vec<Vec<Candidate>> {
    let mut axes: Vec<Vec<Candidate>> = Vec::new();
    if !matches!(tc.backend, BackendKind::Vulkan) {
        return axes;
    }

    // Axis 1: Near-lossless KV quantization (protect tiny < 2.5 GiB outlier-key models from 4-bit K).
    if tc.supports_kv_quant {
        let mut kv_cands = Vec::new();
        let mut hk8 = BTreeMap::new();
        hk8.insert("OCAK_KV_QUANT".into(), "hk8v4".into());
        kv_cands.push(Candidate {
            label: "kv-hk8v4".into(),
            vars: hk8,
        });
        if tc.file_bytes >= 2_500_000_000 {
            let mut hq4 = BTreeMap::new();
            hq4.insert("OCAK_KV_QUANT".into(), "hq4".into());
            kv_cands.push(Candidate {
                label: "kv-hq4".into(),
                vars: hq4,
            });
        }
        axes.push(kv_cands);
    }

    // Axis 2: Qwen4 FP16 pooled indexer (halves pooled indexer VRAM at >= 32K).
    if tc.arch == "qwen4exp" && tc.ctx >= 32_768 {
        let mut f16 = BTreeMap::new();
        f16.insert("OCAK_QWEN4_IDX_F16".into(), "1".into());
        axes.push(vec![Candidate {
            label: "idx-f16".into(),
            vars: f16,
        }]);
    }

    axes
}

/// Ordered conservative fallback baselines attempted if `defaults` fails (e.g. VRAM/RAM OOM at
/// `256K-1M` context on 8 GiB VRAM / 16 GiB RAM). Respects `--allow-disk-write` strictly.
fn plan_baseline_fallbacks(tc: &TuneContext) -> Vec<Candidate> {
    let mut out = Vec::new();
    if !matches!(tc.backend, BackendKind::Vulkan) {
        return out;
    }
    if tc.is_moe && tc.spills_vram && !tc.is_apu {
        let mut m = BTreeMap::new();
        m.insert("OCAK_EXPERT_DISK_CACHE".into(), "1".into());
        m.insert("OCAK_EXPERT_DIRECT_IO".into(), "0".into());
        out.push(Candidate {
            label: "base-disk-buf".into(),
            vars: m.clone(),
        });
        if tc.arch == "qwen4exp" && tc.ctx >= 65_536 {
            let mut m16 = m.clone();
            m16.insert("OCAK_QWEN4_IDX_F16".into(), "1".into());
            out.push(Candidate {
                label: "base-disk-idx16".into(),
                vars: m16,
            });
        }
        if tc.allow_disk_write && tc.arch == "qwen4exp" && tc.ctx > 17_408 {
            let mut mn = m;
            mn.insert("OCAK_RBA_KV".into(), "1".into());
            mn.insert("OCAK_RBA_COLD".into(), "nvme".into());
            out.push(Candidate {
                label: "base-disk-nvme".into(),
                vars: mn.clone(),
            });
            if tc.ctx >= 65_536 {
                let mut mn16 = mn;
                mn16.insert("OCAK_QWEN4_IDX_F16".into(), "1".into());
                out.push(Candidate {
                    label: "base-disk-nvme-idx16".into(),
                    vars: mn16,
                });
            }
        }
    } else if tc.is_apu && tc.arch == "qwen4exp" {
        // First try read-only UMA fallback (`EXPERT_CACHE=0`, `QWEN4_MTP_CACHE=0`) so APUs with
        // small host RAM pools (e.g. 16 GiB carveout + 7.5 GiB RAM) recover cleanly without disk writes.
        let mut ma = BTreeMap::new();
        ma.insert("OCAK_EXPERT_CACHE".into(), "0".into());
        if tc.has_mtp {
            ma.insert("OCAK_QWEN4_MTP_CACHE".into(), "0".into());
        }
        out.push(Candidate {
            label: "base-apu-nocache".into(),
            vars: ma.clone(),
        });
        if tc.allow_disk_write && tc.ctx > 17_408 {
            let mut mn = ma;
            mn.insert("OCAK_RBA_KV".into(), "1".into());
            mn.insert("OCAK_RBA_COLD".into(), "nvme".into());
            out.push(Candidate {
                label: "base-apu-nvme".into(),
                vars: mn.clone(),
            });
            if tc.ctx >= 65_536 {
                let mut mn16 = mn;
                mn16.insert("OCAK_QWEN4_IDX_F16".into(), "1".into());
                out.push(Candidate {
                    label: "base-apu-nvme-idx16".into(),
                    vars: mn16,
                });
            }
        }
    } else if tc.supports_kv_quant {
        let mut hk8 = BTreeMap::new();
        hk8.insert("OCAK_KV_QUANT".into(), "hk8v4".into());
        out.push(Candidate {
            label: "base-kv-hk8v4".into(),
            vars: hk8,
        });
        if tc.file_bytes >= 2_500_000_000 {
            let mut hq4 = BTreeMap::new();
            hq4.insert("OCAK_KV_QUANT".into(), "hq4".into());
            out.push(Candidate {
                label: "base-kv-hq4".into(),
                vars: hq4,
            });
        }
    }
    out
}

/// Builds the coordinate-descent axes for `turbo` (explicitly lossy speed accelerators).
fn plan_turbo_axes(tc: &TuneContext) -> Vec<Vec<Candidate>> {
    let mut axes: Vec<Vec<Candidate>> = Vec::new();
    if !matches!(tc.backend, BackendKind::Vulkan) {
        return axes;
    }

    // Axis 1: Architecture-specific lossy expert routing / pruning knobs.
    if tc.arch == "qwen4exp" && tc.spills_vram {
        // On Qwen4, `OCAK_CACHE_ROUTE_BIAS`, `OCAK_MISS_SKIP_THRESH`, and `OCAK_EXPERT_K_ACTIVE`
        // only take effect on layers that own an L1 VRAM `ExpertCache` (`Place::DiskCached` or
        // `Place::Host(slots > 0)`). On <= 8-10 GiB discrete GPUs, default placement has 0 L1
        // cached layers, so pair CECAR/pruning jointly with `OCAK_EXPERT_DISK_CACHE=1` + buffered
        // reads (`OCAK_EXPERT_DIRECT_IO=0`) so the L1 cache actually exists and host RAM stays free.
        let mut cands = Vec::new();
        if !tc.is_apu {
            let mut d_cecar3 = BTreeMap::new();
            d_cecar3.insert("OCAK_EXPERT_DISK_CACHE".into(), "1".into());
            d_cecar3.insert("OCAK_EXPERT_DIRECT_IO".into(), "0".into());
            d_cecar3.insert("OCAK_CACHE_ROUTE_BIAS".into(), "0.3".into());
            d_cecar3.insert("OCAK_MISS_SKIP_THRESH".into(), "0.05".into());
            if tc.has_mtp {
                d_cecar3.insert("OCAK_MTP_DRAFTS".into(), "3".into());
            }
            cands.push(Candidate {
                label: if tc.has_mtp { "disk-cecar0.3-mtp3" } else { "disk-cecar0.3" }.into(),
                vars: d_cecar3,
            });

            let mut d_cecar4 = BTreeMap::new();
            d_cecar4.insert("OCAK_EXPERT_DISK_CACHE".into(), "1".into());
            d_cecar4.insert("OCAK_EXPERT_DIRECT_IO".into(), "0".into());
            d_cecar4.insert("OCAK_CACHE_ROUTE_BIAS".into(), "0.4".into());
            d_cecar4.insert("OCAK_MISS_SKIP_THRESH".into(), "0.06".into());
            if tc.has_mtp {
                d_cecar4.insert("OCAK_MTP_DRAFTS".into(), "3".into());
            }
            cands.push(Candidate {
                label: if tc.has_mtp { "disk-cecar0.4-mtp3" } else { "disk-cecar0.4" }.into(),
                vars: d_cecar4,
            });

            let mut d_k6 = BTreeMap::new();
            d_k6.insert("OCAK_EXPERT_DISK_CACHE".into(), "1".into());
            d_k6.insert("OCAK_EXPERT_DIRECT_IO".into(), "0".into());
            d_k6.insert("OCAK_EXPERT_K_ACTIVE".into(), "6".into());
            d_k6.insert("OCAK_EXPERT_K_ACTIVE_MIN_LAYER".into(), "6".into());
            if tc.has_mtp {
                d_k6.insert("OCAK_MTP_DRAFTS".into(), "3".into());
            }
            cands.push(Candidate {
                label: if tc.has_mtp { "disk-k6-mtp3" } else { "disk-k6" }.into(),
                vars: d_k6,
            });
        }
        if tc.is_apu || tc.vram_bytes >= (10u64 << 30) {
            let mut cc = BTreeMap::new();
            cc.insert("OCAK_CACHE_ROUTE_BIAS".into(), "0.3".into());
            cc.insert("OCAK_MISS_SKIP_THRESH".into(), "0.05".into());
            if tc.has_mtp {
                cc.insert("OCAK_MTP_DRAFTS".into(), "3".into());
            }
            cands.push(Candidate {
                label: if tc.has_mtp { "cecar0.3-mtp3" } else { "cecar0.3" }.into(),
                vars: cc,
            });
            let mut ka = BTreeMap::new();
            ka.insert("OCAK_EXPERT_K_ACTIVE".into(), "6".into());
            ka.insert("OCAK_EXPERT_K_ACTIVE_MIN_LAYER".into(), "6".into());
            cands.push(Candidate {
                label: "k-active-6".into(),
                vars: ka,
            });
        }
        if !cands.is_empty() {
            axes.push(cands);
        }
        // Axis 1b: Deeper MTP speculation (`4` drafts) once CECAR minimizes L1 misses.
        if tc.has_mtp {
            let mut d4 = BTreeMap::new();
            d4.insert("OCAK_MTP_DRAFTS".into(), "4".into());
            axes.push(vec![Candidate {
                label: "mtp-4".into(),
                vars: d4,
            }]);
        }
    } else if tc.arch == "nemochonk" && tc.spills_vram {
        let mut p06 = BTreeMap::new();
        p06.insert("OCAK_EXPERT_L3_PRUNE_THRESH".into(), "0.06".into());
        let mut p07 = BTreeMap::new();
        p07.insert("OCAK_EXPERT_L3_PRUNE_THRESH".into(), "0.07".into());
        axes.push(vec![
            Candidate {
                label: "l3-prune-0.06".into(),
                vars: p06,
            },
            Candidate {
                label: "l3-prune-0.07".into(),
                vars: p07,
            },
        ]);
    }

    // Axis 2: Ultra-compact 2-bit V KV cache at >= 32K on >= 2.5 GiB generic-KV models.
    if tc.supports_kv_quant && tc.ctx >= 32_768 && tc.file_bytes >= 2_500_000_000 {
        let mut k4v2 = BTreeMap::new();
        k4v2.insert("OCAK_KV_QUANT".into(), "hk4v2".into());
        axes.push(vec![Candidate {
            label: "kv-hk4v2".into(),
            vars: k4v2,
        }]);
    }

    // Axis 3: Fast rounding attention on Windows AMD (`OCAK_ATTN_ROWS=1`, generic VkExec only).
    if tc.supports_kv_quant && tc.is_windows && tc.is_amd {
        let mut ar = BTreeMap::new();
        ar.insert("OCAK_ATTN_ROWS".into(), "1".into());
        axes.push(vec![Candidate {
            label: "attn-rows-1".into(),
            vars: ar,
        }]);
    }

    axes
}

struct SubprocessRunner {
    exe: PathBuf,
    model_path: PathBuf,
    ctx: usize,
    prompt_tokens: usize,
    decode_tokens: usize,
    backend_arg: &'static str,
    force_no_grow: bool,
    timeout: Duration,
    cache: HashMap<BTreeMap<String, String>, ProbeResult>,
}

impl SubprocessRunner {
    fn run(&mut self, vars: &BTreeMap<String, String>) -> ProbeResult {
        if let Some(prev) = self.cache.get(vars) {
            return prev.clone();
        }
        let mut cmd = Command::new(&self.exe);
        cmd.arg("tune-probe")
            .arg("--model")
            .arg(&self.model_path)
            .arg("--ctx")
            .arg(self.ctx.to_string())
            .arg("--prompt-tokens")
            .arg(self.prompt_tokens.to_string())
            .arg("--decode-tokens")
            .arg(self.decode_tokens.to_string())
            .arg("--backend")
            .arg(self.backend_arg)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        for &k in MANAGED_TUNING_VARS {
            cmd.env_remove(k);
        }
        cmd.env("OCAK_LIVE_STATS", "0");
        if self.force_no_grow {
            cmd.env("OCAK_QWEN4_GROW", "0");
        }
        for (k, v) in vars {
            cmd.env(k, v);
        }

        let res = match cmd.spawn() {
            Err(e) => ProbeResult {
                ok: false,
                load_ms: 0.0,
                actual_ctx: 0,
                kv_capacity: 0,
                prefill_tps: 0.0,
                decode_tps: 0.0,
                mtp_accepted: 0,
                mtp_drafted: 0,
                tokens: Vec::new(),
                avail_ram_mb: 0,
                error: Some(format!("spawn tune-probe: {e}")),
            },
            Ok(mut child) => {
                // Drain stdout/stderr concurrently on reader threads so large logs never deadlock
                // pipes while we enforce the per-trial timeout.
                let mut out_pipe = child.stdout.take();
                let mut err_pipe = child.stderr.take();
                let out_thr = std::thread::spawn(move || {
                    let mut buf = String::new();
                    if let Some(ref mut p) = out_pipe {
                        let _ = std::io::Read::read_to_string(p, &mut buf);
                    }
                    buf
                });
                let err_thr = std::thread::spawn(move || {
                    let mut buf = String::new();
                    if let Some(ref mut p) = err_pipe {
                        let _ = std::io::Read::read_to_string(p, &mut buf);
                    }
                    buf
                });
                let start = Instant::now();
                let mut timed_out = false;
                let status = loop {
                    match child.try_wait() {
                        Ok(Some(st)) => break Some(st),
                        Ok(None) => {
                            if start.elapsed() >= self.timeout {
                                timed_out = true;
                                let _ = child.kill();
                                let _ = child.wait();
                                break None;
                            }
                            std::thread::sleep(Duration::from_millis(50));
                        }
                        Err(_) => break None,
                    }
                };
                let stdout = out_thr.join().unwrap_or_default();
                let stderr = err_thr.join().unwrap_or_default();
                if timed_out {
                    ProbeResult {
                        ok: false,
                        load_ms: 0.0,
                        actual_ctx: 0,
                        kv_capacity: 0,
                        prefill_tps: 0.0,
                        decode_tps: 0.0,
                        mtp_accepted: 0,
                        mtp_drafted: 0,
                        tokens: Vec::new(),
                        avail_ram_mb: 0,
                        error: Some(format!("timed out after {}s", self.timeout.as_secs())),
                    }
                } else {
                    let mut parsed = parse_probe_output(&stdout, &stderr, status.is_some_and(|s| s.success()));
                    // Reject silent context clamping (`actual_ctx < requested ctx` or `kv_capacity`
                    // under-allocated when `OCAK_QWEN4_GROW=0`) so a candidate that silently shrank
                    // context cannot beat one that actually holds `self.ctx`.
                    if parsed.ok && parsed.actual_ctx > 0 && parsed.actual_ctx < self.ctx {
                        parsed.ok = false;
                        parsed.error = Some(format!("context clamped to {} < requested {}", parsed.actual_ctx, self.ctx));
                    } else if parsed.ok && self.force_no_grow && parsed.kv_capacity > 0 && parsed.kv_capacity < self.ctx {
                        parsed.ok = false;
                        parsed.error = Some(format!("kv_capacity {} < requested {}", parsed.kv_capacity, self.ctx));
                    }
                    parsed
                }
            }
        };
        self.cache.insert(vars.clone(), res.clone());
        res
    }
}

fn format_vars_inline(vars: &BTreeMap<String, String>) -> String {
    if vars.is_empty() {
        return "(defaults)".into();
    }
    vars.iter()
        .map(|(k, v)| format!("{}={v}", k.strip_prefix("OCAK_").unwrap_or(k)))
        .collect::<Vec<_>>()
        .join(", ")
}

fn print_trial_row(stage: &str, label: &str, res: &ProbeResult, base_score: f64, prompt_tokens: usize, base_tokens: &[u32], kept: bool) {
    if !res.ok {
        println!(
            "| {stage} | `{label}` | ERR | - | - | - | {} |",
            res.error.as_deref().unwrap_or("failed")
        );
        let _ = std::io::stdout().flush();
        return;
    }
    let sc = turn_score(prompt_tokens, res.prefill_tps, res.decode_tps);
    let gain = if base_score > 0.0 {
        format!("{:+.1}%", (sc / base_score - 1.0) * 100.0)
    } else {
        "base".into()
    };
    let agree = if base_tokens.is_empty() {
        "ref".into()
    } else {
        let pct = token_agreement(base_tokens, &res.tokens) * 100.0;
        if res.tokens == base_tokens {
            "100% exact".into()
        } else {
            format!("{pct:.0}% match")
        }
    };
    let mtp_s = if res.mtp_drafted > 0 {
        format!(", MTP {}/{}", res.mtp_accepted, res.mtp_drafted)
    } else {
        String::new()
    };
    let ram_note = if res.avail_ram_mb > 0 && res.avail_ram_mb < 384 {
        " LOW-RAM"
    } else {
        ""
    };
    let mark = if kept { " **KEEP**" } else { "" };
    println!(
        "| {stage} | `{label}` | {:.1} | {:.1} | {gain} | {agree} | load {:.1}s, {} MiB free{ram_note}{mtp_s}{mark} |",
        res.prefill_tps,
        res.decode_tps,
        res.load_ms / 1000.0,
        res.avail_ram_mb
    );
    let _ = std::io::stdout().flush();
}

/// Shows saved profiles from `<models-dir>/ocak-profiles.ini` without running benchmarks.
fn show_profiles(opts: &TuneOpts) -> Result<()> {
    let path = ProfileStore::path_in(&opts.models_dir);
    let store = ProfileStore::load(&path)?;
    if store.entries.is_empty() {
        println!(
            "No tuned profiles found in {}. Run `ocak tune --model <model>` to calibrate.",
            path.display()
        );
        return Ok(());
    }
    let filter_model = opts.model.as_deref().map(canonical_model_id);
    let mut matched = 0usize;
    for (key, entry) in &store.entries {
        if let Some(fp) = opts.show_profile {
            if key.profile != fp {
                continue;
            }
        }
        if !opts.ctxs.is_empty() && key.ctx.is_some_and(|c| !opts.ctxs.contains(&c)) {
            continue;
        }
        if let Some(fm) = &filter_model {
            if key.model != "*" && !key.model.to_ascii_lowercase().contains(&fm.to_ascii_lowercase()) {
                continue;
            }
        }
        matched += 1;
        let sec = key.section_name();
        if opts.print_env {
            println!("{}", format_env_snippets(&sec, &entry.vars));
        } else {
            let speed = match (entry.meta.prefill_tps, entry.meta.decode_tps) {
                (Some(pf), Some(dc)) => format!("{pf:.1} tok/s prefill, {dc:.1} tok/s decode"),
                _ => "unmeasured".into(),
            };
            println!("[{sec}] ({speed})");
            println!("  vars: {}", format_vars_inline(&entry.vars));
        }
    }
    if matched == 0 {
        println!("No matching profiles in {}.", path.display());
    }
    Ok(())
}

pub fn run(opts: TuneOpts) -> Result<()> {
    if opts.show {
        return show_profiles(&opts);
    }
    let model_spec = opts
        .model
        .as_deref()
        .context("missing --model <path-or-id> (or use --show to inspect saved profiles)")?;
    let model_path = crate::assess::resolve(model_spec, &opts.models_dir)?;
    let model_id = canonical_model_id(&model_path.to_string_lossy());
    let g = GgufFile::open(&model_path).with_context(|| format!("reading {}", model_path.display()))?;
    let arch = g.architecture().unwrap_or("unknown").to_string();
    if !ocak_engine::is_native_arch(&arch) {
        bail!("`ocak tune` supports native architectures only ('{arch}' runs through the llama-server bridge)");
    }

    // Resolve target context tier(s) from `--ctx`, else `models-preset.ini`, else 16384.
    let presets = ocak_gguf::preset::Presets::load(&opts.models_dir.join("models-preset.ini"));
    let preset_ctx = presets.ctx_size(&model_id).and_then(|s| s.parse::<usize>().ok()).filter(|&v| v > 0);
    let trained_ctx = g.arch_u64("context_length").unwrap_or(0) as usize;
    let raw_ctxs: Vec<usize> = if opts.ctxs.is_empty() {
        vec![preset_ctx.unwrap_or(16_384)]
    } else {
        opts.ctxs.clone()
    };
    let mut ctx_list: Vec<usize> = Vec::new();
    for c in raw_ctxs {
        let clamped = if trained_ctx > 0 && c > trained_ctx {
            eprintln!("ocak tune: requested --ctx {c} exceeds model trained context {trained_ctx}; calibrating {trained_ctx} instead");
            trained_ctx
        } else {
            c
        };
        if !ctx_list.contains(&clamped) {
            ctx_list.push(clamped);
        }
    }

    let mut failed_tiers: Vec<(usize, String)> = Vec::new();
    for (idx, &ctx) in ctx_list.iter().enumerate() {
        if idx > 0 {
            println!("\n{}", "=".repeat(78));
        }
        if let Err(e) = run_single_ctx(&opts, &model_path, &model_id, &g, &arch, ctx) {
            if ctx_list.len() == 1 {
                return Err(e);
            }
            eprintln!("ocak tune: tier {} ({ctx}) failed: {e}", format_ctx_tag(ctx));
            failed_tiers.push((ctx, e.to_string()));
        }
    }
    if !failed_tiers.is_empty() {
        eprintln!("\nSummary of failed context tiers:");
        for (c, err) in &failed_tiers {
            eprintln!("  - {} ({c}): {err}", format_ctx_tag(*c));
        }
        if failed_tiers.len() == ctx_list.len() {
            bail!("all requested context tiers failed");
        }
    }
    Ok(())
}

fn run_single_ctx(opts: &TuneOpts, model_path: &std::path::Path, model_id: &str, g: &GgufFile, arch: &str, ctx: usize) -> Result<()> {
    let free = FreeMem::now(opts.backend);
    let gpus = fit::Gpus::now();
    let report = gpus
        .assess(g, opts.backend, ctx, free)
        .map_err(|e| anyhow::anyhow!("assess failed: {e}"))?;
    let sel_gpu = ocak_engine::selected_gpu();
    let gpu_name = sel_gpu.as_ref().map(|d| d.name.clone()).unwrap_or_else(|| "CPU / unknown".into());
    let vram_bytes = sel_gpu.as_ref().map(|d| d.vram_bytes).unwrap_or(0);
    let vendor_id = sel_gpu.as_ref().map(|d| d.vendor_id).unwrap_or(0);
    let is_amd = vendor_id == 0x1002;
    let is_nvidia = vendor_id == 0x10DE;
    let is_rdna4 = is_amd && (gpu_name.contains("9070") || gpu_name.contains("9060") || gpu_name.contains("RX 9"));
    let is_moe = report.moe_layers > 0 || matches!(arch, "qwen4exp" | "nemochonk" | "xing4_0" | "deepseek2" | "inkling2_loop");
    let spills_vram = !matches!(report.verdict, Verdict::Fits);

    let tc = TuneContext {
        arch: arch.to_string(),
        file_bytes: report.file_bytes,
        ctx,
        is_moe,
        spills_vram,
        has_mtp: has_mtp_for_model(g, arch),
        has_sidecar: has_sidecar_for_model(g),
        supports_kv_quant: supports_kv_quant(arch),
        vram_bytes,
        is_apu: free.uma || free.shared,
        is_amd,
        is_nvidia,
        is_rdna4,
        is_windows: cfg!(windows),
        backend: opts.backend,
        allow_disk_write: opts.allow_disk_write,
    };

    let decode_tokens = opts.decode_tokens.clamp(16, 256);
    // For >= 64K contexts, use a 20K prompt so RBA sparse eviction (> 17,408 tokens), cold GTT/NVMe
    // KV reads, and pooled indexer attention are genuinely exercised during prefill and decode.
    let default_prompt = if ctx >= 65_536 {
        20_480
    } else if ctx >= 32_768 {
        3072
    } else {
        1024
    };
    let prompt_tokens = opts
        .prompt_tokens
        .unwrap_or(default_prompt)
        .min(ctx.saturating_sub(decode_tokens + 64))
        .max(64);
    let backend_arg = match opts.backend {
        BackendKind::Vulkan => "vk",
        BackendKind::Hip => "hip",
        BackendKind::CpuAvx2 => "cpu",
    };
    let trial_timeout = opts.timeout_secs.max(if prompt_tokens >= 16_384 { 600 } else { 180 });

    println!(
        "ocak tune: {model_id}@{} (arch={arch}, {:.2} GiB, ctx={ctx}, prompt={prompt_tokens}, decode={decode_tokens})",
        format_ctx_tag(ctx),
        report.file_bytes as f64 / (1u64 << 30) as f64
    );
    println!(
        "  hardware: {gpu_name} ({:.1} GiB {}, RAM free {:.1} GiB, mtp={}, sidecar={}, disk_write={})",
        vram_bytes as f64 / (1u64 << 30) as f64,
        if tc.is_apu { "APU/UMA" } else { "VRAM" },
        free.host.unwrap_or(0) as f64 / (1u64 << 30) as f64,
        tc.has_mtp,
        tc.has_sidecar,
        tc.allow_disk_write
    );
    println!();
    println!("| Stage | Candidate | Prefill (tok/s) | Decode (tok/s) | Score vs Base | Greedy | Notes |");
    println!("|---|---|---:|---:|---:|---|---|");
    let _ = std::io::stdout().flush();

    let exe = std::env::current_exe().context("locating ocak executable")?;
    let mut runner = SubprocessRunner {
        exe,
        model_path: model_path.to_path_buf(),
        ctx,
        prompt_tokens,
        decode_tokens,
        backend_arg,
        force_no_grow: arch == "qwen4exp" && ctx > 16_384,
        timeout: Duration::from_secs(trial_timeout),
        cache: HashMap::new(),
    };

    // Stage 0: Baseline (with automatic conservative fallback if `defaults` OOMs at 128K-1M).
    let mut base_vars = BTreeMap::new();
    let mut base_label = "defaults".to_string();
    let mut base_res = runner.run(&base_vars);
    if !base_res.ok {
        print_trial_row("base", "defaults", &base_res, 0.0, prompt_tokens, &[], false);
        for fb in plan_baseline_fallbacks(&tc) {
            let r = runner.run(&fb.vars);
            if r.ok {
                base_vars = fb.vars;
                base_label = fb.label;
                base_res = r;
                break;
            }
            print_trial_row("base", &fb.label, &r, 0.0, prompt_tokens, &[], false);
        }
    }
    if !base_res.ok {
        let hint = if !tc.allow_disk_write && tc.arch == "qwen4exp" && ctx > 17_408 {
            " (re-run with `--allow-disk-write` to enable NVMe cold KV for large contexts)"
        } else {
            " (try a smaller --ctx)"
        };
        bail!(
            "baseline benchmark failed at ctx={ctx}: {}{hint}",
            base_res.error.as_deref().unwrap_or("unknown error")
        );
    }
    let base_score = turn_score(prompt_tokens, base_res.prefill_tps, base_res.decode_tps);
    let base_tokens = base_res.tokens.clone();
    print_trial_row("base", &base_label, &base_res, 0.0, prompt_tokens, &[], true);

    let want_exact = opts.profiles.contains(&TuneProfile::Exact);
    let want_balanced = opts.profiles.contains(&TuneProfile::Balanced);
    let want_turbo = opts.profiles.contains(&TuneProfile::Turbo);

    // Helper: coordinate-descent sweep over a stage's axes starting from `(cur_vars, cur_res)`.
    // Adopts the best candidate on each axis if it beats `cur_score` by at least `min_gain` and
    // passes the prefill regression guard + non-degenerate output check.
    let sweep = |stage: &str,
                 axes: Vec<Vec<Candidate>>,
                 mut cur_vars: BTreeMap<String, String>,
                 mut cur_res: ProbeResult,
                 min_gain: f64,
                 runner: &mut SubprocessRunner|
     -> (BTreeMap<String, String>, ProbeResult) {
        let mut cur_score = turn_score(prompt_tokens, cur_res.prefill_tps, cur_res.decode_tps);
        for axis in axes {
            let mut axis_best: Option<(String, BTreeMap<String, String>, ProbeResult, f64)> = None;
            for cand in axis {
                let mut trial_vars = cur_vars.clone();
                for (k, v) in &cand.vars {
                    trial_vars.insert(k.clone(), v.clone());
                }
                if trial_vars == cur_vars {
                    continue;
                }
                let res = runner.run(&trial_vars);
                let sc = if res.ok && !is_degenerate_output(&res.tokens) {
                    // Never trade safe host RAM headroom (`>= 768 MiB` free) into swap-thrash
                    // territory (`< 256 MiB` free), and guard against severe prefill regressions
                    // unless decode improved >= 1.5x.
                    let ram_ok = !(cur_res.avail_ram_mb >= 768 && res.avail_ram_mb > 0 && res.avail_ram_mb < 256);
                    let pf_ok = res.prefill_tps >= 0.75 * base_res.prefill_tps || res.decode_tps >= 1.5 * base_res.decode_tps;
                    if ram_ok && pf_ok {
                        turn_score(prompt_tokens, res.prefill_tps, res.decode_tps)
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };
                let decode_only = is_decode_only_candidate(&cand.vars);
                let rank_metric = if decode_only {
                    if sc > 0.0 {
                        res.decode_tps
                    } else {
                        0.0
                    }
                } else {
                    sc
                };
                let beats_cur = if decode_only {
                    sc > 0.0 && res.decode_tps >= cur_res.decode_tps * (1.0 + min_gain)
                } else {
                    sc >= cur_score * (1.0 + min_gain)
                };
                let is_best = beats_cur && axis_best.as_ref().is_none_or(|b| rank_metric > b.3);
                print_trial_row(stage, &cand.label, &res, base_score, prompt_tokens, &base_tokens, is_best);
                if is_best {
                    axis_best = Some((cand.label, trial_vars, res, rank_metric));
                }
            }
            if let Some((_, win_vars, win_res, _)) = axis_best {
                cur_vars = win_vars;
                cur_score = turn_score(prompt_tokens, win_res.prefill_tps, win_res.decode_tps);
                cur_res = win_res;
            }
        }
        (cur_vars, cur_res)
    };

    // Stage 1: Exact (100% lossless knobs, >= 2% improvement threshold).
    let (exact_vars, exact_res) = if want_exact || want_balanced || want_turbo {
        sweep(
            "exact",
            plan_exact_axes(&tc),
            base_vars.clone(),
            base_res.clone(),
            0.02,
            &mut runner,
        )
    } else {
        (base_vars.clone(), base_res.clone())
    };

    // Stage 2: Balanced (quasi-lossless KV/indexer compression, >= 3% threshold or RAM relief).
    let (bal_vars, bal_res) = if want_balanced || want_turbo {
        sweep(
            "balanced",
            plan_balanced_axes(&tc),
            exact_vars.clone(),
            exact_res.clone(),
            0.03,
            &mut runner,
        )
    } else {
        (exact_vars.clone(), exact_res.clone())
    };

    // Stage 3: Turbo (explicitly lossy accelerators, >= 3% threshold over balanced).
    let (turbo_vars, turbo_res) = if want_turbo {
        sweep("turbo", plan_turbo_axes(&tc), bal_vars.clone(), bal_res.clone(), 0.03, &mut runner)
    } else {
        (bal_vars.clone(), bal_res.clone())
    };

    // Build ProfileEntries for requested profiles.
    let make_entry = |prof: TuneProfile, vars: BTreeMap<String, String>, res: &ProbeResult| -> ProfileEntry {
        let sc = turn_score(prompt_tokens, res.prefill_tps, res.decode_tps);
        let gain_pct = if base_score > 0.0 {
            Some((sc / base_score - 1.0) * 100.0)
        } else {
            None
        };
        let fidelity = match prof {
            TuneProfile::Exact => {
                if res.tokens == base_tokens {
                    "100% bit-exact lossless".to_string()
                } else {
                    "lossless weights/KV (placement rounding)".to_string()
                }
            }
            TuneProfile::Balanced => "near-lossless KV/indexer, no expert pruning".to_string(),
            TuneProfile::Turbo => "lossy (expert routing/pruning enabled)".to_string(),
        };
        ProfileEntry {
            meta: ProfileMeta {
                gpu: Some(gpu_name.clone()),
                ctx: Some(ctx),
                prefill_tps: Some(res.prefill_tps),
                decode_tps: Some(res.decode_tps),
                gain_pct,
                fidelity: Some(fidelity),
            },
            vars,
        }
    };

    let mut chosen: Vec<(TuneProfile, ProfileEntry)> = Vec::new();
    if want_exact {
        chosen.push((TuneProfile::Exact, make_entry(TuneProfile::Exact, exact_vars, &exact_res)));
    }
    if want_balanced {
        chosen.push((TuneProfile::Balanced, make_entry(TuneProfile::Balanced, bal_vars, &bal_res)));
    }
    if want_turbo {
        chosen.push((TuneProfile::Turbo, make_entry(TuneProfile::Turbo, turbo_vars, &turbo_res)));
    }

    let ctx_tag = format_ctx_tag(ctx);
    println!("\n=== Recommended Profiles for {model_id}@{ctx_tag} ===");
    for (p, e) in &chosen {
        let pf = e.meta.prefill_tps.unwrap_or(0.0);
        let dc = e.meta.decode_tps.unwrap_or(0.0);
        let g = e.meta.gain_pct.unwrap_or(0.0);
        println!(
            "  {:<8} | prefill {:>6.1} tok/s | decode {:>5.1} tok/s ({:+5.1}%) | {}",
            p.as_str(),
            pf,
            dc,
            g,
            format_vars_inline(&e.vars)
        );
    }

    if exact_res.avail_ram_mb > 0 && exact_res.avail_ram_mb < 384 && tc.is_moe && tc.spills_vram && !tc.is_apu {
        println!(
            "\nNote: `exact` left only {} MiB free host RAM; if Windows/Linux swaps when other apps are open, set `OCAK_EXPERT_DISK_CACHE=1` (or use `--profile turbo`).",
            exact_res.avail_ram_mb
        );
    }
    let uses_disk_cache = chosen
        .iter()
        .any(|(_, e)| e.vars.get("OCAK_EXPERT_DISK_CACHE").map(String::as_str) == Some("1"));
    if tc.is_moe && tc.spills_vram && !tc.is_apu && !tc.has_sidecar && uses_disk_cache {
        println!(
            "\nNote: no `.ocak-exp` sidecar detected; `ocak split-experts --model {}` packs routed experts 4K-contiguously for faster SSD Direct I/O (+0 GiB disk with `--delete-source`), then re-run `ocak tune`.",
            model_path.display()
        );
    }
    if !tc.allow_disk_write && tc.arch == "qwen4exp" && ctx >= 131_072 {
        println!(
            "\nNote: NVMe cold KV (`OCAK_RBA_COLD=nvme`) was skipped to keep your SSD read-only; re-run with `--allow-disk-write` to benchmark it for {ctx}-token contexts."
        );
    }

    if opts.print_env {
        println!();
        for (p, e) in &chosen {
            let sec = format!("{model_id}@{ctx_tag}:{}", p.as_str());
            println!("{}", format_env_snippets(&sec, &e.vars));
        }
    }

    let out_path = ProfileStore::path_in(&opts.models_dir);
    if opts.dry_run {
        println!("\n(--dry-run: {} not modified)", out_path.display());
    } else {
        let mut store = ProfileStore::load(&out_path)?;
        for (p, e) in chosen {
            store.set(model_id, Some(ctx), p, e, true);
        }
        store.save(&out_path)?;
        println!(
            "\nSaved to {} (tier @{ctx_tag}). Activate with `ocak --profile exact|balanced|turbo ...` or `ocakd --profile ...`.",
            out_path.display()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_qwen4_ctx(allow_disk_write: bool) -> TuneContext {
        TuneContext {
            arch: "qwen4exp".into(),
            file_bytes: 16 << 30,
            ctx: 32_768,
            is_moe: true,
            spills_vram: true,
            has_mtp: true,
            has_sidecar: false,
            supports_kv_quant: supports_kv_quant("qwen4exp"),
            vram_bytes: 8 << 30,
            is_apu: false,
            is_amd: true,
            is_nvidia: false,
            is_rdna4: false,
            is_windows: true,
            backend: BackendKind::Vulkan,
            allow_disk_write,
        }
    }

    #[test]
    fn custom_exec_archs_skip_noop_kv_quant_and_attn_rows() {
        assert!(!supports_kv_quant("qwen4exp"));
        assert!(!supports_kv_quant("nemochonk"));
        assert!(supports_kv_quant("qwen3"));
        assert!(supports_kv_quant("llama"));
        let tc = sample_qwen4_ctx(false);
        for axis in plan_balanced_axes(&tc).into_iter().chain(plan_turbo_axes(&tc)) {
            for c in axis {
                assert!(!c.vars.contains_key("OCAK_KV_QUANT"), "qwen4exp ignores KV_QUANT: {}", c.label);
                assert!(!c.vars.contains_key("OCAK_ATTN_ROWS"), "qwen4exp ignores ATTN_ROWS: {}", c.label);
            }
        }
        // On 8 GiB discrete GPU, qwen4exp turbo must pair CECAR with `OCAK_EXPERT_DISK_CACHE=1`.
        let turbo_cands: Vec<Candidate> = plan_turbo_axes(&tc).into_iter().flatten().collect();
        assert!(
            turbo_cands.iter().any(|c| {
                c.vars.get("OCAK_EXPERT_DISK_CACHE").map(String::as_str) == Some("1")
                    && c.vars.contains_key("OCAK_CACHE_ROUTE_BIAS")
                    && c.vars.get("OCAK_MTP_DRAFTS").map(String::as_str) == Some("3")
            }),
            "qwen4exp turbo on 8 GiB dGPU must jointly test disk-cache + CECAR + MTP=3"
        );
    }

    #[test]
    fn exact_never_proposes_lossy_knobs_and_gates_nvme_on_allow_disk_write() {
        // Without `--allow-disk-write`: zero lossy knobs AND zero SSD writes.
        let tc_ro = sample_qwen4_ctx(false);
        for axis in plan_exact_axes(&tc_ro) {
            for c in axis {
                assert!(!c.vars.contains_key("OCAK_KV_QUANT"), "exact must not compress KV: {}", c.label);
                assert!(!c.vars.contains_key("OCAK_QWEN4_IDX_F16"), "exact must not quantize indexer");
                assert!(!c.vars.contains_key("OCAK_CACHE_ROUTE_BIAS"), "exact must not bias routing");
                assert!(!c.vars.contains_key("OCAK_MISS_SKIP_THRESH"), "exact must not skip experts");
                assert!(!c.vars.contains_key("OCAK_EXPERT_K_ACTIVE"), "exact must not prune experts");
                assert_ne!(
                    c.vars.get("OCAK_RBA_COLD").map(String::as_str),
                    Some("nvme"),
                    "exact must never write cold KV to disk without --allow-disk-write"
                );
            }
        }
        assert!(
            plan_baseline_fallbacks(&tc_ro)
                .iter()
                .all(|c| c.vars.get("OCAK_RBA_COLD").map(String::as_str) != Some("nvme")),
            "baseline fallback must never write to disk without --allow-disk-write"
        );

        // With `--allow-disk-write`: lossless `rba-nvme` becomes eligible in exact & baseline fallback.
        let tc_rw = sample_qwen4_ctx(true);
        assert!(
            plan_exact_axes(&tc_rw)
                .iter()
                .flatten()
                .any(|c| c.vars.get("OCAK_RBA_COLD").map(String::as_str) == Some("nvme")),
            "exact should test lossless NVMe cold KV when --allow-disk-write is passed"
        );
        assert!(
            plan_baseline_fallbacks(&tc_rw)
                .iter()
                .any(|c| c.vars.get("OCAK_RBA_COLD").map(String::as_str) == Some("nvme")),
            "baseline fallback should include NVMe when --allow-disk-write is passed"
        );
    }

    #[test]
    fn high_ctx_8g_skips_doomed_rba_off_and_apu_tests_nocache() {
        let mut tc128 = sample_qwen4_ctx(true);
        tc128.ctx = 131_072;
        assert!(
            plan_exact_axes(&tc128)
                .iter()
                .flatten()
                .all(|c| c.vars.get("OCAK_RBA_KV").map(String::as_str) != Some("0")),
            "8 GiB dGPU at 128K must skip doomed rba-off"
        );
        let mut apu = sample_qwen4_ctx(true);
        apu.is_apu = true;
        apu.vram_bytes = 16 << 30;
        let exact_apu: Vec<Candidate> = plan_exact_axes(&apu).into_iter().flatten().collect();
        assert!(exact_apu
            .iter()
            .any(|c| c.vars.get("OCAK_EXPERT_CACHE").map(String::as_str) == Some("0")));
        assert!(exact_apu
            .iter()
            .any(|c| c.vars.get("OCAK_RBA_COLD").map(String::as_str) == Some("nvme")));
        // Read-only APU fallback (`allow_disk_write=false`) must still provide `base-apu-nocache` without NVMe.
        apu.allow_disk_write = false;
        let fb_apu_ro = plan_baseline_fallbacks(&apu);
        assert!(fb_apu_ro
            .iter()
            .any(|c| c.vars.get("OCAK_EXPERT_CACHE").map(String::as_str) == Some("0")));
        assert!(fb_apu_ro
            .iter()
            .all(|c| c.vars.get("OCAK_RBA_COLD").map(String::as_str) != Some("nvme")));
    }

    #[test]
    fn tiny_model_skips_4bit_kv_quant() {
        let mut tc = sample_qwen4_ctx(false);
        tc.arch = "qwen3".into();
        tc.supports_kv_quant = supports_kv_quant("qwen3");
        tc.file_bytes = 1_500_000_000;
        tc.is_moe = false;
        let bal = plan_balanced_axes(&tc);
        assert!(
            bal.iter()
                .flatten()
                .all(|c| c.vars.get("OCAK_KV_QUANT").map(String::as_str) != Some("hq4")),
            "small <2.5 GiB models must not get 4-bit KV keys"
        );
        assert!(
            bal.iter()
                .flatten()
                .any(|c| c.vars.get("OCAK_KV_QUANT").map(String::as_str) == Some("hk8v4")),
            "generic qwen3 should still test hk8v4"
        );
    }

    #[test]
    fn turn_score_and_degeneracy_checks() {
        let s_slow = turn_score(1024, 300.0, 10.0);
        let s_fast = turn_score(1024, 300.0, 20.0);
        assert!(s_fast > s_slow * 1.5);
        // Long 20K probe prompts cap the turn-score prefill weight at 4096 so decode stays significant.
        assert!((turn_score(20_480, 440.0, 35.0) - turn_score(4096, 440.0, 35.0)).abs() < 1e-9);
        assert!(turn_score(20_480, 330.0, 10.2) > turn_score(20_480, 327.0, 8.8) * 1.09);

        let mut mtp_only = BTreeMap::new();
        mtp_only.insert("OCAK_MTP_DRAFTS".into(), "1".into());
        assert!(is_decode_only_candidate(&mtp_only));
        let mut mixed = mtp_only;
        mixed.insert("OCAK_EXPERT_DISK_CACHE".into(), "1".into());
        assert!(!is_decode_only_candidate(&mixed));

        assert!(is_degenerate_output(&[42; 16]));
        assert!(is_degenerate_output(&[1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2]));
        assert!(!is_degenerate_output(&[10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120]));
        assert!((token_agreement(&[1, 2, 3, 4], &[1, 2, 9, 4]) - 0.75).abs() < 1e-6);
        // 1-token insertion shift should keep high LCS agreement (4/5 = 0.80), not collapse to 0%.
        assert!((token_agreement(&[10, 20, 30, 40], &[99, 10, 20, 30, 40]) - 0.80).abs() < 1e-6);
    }

    #[test]
    fn detects_valid_ocak_exp_sidecar_magic() {
        let dir = std::env::temp_dir().join(format!("ocak_tune_sidecar_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let good = dir.join("good.ocak-exp");
        let bad = dir.join("bad.ocak-exp");
        std::fs::write(&good, b"OCAKEXP1\x01\x00\x00\x00").unwrap();
        std::fs::write(&bad, b"NOTMAGIC1234").unwrap();
        assert!(has_ocak_exp_magic(&good));
        assert!(!has_ocak_exp_magic(&bad));
        assert!(!has_ocak_exp_magic(&dir.join("missing.ocak-exp")));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
