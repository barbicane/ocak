//! Persistent hardware-tuned performance profiles (`ocak-profiles.ini`) and `--profile` startup hook.
//!
//! Each model tuned with `ocak tune` stores context-tiered sections (`[<model>@32k:exact]`,
//! `[<model>@128k:turbo]`, `[<model>@1m:turbo]`, etc.) alongside legacy unscoped fallback sections
//! (`[<model>:exact]`, `[*:turbo]`) in `<models-dir>/ocak-profiles.ini`.
//!
//! Profiles are applied in `main()` before worker threads start (preserving the process-global
//! `OnceLock` env-var caches in `ocak-vk` and `ocak-engine`). Any `OCAK_*` variable already set
//! explicitly by the user in their environment always takes precedence over the profile.
//!
//! Context-tier selection is OOM-safe: when a caller requests `--max-ctx N`, the resolver selects
//! an exact match or the smallest calibrated tier with `ctx >= N`. If `N` exceeds every tuned tier,
//! downward-unsafe overrides (such as `OCAK_RBA_KV=0`) are dropped with a stderr warning.

// Shared by both `ocak` and `ocakd` binaries; `ocakd` only calls the read/apply subset.
#![allow(dead_code)]

use anyhow::{bail, Context, Result};
use clap::ValueEnum;
use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::str::FromStr;

pub const PROFILES_FILE: &str = "ocak-profiles.ini";

/// Performance / fidelity profile selected via `--profile` or `OCAK_PROFILE`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, ValueEnum)]
pub enum TuneProfile {
    /// 100% lossless optimizations only (zero KV compression beyond default, zero expert pruning).
    Exact,
    /// Near-lossless KV/indexer compression (e.g. hk8v4/hq4, FP16 indexer), zero expert pruning.
    Balanced,
    /// Maximum decode speed using explicitly lossy expert routing/pruning knobs where supported.
    Turbo,
}

impl TuneProfile {
    pub const ALL: [TuneProfile; 3] = [TuneProfile::Exact, TuneProfile::Balanced, TuneProfile::Turbo];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Balanced => "balanced",
            Self::Turbo => "turbo",
        }
    }

    pub fn summary(self) -> &'static str {
        match self {
            Self::Exact => "lossless (100% fidelity)",
            Self::Balanced => "near-lossless KV/indexer compression, no expert pruning",
            Self::Turbo => "max speed (lossy: expert routing/pruning enabled)",
        }
    }
}

impl FromStr for TuneProfile {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "exact" | "fidelity" | "lossless" => Ok(Self::Exact),
            "balanced" | "balance" | "default" => Ok(Self::Balanced),
            "turbo" | "fast" | "max" => Ok(Self::Turbo),
            other => Err(format!("unknown profile '{other}' (expected exact, balanced or turbo)")),
        }
    }
}

/// Formats a context length as a compact lossless tag (`32768 -> "32k"`, `1048576 -> "1m"`,
/// `1000000 -> "1000000"`).
pub fn format_ctx_tag(ctx: usize) -> String {
    if ctx >= (1 << 20) && ctx.is_multiple_of(1 << 20) {
        format!("{}m", ctx >> 20)
    } else if ctx >= 1024 && ctx.is_multiple_of(1024) {
        format!("{}k", ctx >> 10)
    } else {
        ctx.to_string()
    }
}

/// Parses a context tag (`"32k"`, `"128K"`, `"1m"`, `"1000000"`) back into token count.
pub fn parse_ctx_tag(s: &str) -> Option<usize> {
    let t = s.trim();
    if t.is_empty() {
        return None;
    }
    if let Some(num) = t.strip_suffix('m').or_else(|| t.strip_suffix('M')) {
        return num.parse::<usize>().ok().and_then(|v| v.checked_mul(1 << 20)).filter(|&v| v > 0);
    }
    if let Some(num) = t.strip_suffix('k').or_else(|| t.strip_suffix('K')) {
        return num.parse::<usize>().ok().and_then(|v| v.checked_mul(1024)).filter(|&v| v > 0);
    }
    t.parse::<usize>().ok().filter(|&v| v > 0)
}

/// Composite section key in `ocak-profiles.ini`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ProfileKey {
    pub model: String,
    pub ctx: Option<usize>,
    pub profile: TuneProfile,
}

impl ProfileKey {
    pub fn section_name(&self) -> String {
        match self.ctx {
            Some(c) => format!("{}@{}:{}", self.model, format_ctx_tag(c), self.profile.as_str()),
            None => format!("{}:{}", self.model, self.profile.as_str()),
        }
    }
}

impl Ord for ProfileKey {
    fn cmp(&self, other: &Self) -> Ordering {
        (self.model != "*", &self.model, self.ctx, self.profile).cmp(&(other.model != "*", &other.model, other.ctx, other.profile))
    }
}

impl PartialOrd for ProfileKey {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Optional human-readable metadata comments stored above a profile section's `OCAK_*` keys.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ProfileMeta {
    pub gpu: Option<String>,
    pub ctx: Option<usize>,
    pub prefill_tps: Option<f64>,
    pub decode_tps: Option<f64>,
    pub gain_pct: Option<f64>,
    pub fidelity: Option<String>,
}

/// One stored profile section (`[<model>@<ctx>:<profile>]`, `[<model>:<profile>]`, or `[*...]`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ProfileEntry {
    pub meta: ProfileMeta,
    pub vars: BTreeMap<String, String>,
}

/// Outcome of resolving a profile for a given `(model_hint, req_ctx, profile)`.
#[derive(Debug, Clone)]
pub struct ResolvedProfile<'a> {
    pub label: String,
    pub entry: &'a ProfileEntry,
    pub tuned_ctx: Option<usize>,
    /// True when `req_ctx` exceeded every tuned tier for this model/profile.
    pub exceeds_tuned_ctx: bool,
}

/// Parsed representation of `ocak-profiles.ini`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ProfileStore {
    pub entries: BTreeMap<ProfileKey, ProfileEntry>,
}

impl ProfileStore {
    pub fn path_in(models_dir: &Path) -> PathBuf {
        models_dir.join(PROFILES_FILE)
    }

    pub fn load(path: &Path) -> Result<Self> {
        match std::fs::read_to_string(path) {
            Ok(text) => Ok(Self::parse(&text)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(e) => Err(e).with_context(|| format!("reading {}", path.display())),
        }
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
        }
        let body = self.render();
        let tmp = path.with_extension("ini.tmp");
        std::fs::write(&tmp, &body).with_context(|| format!("writing {}", tmp.display()))?;
        if let Err(e) = std::fs::rename(&tmp, path) {
            #[cfg(windows)]
            {
                let _ = std::fs::remove_file(path);
                std::fs::rename(&tmp, path).with_context(|| format!("replacing {} ({e})", path.display()))?;
            }
            #[cfg(not(windows))]
            {
                return Err(e).with_context(|| format!("renaming {} to {}", tmp.display(), path.display()));
            }
        }
        Ok(())
    }

    pub fn parse(text: &str) -> Self {
        let mut store = Self::default();
        let mut cur: Option<ProfileKey> = None;
        for raw in text.lines() {
            let line = raw.trim();
            if line.is_empty() {
                continue;
            }
            if let Some(comment) = line.strip_prefix(';').or_else(|| line.strip_prefix('#')) {
                if let Some(key) = &cur {
                    if let Some(entry) = store.entries.get_mut(key) {
                        parse_meta_comment(comment.trim(), &mut entry.meta);
                    }
                }
                continue;
            }
            if let Some((header, rest)) = line.strip_prefix('[').and_then(|l| l.split_once(']')) {
                let trailing = rest.split([';', '#']).next().unwrap_or_default().trim();
                if trailing.is_empty() {
                    if let Some((model_part, prof_s)) = header.rsplit_once(':') {
                        if let Ok(prof) = prof_s.parse::<TuneProfile>() {
                            let (model, ctx) = match model_part.rsplit_once('@') {
                                Some((m, tag)) if parse_ctx_tag(tag).is_some() => (m.trim().to_string(), parse_ctx_tag(tag)),
                                _ => (model_part.trim().to_string(), None),
                            };
                            let key = ProfileKey { model, ctx, profile: prof };
                            store.entries.entry(key.clone()).or_default();
                            cur = Some(key);
                            continue;
                        }
                    }
                    cur = None;
                    continue;
                }
            }
            if let (Some(key), Some((k, v))) = (&cur, line.split_once('=')) {
                let k = k.trim();
                let v = v.split([';', '#']).next().unwrap_or_default().trim();
                if k.starts_with("OCAK_") && !v.is_empty() {
                    store
                        .entries
                        .entry(key.clone())
                        .or_default()
                        .vars
                        .insert(k.to_string(), v.to_string());
                }
            }
        }
        store
    }

    pub fn render(&self) -> String {
        let mut out = String::new();
        out.push_str("; Generated by `ocak tune` -- per-model, context-tiered hardware-calibrated profiles.\n");
        out.push_str("; Activate with `ocak --profile exact|balanced|turbo ...` or `ocakd --profile ...`.\n");
        out.push_str("; Explicit OCAK_* environment variables always override profile entries.\n\n");

        for (key, entry) in &self.entries {
            let _ = writeln!(out, "[{}]", key.section_name());
            if let Some(gpu) = &entry.meta.gpu {
                let _ = writeln!(out, "; gpu = {gpu}");
            }
            if let Some(ctx) = entry.meta.ctx {
                let _ = writeln!(out, "; ctx = {ctx}");
            }
            if let (Some(pf), Some(dc)) = (entry.meta.prefill_tps, entry.meta.decode_tps) {
                let gain = entry.meta.gain_pct.map(|g| format!(" ({g:+.1}% vs baseline)")).unwrap_or_default();
                let _ = writeln!(out, "; speed = {pf:.1} tok/s prefill, {dc:.1} tok/s decode{gain}");
            }
            if let Some(fid) = &entry.meta.fidelity {
                let _ = writeln!(out, "; fidelity = {fid}");
            }
            for (k, v) in &entry.vars {
                let _ = writeln!(out, "{k} = {v}");
            }
            out.push('\n');
        }
        out
    }

    /// Inserts a calibrated profile entry for `(model_id, ctx, profile)`.
    /// Also populates the unscoped fallback `(model_id, None, profile)` if none exists yet (or when
    /// `ctx` is `None`), and mirrors to wildcard `"*"` when `update_default` is true.
    pub fn set(&mut self, model_id: &str, ctx: Option<usize>, profile: TuneProfile, entry: ProfileEntry, update_default: bool) {
        let k_scoped = ProfileKey {
            model: model_id.to_string(),
            ctx,
            profile,
        };
        self.entries.insert(k_scoped, entry.clone());
        let k_unscoped = ProfileKey {
            model: model_id.to_string(),
            ctx: None,
            profile,
        };
        if ctx.is_none() || !self.entries.contains_key(&k_unscoped) {
            self.entries.insert(k_unscoped, entry.clone());
        }
        if update_default {
            let w_scoped = ProfileKey {
                model: "*".to_string(),
                ctx,
                profile,
            };
            self.entries.insert(w_scoped, entry.clone());
            let w_unscoped = ProfileKey {
                model: "*".to_string(),
                ctx: None,
                profile,
            };
            if ctx.is_none() || !self.entries.contains_key(&w_unscoped) {
                self.entries.insert(w_unscoped, entry);
            }
        }
    }

    /// Resolves a profile for `(model_hint, req_ctx, profile)` with OOM-safe context-tier
    /// selection: prefers exact ctx match, else smallest covering tier (`ctx >= req_ctx`), else
    /// largest available tier marked `exceeds_tuned_ctx = true`.
    pub fn resolve(&self, model_hint: Option<&str>, req_ctx: Option<usize>, profile: TuneProfile) -> Option<ResolvedProfile<'_>> {
        let target_model = self.match_model_name(model_hint, profile);
        if let Some(ref m) = target_model {
            if let Some(hit) = self.resolve_for_model(m, req_ctx, profile) {
                return Some(hit);
            }
        }
        self.resolve_for_model("*", req_ctx, profile)
    }

    fn match_model_name(&self, model_hint: Option<&str>, profile: TuneProfile) -> Option<String> {
        let hint = model_hint.map(canonical_model_id).filter(|s| !s.is_empty())?;
        let mut names: Vec<&str> = self
            .entries
            .keys()
            .filter(|k| k.profile == profile && k.model != "*")
            .map(|k| k.model.as_str())
            .collect();
        names.sort_unstable();
        names.dedup();
        // 1. Exact case-insensitive match.
        if let Some(&m) = names.iter().find(|&&m| m.eq_ignore_ascii_case(&hint)) {
            return Some(m.to_string());
        }
        // 2. Unique case-insensitive substring match.
        let hl = hint.to_ascii_lowercase();
        let hits: Vec<&str> = names
            .into_iter()
            .filter(|m| {
                let ml = m.to_ascii_lowercase();
                ml.contains(&hl) || hl.contains(&ml)
            })
            .collect();
        if hits.len() == 1 {
            return Some(hits[0].to_string());
        }
        None
    }

    fn resolve_for_model<'a>(&'a self, model: &str, req_ctx: Option<usize>, profile: TuneProfile) -> Option<ResolvedProfile<'a>> {
        let rows: Vec<(&ProfileKey, &ProfileEntry)> = self
            .entries
            .iter()
            .filter(|(k, _)| k.model == model && k.profile == profile)
            .collect();
        if rows.is_empty() {
            return None;
        }
        let mk = |k: &ProfileKey, e: &'a ProfileEntry, exceeds: bool| ResolvedProfile {
            label: k.section_name(),
            entry: e,
            tuned_ctx: k.ctx.or(e.meta.ctx),
            exceeds_tuned_ctx: exceeds,
        };
        if let Some(rc) = req_ctx {
            // 1. Exact ctx tag match.
            if let Some((k, e)) = rows.iter().find(|(k, _)| k.ctx == Some(rc)) {
                return Some(mk(k, e, false));
            }
            // 2. Smallest covering tier (`ctx >= req_ctx`) -- OOM-safe ceiling.
            if let Some((k, e)) = rows
                .iter()
                .filter(|(k, _)| k.ctx.is_some_and(|c| c >= rc))
                .min_by_key(|(k, _)| k.ctx.unwrap_or(usize::MAX))
            {
                return Some(mk(k, e, false));
            }
            // 3. Unscoped entry if its recorded meta.ctx covers `req_ctx` (or is unknown).
            if let Some((k, e)) = rows.iter().find(|(k, e)| k.ctx.is_none() && e.meta.ctx.is_none_or(|c| c >= rc)) {
                return Some(mk(k, e, false));
            }
            // 4. Fallback to the largest calibrated tier (caller drops downward-unsafe overrides).
            if let Some((k, e)) = rows.iter().max_by_key(|(k, e)| k.ctx.or(e.meta.ctx).unwrap_or(0)) {
                let tc = k.ctx.or(e.meta.ctx);
                let exceeds = tc.is_some_and(|c| rc > c);
                return Some(mk(k, e, exceeds));
            }
        }
        // No `req_ctx`: prefer unscoped entry, else smallest calibrated tier.
        if let Some((k, e)) = rows.iter().find(|(k, _)| k.ctx.is_none()) {
            return Some(mk(k, e, false));
        }
        rows.iter()
            .min_by_key(|(k, _)| k.ctx.unwrap_or(usize::MAX))
            .map(|(k, e)| mk(k, e, false))
    }
}

fn parse_meta_comment(comment: &str, meta: &mut ProfileMeta) {
    let Some((k, v)) = comment.split_once('=') else {
        return;
    };
    let (k, v) = (k.trim(), v.trim());
    match k {
        "gpu" => meta.gpu = Some(v.to_string()),
        "ctx" => meta.ctx = v.parse().ok(),
        "fidelity" => meta.fidelity = Some(v.to_string()),
        "speed" => {
            if let Some((pf_s, rest)) = v.split_once("tok/s prefill,") {
                meta.prefill_tps = pf_s.trim().parse().ok();
                if let Some((dc_s, tail)) = rest.split_once("tok/s decode") {
                    meta.decode_tps = dc_s.trim().parse().ok();
                    if let Some(pct) = tail
                        .split('(')
                        .nth(1)
                        .and_then(|s| s.split('%').next())
                        .and_then(|s| s.trim().parse::<f64>().ok())
                    {
                        meta.gain_pct = Some(pct);
                    }
                }
            }
        }
        _ => {}
    }
}

/// Normalizes a path, split GGUF filename (`...-00001-of-00002.gguf`), or model id into the
/// canonical catalog model id used as section prefix in `ocak-profiles.ini`.
pub fn canonical_model_id(spec: &str) -> String {
    // Strip both Unix (`/`) and Windows (`\`) path prefixes so canonicalization is identical on all OSes.
    let base = spec.rsplit(['/', '\\']).next().unwrap_or(spec);
    let p = Path::new(base);
    if let Some((prefix, _, _)) = ocak_gguf::split_name(p) {
        return prefix;
    }
    let trimmed = base.strip_suffix(".gguf").or_else(|| base.strip_suffix(".GGUF")).unwrap_or(base);
    trimmed.trim().to_string()
}

/// Returns true if `(k, v)` is unsafe to apply when the requested context exceeds the profile's
/// calibrated context (e.g. `OCAK_RBA_KV=0` calibrated at 32K would OOM VRAM at 128K+).
fn is_unsafe_above_tuned_ctx(k: &str, v: &str) -> bool {
    k == "OCAK_RBA_KV" && matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false")
}

/// Outcome of applying a profile before starting the runtime.
#[derive(Debug, Clone)]
pub struct AppliedProfile {
    pub source: String,
    pub applied: Vec<(String, String)>,
    pub skipped_by_env: Vec<String>,
    pub dropped_for_ctx_safety: Vec<String>,
    pub tuned_ctx: Option<usize>,
    pub exceeds_tuned_ctx: bool,
}

/// Loads `<models-dir>/ocak-profiles.ini` and sets every `OCAK_*` variable from the resolved
/// profile that is not already explicitly present in the process environment.
///
/// MUST be called in `main()` before worker threads are spawned.
pub fn apply_profile_before_threads(
    models_dir: &Path,
    model_hint: Option<&str>,
    req_ctx: Option<usize>,
    profile: TuneProfile,
) -> Result<AppliedProfile> {
    let path = ProfileStore::path_in(models_dir);
    let store = ProfileStore::load(&path)?;
    let (source, vars, tuned_ctx, exceeds_tuned_ctx) = match store.resolve(model_hint, req_ctx, profile) {
        Some(res) => (
            format!("{} [{}]", path.display(), res.label),
            res.entry.vars.clone(),
            res.tuned_ctx,
            res.exceeds_tuned_ctx,
        ),
        None => {
            bail!(
                "no '{}' profile found in {} (run `ocak tune --model <model>` first)",
                profile.as_str(),
                path.display()
            );
        }
    };

    let mut applied = Vec::new();
    let mut skipped_by_env = Vec::new();
    let mut dropped_for_ctx_safety = Vec::new();
    for (k, v) in vars {
        if std::env::var_os(&k).is_some() {
            skipped_by_env.push(k);
        } else if exceeds_tuned_ctx && is_unsafe_above_tuned_ctx(&k, &v) {
            dropped_for_ctx_safety.push(format!("{k}={v}"));
        } else {
            // SAFETY: called single-threaded in `main()` before Tokio or any worker threads spawn.
            std::env::set_var(&k, &v);
            applied.push((k, v));
        }
    }
    Ok(AppliedProfile {
        source,
        applied,
        skipped_by_env,
        dropped_for_ctx_safety,
        tuned_ctx,
        exceeds_tuned_ctx,
    })
}

/// Formats a variable map as ready-to-copy shell and systemd snippets.
pub fn format_env_snippets(section: &str, vars: &BTreeMap<String, String>) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "# [{section}]");
    if vars.is_empty() {
        out.push_str("# (defaults -- no OCAK_* overrides needed)\n");
        return out;
    }
    #[cfg(windows)]
    {
        out.push_str("# PowerShell:\n");
        for (k, v) in vars {
            let _ = writeln!(out, "$env:{k} = \"{v}\"");
        }
    }
    out.push_str("# bash / sh:\n");
    for (k, v) in vars {
        let _ = writeln!(out, "export {k}={v}");
    }
    out.push_str("# systemd unit:\n");
    for (k, v) in vars {
        let _ = writeln!(out, "Environment=\"{k}={v}\"");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ctx_tag_roundtrip() {
        assert_eq!(format_ctx_tag(32_768), "32k");
        assert_eq!(format_ctx_tag(65_536), "64k");
        assert_eq!(format_ctx_tag(131_072), "128k");
        assert_eq!(format_ctx_tag(262_144), "256k");
        assert_eq!(format_ctx_tag(524_288), "512k");
        assert_eq!(format_ctx_tag(1_048_576), "1m");
        assert_eq!(format_ctx_tag(1_000_000), "1000000");

        for &c in &[16_384, 32_768, 65_536, 131_072, 262_144, 524_288, 1_048_576, 1_000_000] {
            assert_eq!(parse_ctx_tag(&format_ctx_tag(c)), Some(c));
        }
        assert_eq!(parse_ctx_tag("128K"), Some(131_072));
        assert_eq!(parse_ctx_tag("1M"), Some(1_048_576));
        assert_eq!(parse_ctx_tag("notactx"), None);
    }

    #[test]
    fn roundtrip_parse_render_and_context_tier_resolve() {
        let mut store = ProfileStore::default();
        let mut v32 = BTreeMap::new();
        v32.insert("OCAK_EXPERT_DISK_CACHE".into(), "1".into());
        v32.insert("OCAK_RBA_KV".into(), "0".into());
        store.set(
            "Qwen4-35B-A3B-IQ3_S",
            Some(32_768),
            TuneProfile::Exact,
            ProfileEntry {
                meta: ProfileMeta {
                    gpu: Some("AMD Radeon RX 6700S".into()),
                    ctx: Some(32_768),
                    prefill_tps: Some(229.7),
                    decode_tps: Some(22.1),
                    gain_pct: Some(55.9),
                    fidelity: Some("100% lossless".into()),
                },
                vars: v32.clone(),
            },
            true,
        );

        let mut v128 = BTreeMap::new();
        v128.insert("OCAK_EXPERT_DISK_CACHE".into(), "1".into());
        v128.insert("OCAK_RBA_KV".into(), "1".into());
        v128.insert("OCAK_RBA_COLD".into(), "nvme".into());
        store.set(
            "Qwen4-35B-A3B-IQ3_S",
            Some(131_072),
            TuneProfile::Exact,
            ProfileEntry {
                meta: ProfileMeta {
                    gpu: Some("AMD Radeon RX 6700S".into()),
                    ctx: Some(131_072),
                    prefill_tps: Some(210.0),
                    decode_tps: Some(18.5),
                    gain_pct: Some(40.0),
                    fidelity: Some("100% lossless".into()),
                },
                vars: v128.clone(),
            },
            true,
        );

        let rendered = store.render();
        let parsed = ProfileStore::parse(&rendered);
        assert_eq!(parsed, store);

        // Exact 32K tier match via full split path.
        let r32 = parsed
            .resolve(
                Some(r"C:\models\Qwen4-35B-A3B-IQ3_S-00001-of-00002.gguf"),
                Some(32_768),
                TuneProfile::Exact,
            )
            .expect("should resolve 32k");
        assert_eq!(r32.label, "Qwen4-35B-A3B-IQ3_S@32k:exact");
        assert!(!r32.exceeds_tuned_ctx);
        assert_eq!(r32.entry.vars, v32);

        // Ceiling tier selection: 96K picks 128K (OOM-safe), 8K picks 32K.
        let r96 = parsed.resolve(Some("qwen4"), Some(98_304), TuneProfile::Exact).unwrap();
        assert_eq!(r96.label, "Qwen4-35B-A3B-IQ3_S@128k:exact");
        assert!(!r96.exceeds_tuned_ctx);
        assert_eq!(r96.entry.vars, v128);

        let r8 = parsed.resolve(Some("qwen4"), Some(8_192), TuneProfile::Exact).unwrap();
        assert_eq!(r8.label, "Qwen4-35B-A3B-IQ3_S@32k:exact");
        assert!(!r8.exceeds_tuned_ctx);

        // Request exceeding largest tier flags `exceeds_tuned_ctx` so downward-unsafe overrides are dropped.
        let r512 = parsed.resolve(Some("qwen4"), Some(524_288), TuneProfile::Exact).unwrap();
        assert_eq!(r512.label, "Qwen4-35B-A3B-IQ3_S@128k:exact");
        assert!(r512.exceeds_tuned_ctx);
        assert!(is_unsafe_above_tuned_ctx("OCAK_RBA_KV", "0"));
        assert!(!is_unsafe_above_tuned_ctx("OCAK_RBA_KV", "1"));

        // Unknown model falls back to wildcard tier.
        let rw = parsed.resolve(Some("OtherModel"), Some(131_072), TuneProfile::Exact).unwrap();
        assert_eq!(rw.label, "*@128k:exact");
    }

    #[test]
    fn canonical_model_id_strips_split_and_extension() {
        assert_eq!(
            canonical_model_id(r"C:\Users\alcod\models\Qwen4-Heretic-00001-of-00002.gguf"),
            "Qwen4-Heretic"
        );
        assert_eq!(canonical_model_id("/home/barbicane/models/NemoChonk-IQ3_S.gguf"), "NemoChonk-IQ3_S");
        assert_eq!(canonical_model_id("Qwen3.5-4B"), "Qwen3.5-4B");
    }

    #[test]
    fn profile_from_str_aliases() {
        assert_eq!("exact".parse::<TuneProfile>().unwrap(), TuneProfile::Exact);
        assert_eq!("fidelity".parse::<TuneProfile>().unwrap(), TuneProfile::Exact);
        assert_eq!("balanced".parse::<TuneProfile>().unwrap(), TuneProfile::Balanced);
        assert_eq!("turbo".parse::<TuneProfile>().unwrap(), TuneProfile::Turbo);
        assert!("invalid".parse::<TuneProfile>().is_err());
    }
}
