#!/usr/bin/env bash
# Real-prompt prefill/decode/MTP check with `ocak run` (the bench counting prompt accepts every draft).
# Usage: scripts/real_prompt_bench.sh <model.gguf> [backend=hip] [max_tokens=128] [reps=1]
# Env vars pass through for A/B runs, e.g. OCAK_QWEN4_DECODE_FUSE=0 scripts/real_prompt_bench.sh model.gguf
set -euo pipefail
export LC_ALL=C

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ocak="${OCAK_BIN:-$repo_dir/target/release/ocak}"
model="${1:?usage: $0 <model.gguf> [backend] [max_tokens] [reps]}"
backend="${2:-hip}"
max_tokens="${3:-128}"
reps="${4:-1}"
if [[ ! -x "$ocak" ]]; then
    echo "missing $ocak; build with: cargo +1.97.0 build --release -p ocak-cli" >&2
    exit 1
fi
if [[ ! -f "$model" ]]; then
    echo "missing model: $model" >&2
    exit 1
fi

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

cat > "$work/code.txt" <<'EOF'
Fix the bug in this Rust function. Return only the corrected function in a code block.

```rust
fn parse_port(s: &str) -> u16 {
    let mut out: u16 = 0;
    for b in s.bytes() {
        out = out * 10 + (b - b'0') as u16;
    }
    out
}
```
The function should return 0 for an empty string or any non-digit byte, and must not overflow.
EOF

cat > "$work/json.txt" <<'EOF'
Edit this JSON object: set "timeout_ms" to 1500, rename "retries" to "max_retries", and enable "streaming". Return only the edited JSON.

{
  "host": "127.0.0.1",
  "port": 8080,
  "timeout_ms": 500,
  "retries": 3,
  "streaming": false,
  "features": ["auth", "metrics", "tracing"]
}
EOF

cat > "$work/story.txt" <<'EOF'
Write the opening of a seaside mystery story, about 120 words. Start with the lighthouse keeper finding something on the beach at dawn. Do not explain the mystery yet.
EOF

cat > "$work/turkish.txt" <<'EOF'
İstanbul'da yaşayan bir balıkçının sabah rutinini anlatan kısa ve akıcı bir paragraf yaz. Yaklaşık 100 kelime olsun.
EOF

{
    head -c 18500 "$repo_dir/docs/PERFORMANCE.md"
    printf '\n\nSummarize the three most important performance findings in this document in three short bullet points.\n'
} > "$work/doc.txt"

printf '| Prompt | Rep | Prompt tok | Prefill tok/s | Decode tok | Decode tok/s | MTP |\n'
printf '|---|---:|---:|---:|---:|---:|---|\n'
for name in code json story turkish doc; do
    for rep in $(seq 1 "$reps"); do
        err="$work/${name}_${rep}.err"
        "$ocak" run --model "$model" --backend "$backend" --no-think --max-tokens "$max_tokens" \
            --prompt-file "$work/$name.txt" > "$work/${name}_${rep}.txt" 2> "$err"
        stats="$(grep '^prompt:' "$err" | tail -n 1 || true)"
        if [[ -z "$stats" ]]; then
            echo "ocak run failed for $name (rep $rep); stderr tail:" >&2
            tail -n 20 "$err" >&2
            exit 1
        fi
        # prompt: 135 tok (cache=0) 492.1 tok/s | decode: 128 tok 90.5 tok/s | mtp: 72/78 (92%)
        read -r prompt_tok prefill decode_tok decode mtp < <(awk '{
            mtp = (NF >= 15) ? $15 " " $16 : "-";
            print $2, $5, $9, $11, mtp
        }' <<< "$stats")
        printf '| %s | %s | %s | %s | %s | %s | %s |\n' "$name" "$rep" "$prompt_tok" "$prefill" "$decode_tok" "$decode" "$mtp"
    done
done
