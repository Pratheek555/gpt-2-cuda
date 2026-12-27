#!/usr/bin/env python3
"""
Generates a self-contained T3-compatible HTML dashboard from `models/checkpoint_status.json`
so we can visually render our live checkpoint progress + error/latency bars after every kernel!
"""

import argparse
import json
import os


def build_html(status_path: str) -> str:
    with open(status_path, "r", encoding="utf-8") as fp:
        data = json.load(fp)

    passed = data["passed"]
    total = data["total"]
    pct = int(round(100.0 * passed / total))
    mode = data["mode"].upper()
    cps = data["checkpoints"]

    # Find first unpassed checkpoint to spotlight
    next_cp = next((c for c in cps if not c["passed"]), None)

    rows_html = []
    for i, c in enumerate(cps):
        is_pass = c["passed"]
        is_next = (next_cp is not None and c["id"] == next_cp["id"])
        cls = "cp-card pass" if is_pass else ("cp-card next" if is_next else "cp-card todo")
        badge_cls = "b-pass" if is_pass else ("b-next" if is_next else "b-todo")
        badge_txt = "PASS ✓" if is_pass else ("UP NEXT →" if is_next else "TODO")

        if c["id"] == "CP8":
            metric_txt = f"{data['matches']} / {data['gen_steps']} tokens"
            tol_txt = "exact greedy match"
        else:
            metric_txt = f"err: {c['max_diff']:.2e}"
            tol_txt = f"tol: < {c['tol']:.0e}"

        rows_html.append(f"""
        <div class="{cls}">
          <div class="cp-top">
            <span class="cp-id">{c['id']}</span>
            <span class="cp-badge {badge_cls}">{badge_txt}</span>
          </div>
          <div class="cp-name">{c['name']}</div>
          <div class="cp-file">{c['file']}</div>
          <div class="cp-metrics">
            <span>{metric_txt}</span>
            <span class="muted">{tol_txt}</span>
          </div>
        </div>
        """)

    cards_joined = "\n".join(rows_html)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: var(--font-sans, system-ui, -apple-system, sans-serif);
    color: var(--foreground);
    line-height: 1.45;
  }}
  .stack {{ display: flex; flex-direction: column; gap: 16px; }}
  .box {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius, 10px);
    padding: 16px;
  }}
  .header-row {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 10px;
    flex-wrap: wrap;
    gap: 8px;
  }}
  .h-title {{ font-size: 15px; font-weight: 700; }}
  .h-sub {{ font-size: 12px; font-family: var(--font-mono, monospace); color: var(--muted-foreground, #888); }}
  .pbar-wrap {{
    height: 14px;
    width: 100%;
    background: var(--secondary);
    border: 1px solid var(--border);
    border-radius: 999px;
    overflow: hidden;
  }}
  .pbar-fill {{
    height: 100%;
    width: {max(pct, 3)}%;
    background: {'var(--success, #22c55e)' if passed > 0 else 'var(--warning, #eab308)'};
  }}
  .meta-strip {{
    display: flex;
    gap: 14px;
    flex-wrap: wrap;
    margin-top: 10px;
    font-size: 11.5px;
    font-family: var(--font-mono, monospace);
    color: var(--muted-foreground, #999);
  }}
  .meta-strip b {{ color: var(--foreground); }}

  .grid {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 10px;
  }}
  @media (max-width: 640px) {{
    .grid {{ grid-template-columns: repeat(2, 1fr); }}
  }}
  .cp-card {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius, 10px);
    padding: 12px;
    display: flex;
    flex-direction: column;
    gap: 6px;
  }}
  .cp-card.pass {{
    border-color: var(--success, #22c55e);
    background: rgba(34, 197, 94, 0.07);
  }}
  .cp-card.next {{
    border-color: var(--warning, #eab308);
    box-shadow: 0 0 0 1px var(--warning, #eab308);
    background: var(--warning-surface, rgba(234, 179, 8, 0.08));
  }}
  .cp-top {{
    display: flex;
    justify-content: space-between;
    align-items: center;
  }}
  .cp-id {{
    font-family: var(--font-mono, monospace);
    font-size: 12px;
    font-weight: 800;
  }}
  .cp-badge {{
    font-family: var(--font-mono, monospace);
    font-size: 9.5px;
    font-weight: 700;
    padding: 2px 6px;
    border-radius: 999px;
  }}
  .b-pass {{ background: rgba(34,197,94,0.18); color: var(--success, #22c55e); }}
  .b-next {{ background: rgba(234,179,8,0.22); color: var(--warning, #eab308); }}
  .b-todo {{ background: var(--secondary); color: var(--muted-foreground, #888); }}

  .cp-name {{ font-size: 12.5px; font-weight: 700; min-height: 34px; }}
  .cp-file {{
    font-family: var(--font-mono, monospace);
    font-size: 10.5px;
    color: var(--primary, #60a5fa);
    background: var(--code-background, var(--secondary));
    padding: 2px 6px;
    border-radius: 4px;
    width: fit-content;
  }}
  .cp-metrics {{
    margin-top: auto;
    padding-top: 6px;
    border-top: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    font-family: var(--font-mono, monospace);
    font-size: 10.5px;
  }}
  .muted {{ color: var(--muted-foreground, #888); font-size: 10px; }}

  /* Spotlight Card for CP1 */
  .spotlight-title {{
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--warning, #eab308);
    margin-bottom: 8px;
  }}
  .diagram {{
    display: grid;
    grid-template-columns: 1fr auto 1fr auto 1.1fr;
    gap: 8px;
    align-items: center;
    margin-top: 8px;
  }}
  .tbox {{
    background: var(--code-background, var(--secondary));
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px;
    font-family: var(--font-mono, monospace);
    font-size: 11px;
  }}
  .tbox b {{ display: block; font-size: 12px; margin-bottom: 3px; color: var(--foreground); }}
  .op {{ font-size: 18px; font-weight: 800; text-align: center; color: var(--warning, #eab308); }}
</style>
</head>
<body>
<div class="stack">

  <div class="box">
    <div class="header-row">
      <div class="h-title">Live GPU Checkpoint Board — GTX 1650 ({mode} Kernels)</div>
      <div class="h-sub">{passed} / {total} Checkpoints Green ({pct}%)</div>
    </div>
    <div class="pbar-wrap"><div class="pbar-fill"></div></div>
    <div class="meta-strip">
      <span>Weights: <b>474.84 MiB</b> (loaded ✓)</span>
      <span>KV Cache: <b>72.00 MiB</b></span>
      <span>Scratch Acts: <b>93.19 MiB</b></span>
      <span>Total Arena VRAM: <b>640.03 MiB / 4096 MiB (15.6%)</b></span>
    </div>
  </div>

  <div class="grid">
    {cards_joined}
  </div>

  <div class="box">
    <div class="spotlight-title">Up Next — CP1 Visual Blueprint: Token + Positional Embedding (T=9, C=768)</div>
    <div style="font-size:12.5px; margin-bottom:6px;">
      1D Grid over <b>total = T × C = 6,912 floats</b> (27 blocks × 256 threads). Each thread <code>idx</code> computes <code>t = idx / C</code> (which token, 0..8) and <code>c = idx % C</code> (which embedding channel, 0..767):
    </div>
    <div class="diagram">
      <div class="tbox">
        <b>wte [50304, 768]</b>
        tok = d_tokens[t]<br>
        wte[tok * C + c]
      </div>
      <div class="op">+</div>
      <div class="tbox">
        <b>wpe [1024, 768]</b>
        pos = pos_offset + t<br>
        wpe[pos * C + c]
      </div>
      <div class="op">=</div>
      <div class="tbox" style="border-color: var(--warning, #eab308);">
        <b>out [T, 768]</b>
        out[t * C + c]<br>
        <i>(= out[idx])</i>
      </div>
    </div>
  </div>

</div>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", default="models/checkpoint_status.json")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    html = build_html(args.json)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fp:
        fp.write(html)
    print(f"[Dashboard] Wrote visual HTML -> {args.out}")


if __name__ == "__main__":
    main()
