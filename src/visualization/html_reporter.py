import os
import html

def risk_badge(prob):
    if prob >= 0.75:
        return "High Pathogenicity Risk", "#ef4444"
    elif prob >= 0.50:
        return "Moderate / Likely Pathogenic", "#f59e0b"
    elif prob >= 0.25:
        return "Uncertain / Likely Benign", "#38bdf8"
    else:
        return "Low Risk / Likely Benign", "#22c55e"

def render_variant_html(item):
    label_txt, color = risk_badge(item["prob"])
    pct = item["prob"] * 100.0
    match_str = "N/A (Unknown / Exploratory)"
    if item["true_label"] in (0, 1):
        pred = 1 if item["prob"] >= 0.5 else 0
        match_str = "✅ Match" if pred == item["true_label"] else "❌ Mismatch"

    rows_html = ""
    for feat, val, attr in item["top_attrs"]:
        bar_w = min(100, int(abs(attr) / max(item["max_attr"], 1e-6) * 100))
        bar_col = "#ef4444" if attr > 0 else "#22c55e"
        direction = "↑ Pathogenic" if attr > 0 else "↓ Benign"
        rows_html += f"""
        <tr>
            <td><code>{html.escape(feat)}</code></td>
            <td>{val:.3f}</td>
            <td style="color:{bar_col};font-weight:600;">{attr:+.4f} ({direction})</td>
            <td style="width:180px;">
                <div style="background:#27272a;border-radius:6px;height:10px;overflow:hidden;">
                    <div style="background:{bar_col};width:{bar_w}%;height:10px;"></div>
                </div>
            </td>
        </tr>"""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>{html.escape(item['title'])} — Variant Report</title>
<style>
  body {{
    background:#050507; color:#f4f4f5; font-family:Inter,system-ui,-apple-system,sans-serif;
    margin:0; padding:2rem; line-height:1.5;
  }}
  .card {{
    max-width:920px; margin:0 auto; background:rgba(24,24,27,0.82);
    border:1px solid rgba(113,113,122,0.35); border-radius:16px; padding:2rem;
    box-shadow:0 20px 50px rgba(0,0,0,0.6);
  }}
  .header {{ display:flex; justify-content:space-between; align-items:flex-start; gap:1rem; flex-wrap:wrap; }}
  h1 {{ margin:0 0 0.25rem 0; font-size:1.6rem; }}
  .sub {{ color:#a1a1aa; font-size:0.92rem; }}
  .badge {{
    padding:0.45rem 0.9rem; border-radius:999px; font-weight:600; font-size:0.85rem;
    background:{color}22; color:{color}; border:1px solid {color}66;
  }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:1rem; margin:1.5rem 0; }}
  .metric {{ background:#09090b; border:1px solid #27272a; border-radius:12px; padding:1rem; }}
  .metric .lbl {{ color:#a1a1aa; font-size:0.8rem; margin-bottom:0.25rem; }}
  .metric .val {{ font-size:1.35rem; font-weight:700; color:#f4f4f5; }}
  .prob-bar {{ background:#27272a; height:14px; border-radius:999px; overflow:hidden; margin:0.5rem 0 1.5rem 0; }}
  .prob-fill {{ background:{color}; height:14px; width:{pct:.1f}%; }}
  table {{ width:100%; border-collapse:collapse; margin-top:0.75rem; font-size:0.9rem; }}
  th, td {{ text-align:left; padding:0.65rem 0.75rem; border-bottom:1px solid #27272a; }}
  th {{ color:#a1a1aa; font-weight:600; }}
  code {{ background:#18181b; padding:0.15rem 0.35rem; border-radius:4px; color:#e4e4e7; }}
  .seq {{
    font-family:ui-monospace,SFMono-Regular,Menlo,monospace; background:#09090b;
    border:1px solid #27272a; padding:0.85rem; border-radius:10px; overflow-x:auto;
    letter-spacing:0.06em; font-size:0.88rem;
  }}
  .mut {{ color:{color}; font-weight:700; text-decoration:underline; }}
  .footer {{ margin-top:2rem; padding-top:1rem; border-top:1px solid #27272a; color:#71717a; font-size:0.8rem; }}
  a {{ color:#e4e4e7; }}
</style>
</head>
<body>
<div class="card">
  <div class="header">
    <div>
      <h1>🧬 {html.escape(item['title'])}</h1>
      <div class="sub">{html.escape(item['subtitle'])}</div>
    </div>
    <div class="badge">{html.escape(label_txt)}</div>
  </div>

  <div class="grid">
    <div class="metric"><div class="lbl">Pathogenicity Probability</div><div class="val" style="color:{color};">{pct:.2f}%</div></div>
    <div class="metric"><div class="lbl">Category / Ground Truth</div><div class="val" style="font-size:1.05rem;">{html.escape(item['category'])}</div></div>
    <div class="metric"><div class="lbl">Evaluation Status</div><div class="val" style="font-size:1.05rem;">{html.escape(match_str)}</div></div>
    <div class="metric"><div class="lbl">Grantham Distance</div><div class="val">{item['grantham']:.1f}</div></div>
  </div>

  <div class="prob-bar"><div class="prob-fill"></div></div>

  <h3>Local Protein Sequence Context (41-aa window, mutation highlighted)</h3>
  <div class="seq">{html.escape(item['seq_left'])}<span class="mut">[{html.escape(item['ref_aa'])}→{html.escape(item['alt_aa'])}]</span>{html.escape(item['seq_right'])}</div>

  <h3>Top Biochemical Feature Attributions (Local Grad × Input)</h3>
  <table>
    <thead><tr><th>Feature</th><th>Raw Value</th><th>Attribution</th><th>Relative Impact</th></tr></thead>
    <tbody>{rows_html}</tbody>
  </table>

  <div class="footer">
    <strong>Model:</strong> RegularizedHybridNet (ESM-2 3B 512-aa + 36 BioChem/DNA features, Fold 1 Gene-Held-Out checkpoint).<br>
    <strong>Disclaimer:</strong> Computational predictions are research aids only and are NOT intended for clinical diagnosis.
    &nbsp;|&nbsp; <a href="index.html">← Back to All Reports</a>
  </div>
</div>
</body>
</html>"""

def generate_html_reports(items, out_dir="results/reports"):
    os.makedirs(out_dir, exist_ok=True)
    index_rows = []
    for item in items:
        out_file = os.path.join(out_dir, f"{item['id']}.html")
        with open(out_file, "w", encoding="utf-8") as f:
            f.write(render_variant_html(item))
        label_txt, color = risk_badge(item["prob"])
        index_rows.append((item["id"], item["title"], item["category"], f"{item['prob']*100:.2f}%", label_txt, color))

    cards = ""
    for sid, title, cat, pct, lbl, col in index_rows:
        cards += f"""
        <tr>
            <td><a href="{html.escape(sid)}.html"><strong>{html.escape(title)}</strong></a></td>
            <td>{html.escape(cat)}</td>
            <td style="color:{col};font-weight:700;">{pct}</td>
            <td>{html.escape(lbl)}</td>
            <td><a href="{html.escape(sid)}.html">Open Report →</a></td>
        </tr>"""

    index_html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8"><title>Variant Reports Index</title>
<style>
  body {{ background:#050507; color:#f4f4f5; font-family:Inter,system-ui,sans-serif; padding:2rem; }}
  .wrap {{ max-width:960px; margin:0 auto; background:rgba(24,24,27,0.82); border:1px solid #3f3f46; border-radius:16px; padding:2rem; }}
  table {{ width:100%; border-collapse:collapse; margin-top:1rem; }}
  th, td {{ text-align:left; padding:0.75rem; border-bottom:1px solid #27272a; }}
  th {{ color:#a1a1aa; }}
  a {{ color:#f4f4f5; text-decoration:none; }} a:hover {{ text-decoration:underline; }}
</style></head><body>
<div class="wrap">
  <h1>🧬 Variant Pathogenicity HTML Reports (512-aa ESM-2 3B Hybrid)</h1>
  <p style="color:#a1a1aa;">Generated automatically by the prediction pipeline. Click any variant to inspect its full explainability report.</p>
  <table><thead><tr><th>Variant</th><th>Category</th><th>Probability</th><th>Prediction</th><th>Report</th></tr></thead><tbody>{cards}</tbody></table>
</div></body></html>"""

    index_path = os.path.join(out_dir, "index.html")
    with open(index_path, "w", encoding="utf-8") as f:
        f.write(index_html)
    return index_path
