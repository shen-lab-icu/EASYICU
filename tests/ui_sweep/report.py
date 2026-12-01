"""Build an offline gallery from a completed synthetic sweep."""

import struct
from collections import Counter, defaultdict
from html import escape

from tests.ui_sweep.artifacts import INPUT_ERRORS, artifact, cli, load_sweep
from tests.ui_sweep.ledger import normalize

COLORS = {
    "text_overlap": "#d12658",
    "horizontal_overflow": "#a74c00",
    "chrome_scrollbar": "#8047c0",
    "empty_page": "#941025",
    "axe_violation": "#2265bc",
    "clipped_text": "#197d65",
    "truncated_title": "#466b13",
    "outside_viewport": "#00819c",
    "console_error": "#774b38",
    "network_error": "#4b5969",
}
HEAD = """
<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self' file:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'">
<title>EasyICU UI sweep</title>
<style>
:root {font: 15px/1.5 system-ui, sans-serif; color:#182536; background:#f4f6fa}
body {max-width: 1320px; margin: 2rem auto; padding: 0 1.3rem}
h1,h2,h3,p {margin: 0 0 .55rem} h3 {color:#455771} a {color:#2257a1}
table {border-collapse: collapse; margin: .8rem 0 1.5rem}
th,td {padding: .2rem .9rem; text-align: left; border-bottom: 1px solid #cad2e0}
select {font: inherit; margin: 0 .8rem .5rem .3rem; max-width: 95%}
.screen {border-top: 2px solid #b5c3d8; padding: 1rem 0} .state {margin: 0 0 1.4rem}
.grid {display: grid; grid-template-columns: repeat(auto-fit,minmax(min(100%,300px),1fr)); gap: .8rem}
article {background: white; border: 1px solid #cad2e0; padding:.65rem; min-width: 0}
.preview {max-height: min(46vh,360px); overflow: auto; border: 1px solid #e1e6ef}
.image {position: relative} img {display:block; width:100%; height:auto}
.box {position:absolute; box-sizing:border-box; border:2px solid var(--check); pointer-events:none}
ul {margin: .55rem 0 0; padding: 0 0 0 1.15rem; overflow-wrap: anywhere}
li::marker,th[data-total]::before {color:var(--check)} th[data-total]::before {content:"■ "}
[hidden] {display:none !important}
</style>
<h1>EasyICU UI sweep</h1>
"""
SCRIPT = """
const filters = Object.fromEntries([...document.querySelectorAll('select')].map(x => [x.id,x]));
function update() {
  const {check, lang, viewport} = Object.fromEntries(Object.entries(filters).map(([k,v]) => [k,v.value]));
  const totals = {};
  for (const card of document.querySelectorAll('article')) {
    const rows = card.querySelectorAll('li');
    card.hidden = Boolean((lang && card.dataset.lang !== lang) || (viewport && card.dataset.viewport !== viewport)
      || (check && ![...rows].some(row => row.dataset.check === check)));
    for (const item of card.querySelectorAll('[data-check]')) {
      item.hidden = Boolean(check && item.dataset.check !== check);
      if (!card.hidden && !item.hidden && item.matches('li')) {
        totals[item.dataset.check] = (totals[item.dataset.check] || 0) + 1;
      }
    }
  }
  for (const group of document.querySelectorAll('.state, .screen')) group.hidden = !group.querySelector('article:not([hidden])');
  for (const count of document.querySelectorAll('[data-total]')) count.nextElementSibling.textContent = totals[count.dataset.total] || 0;
  document.getElementById('empty').hidden = Boolean(document.querySelector('article:not([hidden])'));
}
for (const filter of Object.values(filters)) filter.addEventListener('change', update);
"""


def thumbnail(root, shot, findings):
    with artifact(root / shot).open("rb") as image:
        signature, width, height = struct.unpack(">16sII", image.read(24))
    if signature != b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR" or not width or not height:
        raise ValueError("invalid screenshot header")
    boxes, items = [], []
    for row in findings:
        check = row["check"]
        color = f"--check:{COLORS[check]}"
        label = escape(" / ".join(map(normalize, row["selectors"])))
        items.append(
            f'<li data-check="{check}" style="{color}">{check} · {row["severity"]} <code>{label}</code></li>'
        )
        for box in row["boxes"]:
            x, y, w, h = (box[k] for k in ("x", "y", "w", "h"))
            if any(type(n) is not int for n in (x, y, w, h)):
                raise ValueError("invalid screenshot box")
            left, top = max(0, x), max(0, y)
            right, bottom = min(width, x + w), min(height, y + h)
            if right > left and bottom > top:
                styles = f"left:{left / width:.5%};top:{top / height:.5%};width:{(right - left) / width:.5%};height:{(bottom - top) / height:.5%}"
                boxes.append(
                    f'<span class="box" data-check="{check}" style="{color};{styles}"></span>'
                )
    return (
        f'<div class="preview"><div class="image"><img loading="lazy" src="{shot}" '
        f'width="{width}" height="{height}" alt="Sweep screenshot">{"".join(boxes)}</div></div>'
        + (f"<ul>{''.join(items)}</ul>" if items else "<p>No findings</p>")
    )


def render(root, shots, rows):
    by_shot, screens = defaultdict(list), defaultdict(lambda: defaultdict(list))
    for row in rows:
        by_shot[row["screenshot"]].append(row)
    for shot, (screen, state, lang, vp) in shots.items():
        screens[screen][state].append(
            f'<article data-lang="{lang}" data-viewport="{vp}"><p><b>{lang} · {vp}</b> '
            f'<a href="{shot}">Open screenshot</a></p>{thumbnail(root, shot, by_shot[shot])}</article>'
        )
    counts = Counter(r["check"] for r in rows)
    page = [HEAD, f"<p>{len(shots)} screenshots · {len(rows)} findings</p>"]
    filters = {
        "check": counts,
        "lang": {v[2] for v in shots.values()},
        "viewport": {v[3] for v in shots.values()},
    }
    for key, values in filters.items():
        label = "Language" if key == "lang" else key.title()
        options = "".join(f'<option value="{v}">{v}</option>' for v in sorted(values))
        page.append(
            f'<label>{label}<select id="{key}"><option value="">All</option>{options}</select></label>'
        )
    page.append("<table><thead><tr><th>Check</th><th>Findings</th></tr></thead><tbody>")
    for check, count in sorted(counts.items()):
        page.append(
            f'<tr><th scope="row" data-total="{check}" style="--check:{COLORS[check]}">{check}</th><td>{count}</td></tr>'
        )
    page.append(
        '</tbody></table><p id="empty" hidden>No screenshots match the filters.</p>'
    )
    for screen, states in screens.items():
        page.append(f'<section class="screen"><h2>{screen}</h2>')
        for state, cards in states.items():
            page.append(
                f'<section class="state"><h3>{state}</h3><div class="grid">{"".join(cards)}</div></section>'
            )
        page.append("</section>")
    return "\n".join([*page, f"<script>{SCRIPT}</script></html>"])


def main():
    parser = cli(__doc__)
    args = parser.parse_args()
    try:
        root, shots, rows = load_sweep(args.sweep_dir)
        output = root / "report.html"
        artifact(output, optional=True)
        output.write_text(render(root, shots, rows), encoding="utf-8")
    except (*INPUT_ERRORS, struct.error):
        parser.error("invalid or incomplete sweep artifacts")


if __name__ == "__main__":
    main()
