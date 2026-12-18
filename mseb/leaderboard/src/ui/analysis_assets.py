# Copyright 2026 The MSEB Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CSS and page-head JavaScript used only by the Analysis view.

Kept out of ``styles.py`` and ``app.py`` so the Analysis charts' styling and
interactivity live next to the code that renders them (``analysis_figures.py``,
``analysis_conditions.py``, and ``tabs/analysis_tab.py``).
"""

# Appended to CUSTOM_CSS; uses the theme variables defined there.
ANALYSIS_CSS = """
/* ==========================================================================
   Analysis view (Plotly charts, sandboxed chart iframes, and inline SVG)
   ========================================================================== */
.mseb-an-controls,
.mseb-an-section {
    background: var(--bg-card) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: 0.75rem !important;
    padding: 0.8rem 1rem !important;
    margin-bottom: 0.85rem !important;
    gap: 0.75rem !important;
}

.mseb-an-controls,
.mseb-an-subcontrols {
    align-items: flex-end !important;
    flex-wrap: wrap !important;
    gap: 0.75rem !important;
}

.mseb-an-title {
    font-size: 1.05rem;
    font-weight: 700;
    color: var(--text-main);
}

.mseb-an-title-sub {
    font-size: 0.95rem;
    margin-top: 0.5rem;
}

.mseb-an-desc {
    font-size: 0.82rem;
    color: var(--text-subtle);
    margin-top: 0.2rem;
}

.mseb-analysis-plot {
    min-height: 460px;
}

.mseb-analysis-iframe {
    display: block;
    width: 100%;
    border: 0;
    background: transparent;
}

.mseb-an-empty {
    padding: 1.25rem;
    border: 1px dashed var(--border-strong);
    border-radius: 0.6rem;
    color: var(--text-subtle);
    background: var(--bg-subtle);
    font-size: 0.85rem;
    text-align: center;
}

.mseb-an-card {
    display: flex;
    flex-direction: column;
    gap: 0.65rem;
}

.mseb-an-card-header {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 0.75rem;
    flex-wrap: wrap;
}

.mseb-an-card-title {
    font-size: 0.98rem;
    font-weight: 700;
    color: var(--text-main);
}

.mseb-an-card-sub {
    font-size: 0.8rem;
    color: var(--text-muted);
    margin-top: 0.15rem;
}

.mseb-an-export-btn {
    appearance: none;
    background: var(--bg-subtle);
    border: 1px solid var(--border-strong);
    color: var(--text-body);
    border-radius: 0.45rem;
    padding: 0.28rem 0.65rem;
    font-size: 0.75rem;
    font-weight: 600;
    cursor: pointer;
    white-space: nowrap;
}

.mseb-an-export-btn:hover {
    background: var(--primary-soft);
    border-color: var(--primary-color);
    color: var(--link-color);
}

.mseb-an-legend,
.mseb-an-cond-legend {
    display: flex;
    flex-wrap: wrap;
    gap: 0.35rem;
    align-items: center;
}

.mseb-an-legend-pill {
    appearance: none;
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.2rem 0.6rem;
    border-radius: 999px;
    border: 1px solid var(--border-color);
    background: var(--bg-subtle);
    color: var(--text-body);
    font-size: 0.76rem;
    font-weight: 600;
    cursor: pointer;
    transition: opacity 0.14s ease, border-color 0.14s ease;
}

.mseb-an-legend-pill:hover {
    border-color: var(--primary-color);
}

.mseb-an-legend-pill.mseb-dimmed {
    opacity: 0.4;
}

.mseb-an-legend-pill.mseb-pinned {
    border-color: var(--primary-color);
    box-shadow: inset 0 0 0 1px var(--primary-color);
}

.mseb-an-legend-swatch {
    width: 9px;
    height: 9px;
    border-radius: 50%;
    flex-shrink: 0;
}

.mseb-an-cond-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.3rem;
    padding: 0.15rem 0.55rem;
    border-radius: 999px;
    border: 1px solid var(--border-color);
    background: var(--bg-card);
    color: var(--text-body);
    font-size: 0.76rem;
    font-weight: 600;
}

.mseb-an-svg {
    width: 100%;
    height: auto;
    display: block;
    overflow: visible;
    font-family: inherit;
}

.mseb-an-svg [data-mseb-tip] {
    cursor: default;
}

.mseb-an-series {
    transition: opacity 0.14s ease;
}

.mseb-an-series.mseb-dimmed {
    opacity: 0.15;
}

.mseb-an-footnote {
    font-size: 0.74rem;
    color: var(--text-subtle);
}

.mseb-an-heatmap-wrap {
    width: 100%;
    max-height: 640px;
    overflow: auto;
    border: 1px solid var(--border-color);
    border-radius: 0.6rem;
}

.mseb-an-heatmap {
    width: 100%;
    border-collapse: separate !important;
    border-spacing: 0 !important;
    margin: 0 !important;
    font-size: 0.78rem;
    color: var(--text-body);
}

.mseb-an-heatmap th {
    position: sticky;
    top: 0;
    z-index: 2;
    background: var(--bg-subtle);
    color: var(--text-strong);
    font-weight: 700;
    padding: 0.42rem 0.55rem;
    border-bottom: 1px solid var(--border-color);
    text-align: center;
    white-space: nowrap;
}

.mseb-an-heatmap td {
    padding: 0.32rem 0.55rem;
    border-bottom: 1px solid var(--border-soft);
}

.mseb-an-sticky-col {
    position: sticky;
    left: 0;
    z-index: 1;
    background: var(--bg-card);
    text-align: left !important;
    white-space: nowrap;
}

.mseb-an-heatmap th.mseb-an-sticky-col {
    z-index: 3;
    background: var(--bg-subtle);
}

.mseb-an-tbl-main {
    font-weight: 700;
    color: var(--text-main);
}

.mseb-an-badge {
    display: inline-flex;
    padding: 0.04rem 0.4rem;
    border-radius: 999px;
    background: var(--bg-muted);
    border: 1px solid var(--border-color);
    font-size: 0.68rem;
    font-weight: 600;
    color: var(--text-muted);
}

.mseb-an-heat-cell {
    font-family: var(--font-mono);
    font-variant-numeric: tabular-nums;
    font-weight: 700;
    text-align: center;
    white-space: nowrap;
}

.mseb-an-cell-missing {
    color: var(--text-faint);
    text-align: center;
    background: var(--bg-subtle);
}

.mseb-an-cell-outlier {
    box-shadow: inset 0 0 0 2px #e11d48;
}

.mseb-an-num {
    font-family: var(--font-mono);
    text-align: right;
    white-space: nowrap;
}

.mseb-an-tooltip {
    position: fixed;
    z-index: 9500;
    pointer-events: none;
    max-width: 300px;
    background: rgba(15, 23, 42, 0.96);
    color: #f8fafc;
    border: 1px solid rgba(148, 163, 184, 0.28);
    border-radius: 0.55rem;
    padding: 0.5rem 0.65rem;
    box-shadow: 0 10px 26px rgba(2, 6, 23, 0.35);
    font-size: 0.74rem;
    line-height: 1.35;
}

.mseb-an-tip-head {
    display: flex;
    align-items: center;
    gap: 0.38rem;
    font-weight: 700;
}

.mseb-an-tip-swatch {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    flex-shrink: 0;
}

.mseb-an-tip-rows {
    display: flex;
    flex-direction: column;
    gap: 0.16rem;
    margin-top: 0.35rem;
    padding-top: 0.3rem;
    border-top: 1px solid rgba(148, 163, 184, 0.22);
}

.mseb-an-tip-row {
    display: flex;
    justify-content: space-between;
    gap: 0.65rem;
}

.mseb-an-tip-k {
    color: #94a3b8;
}

.mseb-an-tip-v {
    font-family: var(--font-mono);
    font-weight: 700;
}
"""

# Body of a <script> element in the page head. ``gr.HTML`` does not run inline
# scripts, so chart interactivity is delegated from here by data attribute.
ANALYSIS_HEAD_JS = r"""
// Analysis view: sandboxed chart iframes report their height and get the
// page theme; Plotly charts are resized when the view becomes visible.
(function() {
    const FRAMES = 'iframe.mseb-analysis-iframe';
    function isDark() {
        return Boolean(document.body && document.body.classList.contains('dark'));
    }
    function sendTheme(win) {
        const msg = {type: 'mseb-theme', dark: isDark()};
        if (win) { win.postMessage(msg, '*'); return; }
        document.querySelectorAll(FRAMES).forEach((f) => {
            if (f.contentWindow) f.contentWindow.postMessage(msg, '*');
        });
    }
    function sourceFrame(e) {
        for (const f of document.querySelectorAll(FRAMES)) {
            if (f.contentWindow === e.source) return f;
        }
        return null;
    }
    window.addEventListener('message', (e) => {
        if (!e.data || typeof e.data !== 'object') return;
        const f = sourceFrame(e);
        if (!f) return;
        if (e.data.type === 'mseb-iframe-ready') {
            sendTheme(f.contentWindow);
        } else if (e.data.type === 'mseb-iframe-height') {
            const h = Number(e.data.height);
            if (Number.isFinite(h) && h > 0) {
                f.style.height = Math.max(200, Math.min(3000, Math.ceil(h))) + 'px';
            }
        }
    });
    function watchTheme() {
        new MutationObserver(() => sendTheme()).observe(
            document.body, {attributes: true, attributeFilter: ['class']});
        sendTheme();
    }
    // Retries until the Analysis view is mounted; observers are created once.
    function watchResize() {
        const root = document.querySelector('.mseb-analysis-root');
        if (!root) { setTimeout(watchResize, 300); return; }
        let lastW = -1;
        new ResizeObserver((entries) => {
            const w = entries[0].contentRect.width;
            if ((lastW <= 0 && w > 0) || Math.abs(w - lastW) > 4) {
                requestAnimationFrame(() => window.dispatchEvent(new Event('resize')));
            }
            lastW = w;
        }).observe(root);
    }
    // Gradio 6 injects head scripts after window "load" has fired.
    const start = () => { watchTheme(); watchResize(); };
    if (document.readyState === 'complete') {
        start();
    } else {
        window.addEventListener('load', start);
    }
})();

// Analysis view: delegated tooltips (data-mseb-tip), model spotlight and
// pinning (data-mseb-model / data-mseb-legend-model), and SVG export.
(function() {
    let tip = null;
    let tipTarget = null;
    function ensureTip(anchor) {
        const root = anchor.closest('.mseb-analysis-root') || document.body;
        if (!tip || !root.contains(tip)) {
            tip = document.createElement('div');
            tip.className = 'mseb-an-tooltip';
            tip.hidden = true;
            root.appendChild(tip);
        }
        return tip;
    }
    function moveTip(x, y) {
        if (!tip || tip.hidden) return;
        const r = tip.getBoundingClientRect();
        tip.style.left = Math.max(8, Math.min(window.innerWidth - r.width - 10, x + 14)) + 'px';
        tip.style.top = Math.max(8, Math.min(window.innerHeight - r.height - 10, y + 14)) + 'px';
    }
    function showTip(node, x, y) {
        let info;
        try { info = JSON.parse(node.getAttribute('data-mseb-tip') || ''); } catch (err) { return; }
        const box = ensureTip(node);
        const head = document.createElement('div');
        head.className = 'mseb-an-tip-head';
        if (info.color) {
            const sw = document.createElement('span');
            sw.className = 'mseb-an-tip-swatch';
            sw.style.background = String(info.color);
            head.appendChild(sw);
        }
        const ttl = document.createElement('span');
        ttl.textContent = String(info.title || '');
        head.appendChild(ttl);
        const rows = document.createElement('div');
        rows.className = 'mseb-an-tip-rows';
        (info.rows || []).forEach((pair) => {
            const row = document.createElement('div');
            row.className = 'mseb-an-tip-row';
            const k = document.createElement('span');
            k.className = 'mseb-an-tip-k';
            k.textContent = String(pair[0]);
            const v = document.createElement('span');
            v.className = 'mseb-an-tip-v';
            v.textContent = String(pair[1]);
            row.appendChild(k);
            row.appendChild(v);
            rows.appendChild(row);
        });
        box.replaceChildren(head, rows);
        box.hidden = false;
        tipTarget = node;
        moveTip(x, y);
    }
    function hideTip() { if (tip) tip.hidden = true; tipTarget = null; }
    function spotlight(chart, hoverId) {
        if (!chart) return;
        const pinned = chart.dataset.msebPinned || '';
        const target = hoverId || pinned;
        chart.querySelectorAll('[data-mseb-model]').forEach((n) => {
            const id = n.getAttribute('data-mseb-model');
            n.classList.toggle('mseb-dimmed', !!target && id !== target);
            n.classList.toggle('mseb-active', !!target && id === target);
        });
        chart.querySelectorAll('[data-mseb-legend-model]').forEach((p) => {
            const id = p.getAttribute('data-mseb-legend-model');
            p.classList.toggle('mseb-dimmed', !!target && id !== target);
            p.classList.toggle('mseb-pinned', !!pinned && id === pinned);
        });
    }
    function resolveVars(str, cs) {
        return String(str).replace(/var\(\s*(--[a-zA-Z0-9_-]+)\s*(?:,\s*([^)]+))?\)/g,
            (_, name, fb) => (cs.getPropertyValue(name).trim() || fb || ''));
    }
    function exportSvg(btn) {
        const card = btn.closest('.mseb-an-card');
        const svg = card ? card.querySelector('svg.mseb-an-svg') : null;
        if (!svg) return;
        const cs = getComputedStyle(svg);
        const clone = svg.cloneNode(true);
        clone.setAttribute('xmlns', 'http://www.w3.org/2000/svg');
        clone.style.background = cs.getPropertyValue('--bg-card').trim() || '#ffffff';
        [clone, ...clone.querySelectorAll('*')].forEach((n) => {
            ['fill', 'stroke', 'font-family'].forEach((a) => {
                const v = n.getAttribute(a);
                if (v && v.includes('var(')) n.setAttribute(a, resolveVars(v, cs));
            });
        });
        const blob = new Blob([new XMLSerializer().serializeToString(clone)],
            {type: 'image/svg+xml;charset=utf-8'});
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = btn.getAttribute('data-mseb-export-svg') || 'mseb-chart.svg';
        document.body.appendChild(a);
        a.click();
        a.remove();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
    }
    document.addEventListener('pointerover', (e) => {
        const t = e.target;
        if (!t || !t.closest) return;
        const tipNode = t.closest('[data-mseb-tip]');
        if (tipNode) showTip(tipNode, e.clientX, e.clientY);
        const spot = t.closest('[data-mseb-legend-model],[data-mseb-model]');
        if (spot) {
            spotlight(spot.closest('[data-mseb-chart]'),
                spot.getAttribute('data-mseb-legend-model') || spot.getAttribute('data-mseb-model'));
        }
    });
    document.addEventListener('pointermove', (e) => { if (tipTarget) moveTip(e.clientX, e.clientY); });
    document.addEventListener('pointerout', (e) => {
        const t = e.target;
        if (!t || !t.closest) return;
        const rel = e.relatedTarget && e.relatedTarget.closest ? e.relatedTarget : null;
        if (tipTarget && (!rel || rel.closest('[data-mseb-tip]') !== tipTarget)) hideTip();
        const spot = t.closest('[data-mseb-legend-model],[data-mseb-model]');
        if (spot) {
            const chart = spot.closest('[data-mseb-chart]');
            const next = rel ? rel.closest('[data-mseb-legend-model],[data-mseb-model]') : null;
            if (!next || next.closest('[data-mseb-chart]') !== chart) spotlight(chart, '');
        }
    });
    document.addEventListener('click', (e) => {
        const t = e.target;
        if (!t || !t.closest) return;
        const leg = t.closest('[data-mseb-legend-model]');
        if (leg) {
            const chart = leg.closest('[data-mseb-chart]');
            if (chart) {
                const id = leg.getAttribute('data-mseb-legend-model') || '';
                chart.dataset.msebPinned = chart.dataset.msebPinned === id ? '' : id;
                spotlight(chart, '');
            }
            return;
        }
        const exp = t.closest('[data-mseb-export-svg]');
        if (exp) exportSvg(exp);
    });
})();
"""
