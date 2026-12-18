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

"""Custom CSS stylesheets and UI styling for the MSEB Gradio Leaderboard."""

CUSTOM_CSS = """
/* ==========================================================================
   MSEB Leaderboard Custom Stylesheet (MAEB-Inspired Layout + Uniform Cards)
   ========================================================================== */

/* Theme tokens. Every color below must come from these variables so the
   `.dark` overrides (set by Gradio on <body> for dark mode) apply. */
:root {
    --primary-color: #2563eb;
    --primary-hover: #1d4ed8;
    --primary-soft: #eff6ff;
    --primary-soft-strong: #dbeafe;
    --primary-border: #bfdbfe;
    --primary-border-strong: #93c5fd;
    --primary-text-strong: #1e3a8a;
    --link-color: #1d4ed8;
    --bg-page: #f8fafc;
    --bg-topbar: rgba(255, 255, 255, 0.97);
    --bg-card: #ffffff;
    --bg-subtle: #f8fafc;
    --bg-muted: #f1f5f9;
    --bg-muted-strong: #e2e8f0;
    --border-soft: #f1f5f9;
    --border-color: #e2e8f0;
    --border-strong: #cbd5e1;
    --border-faint: #94a3b8;
    --text-main: #0f172a;
    --text-strong: #1e293b;
    --text-body: #334155;
    --text-muted: #475569;
    --text-subtle: #64748b;
    --text-faint: #94a3b8;
    --text-on-primary: #ffffff;
    --info-soft: #e0f2fe;
    --info-border: #bae6fd;
    --info-text: #0369a1;
    --banner-gradient: linear-gradient(135deg, #eff6ff 0%, #f0fdfa 100%);
    --warn-soft: #fffbeb;
    --warn-border: #fde68a;
    --warn-text: #92400e;
    --ok-soft: #dcfce7;
    --ok-border: #86efac;
    --ok-text: #166534;
    --font-mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
}

.dark {
    color-scheme: dark;
    --primary-color: #3b82f6;
    --primary-hover: #60a5fa;
    --primary-soft: #172554;
    --primary-soft-strong: #1e3a8a;
    --primary-border: #1e40af;
    --primary-border-strong: #3b82f6;
    --primary-text-strong: #bfdbfe;
    --link-color: #93c5fd;
    --bg-page: #0b0f19;
    --bg-topbar: rgba(17, 24, 39, 0.97);
    --bg-card: #111827;
    --bg-subtle: #172033;
    --bg-muted: #1f2937;
    --bg-muted-strong: #334155;
    --border-soft: #1f2937;
    --border-color: #334155;
    --border-strong: #475569;
    --border-faint: #64748b;
    --text-main: #f1f5f9;
    --text-strong: #e2e8f0;
    --text-body: #cbd5e1;
    --text-muted: #a3b1c6;
    --text-subtle: #94a3b8;
    --text-faint: #7c8ba1;
    --info-soft: #0c4a6e;
    --info-border: #075985;
    --info-text: #7dd3fc;
    --banner-gradient: linear-gradient(135deg, #172554 0%, #042f2e 100%);
    --warn-soft: #422006;
    --warn-border: #854d0e;
    --warn-text: #fcd34d;
    --ok-soft: #052e16;
    --ok-border: #166534;
    --ok-text: #86efac;
}

/* The viewport scrollbar belongs to <html>, above Gradio's body.dark. */
html:has(body.dark) {
    color-scheme: dark;
}

/* Gradio-native links (e.g. Markdown links in gr.Dataframe cells on the
   Models/Tasks pages) default to dark blue; lighten them in dark mode. */
.dark .gradio-container {
    --link-text-color: var(--link-color);
    --link-text-color-hover: #bfdbfe;
    --link-text-color-visited: var(--link-color);
    --link-text-color-active: #bfdbfe;
}

.dark .gradio-container a {
    color: var(--link-color);
}

.dark .gradio-container input::placeholder,
.dark .gradio-container textarea::placeholder {
    color: var(--text-subtle) !important;
    opacity: 1;
}

html,
body,
gradio-app {
    overflow-x: clip !important;
    overflow-y: visible !important;
}

.gradio-container {
    width: 100% !important;
    max-width: 100% !important;
    margin: 0 auto !important;
    padding: 0.35rem 3rem !important;
    box-sizing: border-box !important;
    background: var(--bg-page) !important;
    overflow-x: clip !important;
    overflow-y: visible !important;
}

.gradio-container .app,
.gradio-container .fillable,
.gradio-container > .main,
.gradio-container > .main > .wrap,
.gradio-container .contain {
    width: 100% !important;
    max-width: 100% !important;
}

/* ==========================================================================
   Always-Visible Sticky Top Bar (Home | Benchmarks | Models | Tasks | Links)
   ========================================================================== */
.mseb-topbar {
    position: sticky !important;
    top: 0 !important;
    z-index: 1000 !important;
    background: var(--bg-topbar) !important;
    backdrop-filter: blur(8px) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: 0.75rem !important;
    padding: 0.42rem 0.78rem !important;
    margin-bottom: 0.85rem !important;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.06) !important;
    display: flex !important;
    flex-direction: row !important;
    align-items: center !important;
    justify-content: flex-start !important;
    gap: 0.3rem !important;
    flex-wrap: wrap !important;
}

.mseb-topbar > div {
    flex: 0 0 auto !important;
    width: auto !important;
    min-width: fit-content !important;
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
    margin: 0 !important;
}

.mseb-topbar > div.mseb-topbar-spacer {
    flex: 1 1 auto !important;
    min-width: 8px !important;
}

.mseb-brand-wrap {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    padding: 0.15rem 0.5rem 0.15rem 0.15rem;
    white-space: nowrap;
}

.mseb-brand-badge {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 30px;
    height: 30px;
    border-radius: 8px;
    background: linear-gradient(135deg, #1d4ed8 0%, #2563eb 55%, #0d9488 100%);
    color: var(--text-on-primary);
    font-weight: 800;
    font-size: 0.95rem;
    letter-spacing: -0.02em;
}

.mseb-brand-name {
    font-size: 1.06rem;
    font-weight: 800;
    color: var(--text-main);
    letter-spacing: -0.02em;
}

.mseb-brand-preview {
    font-size: 0.95rem;
    font-style: italic;
    font-weight: 500;
    color: var(--text-muted);
}

.mseb-nav-btn button,
button.mseb-nav-btn {
    /* Gradio 6 renders the button directly in the Row, whose children get
       `flex: 1 1 0%`; keep nav buttons at their content width. */
    flex: 0 0 auto !important;
    width: auto !important;
    background: transparent !important;
    border: none !important;
    border-bottom: 2.5px solid transparent !important;
    border-radius: 0.375rem 0.375rem 0 0 !important;
    color: var(--text-muted) !important;
    font-size: 0.82rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.04em !important;
    text-transform: uppercase !important;
    padding: 0.44rem 0.62rem !important;
    min-height: 34px !important;
    min-width: max-content !important;
    white-space: nowrap !important;
    box-shadow: none !important;
    cursor: pointer !important;
    transition: color 0.15s ease, border-color 0.15s ease, background 0.15s ease !important;
}

.mseb-nav-btn button:hover,
button.mseb-nav-btn:hover {
    color: var(--text-main) !important;
    background: var(--bg-muted) !important;
}

.mseb-nav-active button,
button.mseb-nav-active {
    color: var(--link-color) !important;
    border-bottom: 2.5px solid var(--primary-color) !important;
    background: transparent !important;
}

.mseb-ext-links {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.45rem;
}

.mseb-ext-link {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.38rem 0.72rem;
    min-height: 34px;
    border-radius: 0.5rem;
    border: 1px solid var(--border-color);
    background: var(--bg-card);
    color: var(--text-body) !important;
    font-size: 0.82rem;
    font-weight: 600;
    text-decoration: none !important;
    white-space: nowrap;
    transition: border-color 0.15s ease, color 0.15s ease, background 0.15s ease;
}

.mseb-ext-link:hover {
    border-color: var(--primary-color);
    color: var(--link-color) !important;
    background: var(--primary-soft);
}

.mseb-filters-toggle-btn button,
button.mseb-filters-toggle-btn {
    border-radius: 0.5rem !important;
    border: 1px solid var(--border-strong) !important;
    background: var(--bg-card) !important;
    color: var(--text-strong) !important;
    font-size: 0.82rem !important;
    font-weight: 600 !important;
    padding: 0.38rem 0.78rem !important;
    min-height: 34px !important;
    min-width: max-content !important;
    white-space: nowrap !important;
    width: auto !important;
    box-shadow: none !important;
}

.mseb-filters-toggle-btn button:hover {
    border-color: var(--primary-color) !important;
    color: var(--link-color) !important;
    background: var(--primary-soft) !important;
}

.mseb-filters-toggle-active button {
    border-color: var(--primary-border-strong) !important;
    background: var(--primary-soft) !important;
    color: var(--link-color) !important;
}

/* ==========================================================================
   Main Two-Column Workspace (Content Left + Hideable Filters Right Pane)
   ========================================================================== */
.mseb-workspace-row {
    align-items: flex-start !important;
    gap: 1rem !important;
    overflow: visible !important;
}

/* The Filters pane (and its collapsed rail) sit leftmost; the Details pane
   stays immediately right of the table. */
.mseb-filters-sidebar,
.mseb-filters-rail {
    order: -1 !important;
}

/* Drag-to-resize affordance on the inner edge of the side panes. */
.mseb-filters-sidebar.mseb-resize-hot {
    box-shadow: inset -3px 0 0 var(--primary-color) !important;
}

.mseb-detail-pane.mseb-resize-hot {
    box-shadow: inset 3px 0 0 var(--primary-color) !important;
}

body.mseb-resizing,
body.mseb-resizing * {
    cursor: col-resize !important;
    user-select: none !important;
}

.mseb-filters-rail {
    position: sticky !important;
    top: var(--mseb-sticky-top, 4.5rem) !important;
    align-self: flex-start !important;
    flex: 0 0 auto !important;
    width: auto !important;
    min-width: 0 !important;
    padding: 0 !important;
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
}

.mseb-main-col {
    flex: 1 1 0% !important;
    width: 100% !important;
    max-width: 100% !important;
    min-width: 0 !important;
}

.mseb-main-col > div,
.mseb-main-col .column,
.mseb-main-col .tabs,
.mseb-main-col .tabitem {
    flex: 0 0 auto !important;
    width: 100% !important;
    max-width: 100% !important;
    height: auto !important;
}

/* Side panes stay pinned below the top bar. Their max-height leaves room for
   Gradio's footer: a sticky pane taller than the space above the footer is
   pushed up under the top bar at the bottom of the page. */
.mseb-filters-sidebar {
    position: sticky !important;
    top: var(--mseb-sticky-top, 4.5rem) !important;
    align-self: flex-start !important;
    max-height: calc(100vh - var(--mseb-sticky-top, 4.5rem) - 4.5rem) !important;
    flex-wrap: nowrap !important;
    overflow-x: hidden !important;
    overflow-y: auto !important;
    box-sizing: border-box !important;
    /* Width is user-adjustable (drag the right edge); see head JS. */
    flex: 0 0 var(--mseb-filters-w, 340px) !important;
    width: var(--mseb-filters-w, 340px) !important;
    max-width: var(--mseb-filters-w, 340px) !important;
    min-width: 0 !important;
    background: var(--bg-card) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: 0.75rem !important;
    padding: 0.8rem 0.85rem !important;
    box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04) !important;
    gap: 0.65rem !important;
}

/* Prevent Gradio from stretching inner filter cards vertically */
.mseb-filters-sidebar > div,
.mseb-filter-group,
.mseb-filter-group > div,
.mseb-filter-group-body,
.mseb-filter-group-body > div,
.mseb-subfilter-card,
.mseb-subfilter-card > div {
    flex: 0 0 auto !important;
    height: auto !important;
    min-height: 0 !important;
}

.mseb-filter-group-body {
    width: 100% !important;
    padding: 0 !important;
    margin: 0 !important;
    border: none !important;
    background: transparent !important;
    box-shadow: none !important;
    gap: 0.45rem !important;
}

.mseb-subfilter-card {
    background: var(--bg-card) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: 0.6rem !important;
    padding: 0.5rem 0.6rem !important;
    gap: 0.35rem !important;
}

.mseb-sidebar-header,
.mseb-subfilter-header {
    display: flex !important;
    flex-direction: row !important;
    flex-wrap: nowrap !important;
    align-items: center !important;
    justify-content: space-between !important;
    gap: 0.4rem !important;
    width: 100% !important;
}

.mseb-sidebar-header {
    padding-bottom: 0.5rem !important;
    margin-bottom: 0.1rem !important;
    border-bottom: 1px solid var(--border-color) !important;
}

.mseb-sidebar-header > div:first-child,
.mseb-subfilter-header > div:first-child {
    flex: 1 1 0% !important;
    width: auto !important;
    min-width: 0 !important;
    padding: 0 !important;
    margin: 0 !important;
    border: none !important;
    background: transparent !important;
}

.mseb-sidebar-header > div:not(:first-child),
.mseb-subfilter-header > div:not(:first-child) {
    flex: 0 0 auto !important;
    width: auto !important;
    min-width: max-content !important;
    padding: 0 !important;
    margin: 0 !important;
}

.mseb-sidebar-title {
    font-size: 0.86rem;
    font-weight: 800;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: var(--text-main);
    margin: 0;
}

div.mseb-compact-btn {
    flex: 0 0 auto !important;
    width: auto !important;
    min-width: max-content !important;
    padding: 0 !important;
    margin: 0 !important;
    border: none !important;
    background: transparent !important;
    box-shadow: none !important;
}

.mseb-compact-btn button,
button.mseb-compact-btn,
.mseb-compact-btn a,
a.mseb-compact-btn {
    /* Gradio 6 renders the button directly in the Row, whose children get
       `flex: 1 1 0%`; keep compact buttons at their content width. */
    flex: 0 0 auto !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    padding: 0.25rem 0.62rem !important;
    font-size: 0.76rem !important;
    font-weight: 600 !important;
    min-height: 30px !important;
    border-radius: 0.42rem !important;
    border: 1px solid var(--border-strong) !important;
    background: var(--bg-card) !important;
    color: var(--text-body) !important;
    width: auto !important;
    min-width: max-content !important;
    white-space: nowrap !important;
    text-decoration: none !important;
    box-shadow: none !important;
}

.mseb-compact-btn button:hover,
.mseb-compact-btn a:hover,
a.mseb-compact-btn:hover {
    background: var(--bg-muted) !important;
    border-color: var(--primary-color) !important;
    color: var(--link-color) !important;
}

/* ▲/▼ Model & Task Filters pane toggles: ~70% of the compact-button glyph. */
.mseb-compact-btn.mseb-pane-toggle button,
button.mseb-compact-btn.mseb-pane-toggle {
    font-size: 0.54rem !important;
}

/* Filter Cards (Model Filters vs Task Filters) */
.mseb-filter-group {
    background: var(--bg-subtle) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: 0.65rem !important;
    padding: 0.68rem 0.72rem !important;
    gap: 0.45rem !important;
}

.mseb-filter-group-title {
    font-size: 0.88rem;
    font-weight: 700;
    color: var(--text-main);
    margin: 0;
}

.mseb-subfilter-label {
    font-size: 0.73rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    color: var(--text-muted);
    margin: 0;
}

/* Switch Toggle for Show asr=truth results */
.mseb-switch-toggle {
    background: var(--bg-card) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: 0.5rem !important;
    padding: 0.42rem 0.65rem !important;
}

.mseb-switch-toggle label {
    display: flex !important;
    align-items: center !important;
    gap: 0.5rem !important;
    cursor: pointer !important;
    font-size: 0.83rem !important;
    font-weight: 600 !important;
    color: var(--text-main) !important;
}

/* Segmented Toggle for Open / Closed Weight */
.mseb-segmented-radio {
    background: transparent !important;
    border: none !important;
    padding: 0 !important;
}

.mseb-segmented-radio .wrap {
    display: grid !important;
    grid-template-columns: auto minmax(0, 1fr) minmax(0, 1fr) !important;
    gap: 0.2rem !important;
    background: var(--bg-muted-strong) !important;
    padding: 0.2rem !important;
    border-radius: 0.5rem !important;
}

.mseb-segmented-radio label {
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    text-align: center !important;
    padding: 0.34rem 0.42rem !important;
    border-radius: 0.375rem !important;
    border: none !important;
    background: transparent !important;
    color: var(--text-body) !important;
    font-size: 0.72rem !important;
    font-weight: 600 !important;
    white-space: nowrap !important;
    cursor: pointer !important;
    margin: 0 !important;
}

.mseb-segmented-radio label:has(input:checked),
.mseb-segmented-radio label.selected {
    background: var(--bg-card) !important;
    color: var(--link-color) !important;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.08) !important;
}

.mseb-segmented-radio input[type="radio"] {
    position: absolute !important;
    opacity: 0 !important;
    pointer-events: none !important;
}

/* Pill Selectors */
.mseb-filters-sidebar .form,
.filter-panel .form,
.mseb-subfilter-card .form,
.mseb-pill-group,
.mseb-pill-group > div,
.mseb-pill-group fieldset,
.mseb-pill-group .form,
.mseb-pill-group .container,
.mseb-pill-group .wrap {
    background: transparent !important;
    background-color: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
}

.mseb-pill-group .wrap {
    display: flex !important;
    flex-wrap: wrap !important;
    gap: 0.3rem !important;
}

.mseb-pill-group label {
    display: inline-flex !important;
    align-items: center !important;
    gap: 0.25rem !important;
    border-radius: 999px !important;
    padding: 0.2rem 0.52rem !important;
    font-size: 0.75rem !important;
    font-weight: 600 !important;
    border: 1px solid var(--border-strong) !important;
    background: var(--bg-card) !important;
    color: var(--text-body) !important;
    cursor: pointer !important;
    margin: 0 !important;
    transition: all 0.12s ease !important;
}

.mseb-pill-group input[type="checkbox"],
.column-selector-group input[type="checkbox"],
.mseb-switch-toggle input[type="checkbox"] {
    width: 13px !important;
    height: 13px !important;
    margin: 0 !important;
    border: 1.5px solid var(--border-faint) !important;
    accent-color: var(--primary-color) !important;
}

.mseb-pill-group label:has(input:checked),
.mseb-pill-group label.selected {
    background: var(--primary-color) !important;
    border-color: var(--primary-color) !important;
    color: var(--text-on-primary) !important;
}

.lang-item-scroll {
    display: block !important;
    max-height: 220px !important;
    overflow-x: hidden !important;
    overflow-y: auto !important;
    padding-right: 0.35rem !important;
    scrollbar-gutter: stable;
    scrollbar-width: thin;
    scrollbar-color: var(--border-strong) transparent;
}

.lang-item-scroll::-webkit-scrollbar {
    width: 6px;
}

.lang-item-scroll::-webkit-scrollbar-thumb {
    background: var(--border-strong);
    border-radius: 999px;
}

.lang-item-scroll::-webkit-scrollbar-track {
    background: transparent;
}

.lang-item-scroll > div,
.lang-item-scroll .form,
.lang-item-scroll .mseb-pill-group {
    height: auto !important;
    max-height: none !important;
    overflow: visible !important;
    flex: 0 0 auto !important;
}

/* ==========================================================================
   MAEB-Style Hero Summary Card & 4-KPI Counters
   ========================================================================== */
/* Stack the KPIs under the title when the main column (not the viewport) is
   narrow, e.g. when the Details pane opens on a laptop-width window. */
.mseb-hero-wrap {
    container-type: inline-size;
}

@container (max-width: 820px) {
    .mseb-hero-card {
        grid-template-columns: 1fr;
    }
}

.mseb-hero-card {
    display: grid;
    grid-template-columns: minmax(0, 1fr) auto;
    gap: 1rem;
    align-items: center;
    background: var(--bg-card);
    border: 1px solid var(--border-color);
    border-left: 5px solid var(--primary-color);
    border-radius: 0.75rem;
    padding: 0.9rem 1.15rem;
    margin-bottom: 0.75rem;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
}

.mseb-hero-title-row {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    flex-wrap: wrap;
    margin-bottom: 0.2rem;
}

.mseb-hero-title {
    font-size: 1.38rem;
    font-weight: 800;
    color: var(--text-main);
    margin: 0;
    letter-spacing: -0.02em;
}

.mseb-version-badge {
    display: inline-flex;
    align-items: center;
    padding: 0.12rem 0.48rem;
    border-radius: 999px;
    background: var(--bg-muted);
    border: 1px solid var(--border-color);
    font-size: 0.73rem;
    font-weight: 700;
    color: var(--text-body);
    font-family: var(--font-mono);
}

.mseb-hero-sub {
    font-size: 0.87rem;
    color: var(--text-muted);
    margin: 0;
}

.mseb-hero-kpis {
    display: grid;
    grid-template-columns: repeat(4, minmax(82px, 1fr));
    gap: 0.5rem;
}

.mseb-kpi {
    background: var(--bg-subtle);
    border: 1px solid var(--border-color);
    border-radius: 0.55rem;
    padding: 0.45rem 0.6rem;
    text-align: center;
}

.mseb-kpi-val {
    font-family: var(--font-mono);
    font-variant-numeric: tabular-nums;
    font-size: 1.15rem;
    font-weight: 800;
    color: var(--text-main);
    line-height: 1.15;
}

.mseb-kpi-sub {
    font-size: 0.68rem;
    color: var(--text-subtle);
    font-family: var(--font-mono);
}

.mseb-kpi-label {
    font-size: 0.67rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--text-muted);
    margin-top: 2px;
}

/* ==========================================================================
   Controls: Search Bar, Column Selector, Sub-tabs
   ========================================================================== */
.tab-buttons button {
    font-size: 0.92rem !important;
    font-weight: 600 !important;
    padding: 0.48rem 0.85rem !important;
    border-radius: 0.45rem 0.45rem 0 0 !important;
}

.tab-buttons button.selected {
    color: var(--link-color) !important;
    border-bottom: 2.5px solid var(--primary-color) !important;
}

.filter-panel {
    background: var(--bg-card);
    border: 1px solid var(--border-color);
    border-radius: 0.65rem;
    padding: 0.75rem 0.95rem;
    margin-bottom: 0.85rem;
    align-items: center !important;
    flex-wrap: wrap !important;
    gap: 0.75rem !important;
}

.filter-panel > div {
    min-width: min(240px, 100%) !important;
    max-width: 100% !important;
}

/* Download CSV floats at the right end of the benchmark tab strip, next to the
   table it exports, without a row of its own. Each tab renders its own button;
   only the active tab's is visible. */
.tab-buttons.tabs {
    position: relative !important;
}

.tab-buttons .tabitem,
.tab-buttons .tabitem > .column {
    position: static !important;
}

.mseb-csv-float {
    position: absolute !important;
    top: 0.15rem !important;
    right: 0 !important;
    z-index: 5 !important;
    width: auto !important;
    min-width: 0 !important;
    height: 1.7rem !important;
    min-height: 0 !important;
    padding: 0 0.6rem !important;
    line-height: 1 !important;
    font-size: 0.78rem !important;
    font-weight: 600 !important;
    color: var(--text-muted) !important;
    background: var(--bg-card) !important;
    border: 1px solid var(--border-color) !important;
    box-shadow: none !important;
}

.mseb-csv-float:hover {
    color: var(--link-color) !important;
    border-color: var(--primary-border-strong) !important;
}

.mseb-tab-intro {
    margin: 0.25rem 0 0 0 !important;
}

/* Reserve room for the CSV button so Gradio moves tabs into its overflow
   menu before they collide with it. */
.tab-buttons > .tab-wrapper {
    padding-right: 5.25rem !important;
}

.mseb-search-download-row {
    display: flex !important;
    flex-direction: row !important;
    flex-wrap: wrap !important;
    align-items: center !important;
    gap: 0.45rem !important;
    width: 100% !important;
}

.mseb-search-download-row > div:first-child {
    flex: 1 1 180px !important;
    min-width: 0 !important;
    padding: 0 !important;
}

.mseb-search-download-row > div:not(:first-child) {
    flex: 0 0 auto !important;
    width: auto !important;
    min-width: max-content !important;
    padding: 0 !important;
}

.search-input input,
.search-input textarea {
    border-radius: 0.5rem !important;
    border: 1px solid var(--border-strong) !important;
    padding: 0.46rem 0.75rem !important;
    font-size: 0.9rem !important;
    overflow: hidden !important;
    resize: none !important;
}

.search-input input:focus,
.search-input textarea:focus {
    border-color: var(--primary-color) !important;
    box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.14) !important;
}

.column-selector-header {
    display: flex !important;
    flex-direction: row !important;
    flex-wrap: nowrap !important;
    align-items: center !important;
    justify-content: flex-start !important;
    margin-bottom: 0.25rem !important;
    gap: 0.65rem !important;
    width: 100% !important;
}

.column-selector-header > div:first-child {
    flex: 0 0 auto !important;
    width: auto !important;
    min-width: max-content !important;
    padding: 0 !important;
}

.column-selector-header > div:last-child {
    flex: 0 0 auto !important;
    width: auto !important;
    min-width: max-content !important;
    padding: 0 !important;
}

.selector-label {
    margin: 0 !important;
    font-size: 0.84rem !important;
    font-weight: 600 !important;
    color: var(--text-body) !important;
}

.toggle-all-btn button,
button.toggle-all-btn {
    padding: 0.25rem 0.62rem !important;
    font-size: 0.76rem !important;
    font-weight: 600 !important;
    border-radius: 0.42rem !important;
    background-color: var(--bg-card) !important;
    border: 1px solid var(--border-strong) !important;
    color: var(--text-body) !important;
    cursor: pointer !important;
    width: auto !important;
    min-width: 56px !important;
    min-height: 30px !important;
    white-space: nowrap !important;
    box-shadow: none !important;
}

.toggle-all-btn button:hover {
    background-color: var(--bg-muted) !important;
    border-color: var(--border-faint) !important;
    color: var(--text-main) !important;
}

.column-selector-group,
.column-selector-group > div,
.column-selector-group .wrap {
    max-width: 100% !important;
    background: transparent !important;
    background-color: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
}

.column-selector-group .wrap {
    display: flex !important;
    flex-wrap: wrap !important;
    gap: 0.35rem !important;
    max-width: 100% !important;
}

.column-selector-group label {
    background: var(--bg-card);
    border: 1px solid var(--border-strong);
    border-radius: 0.375rem;
    padding: 0.2rem 0.52rem;
    font-size: 0.8rem;
    cursor: pointer;
    color: var(--text-body);
}

.column-selector-group label:has(input:checked),
.column-selector-group label.selected {
    background-color: var(--primary-color) !important;
    color: var(--text-on-primary) !important;
    border-color: var(--primary-color) !important;
}

/* Partial / Indeterminate ("slash" + mid-color) and cross-filter 0-match states.
   Placed after both pill and column-selector checked rules so cascade wins. */
.mseb-pill-group label.selected.mseb-pill-partial,
.mseb-pill-group label:has(input:checked).mseb-pill-partial,
.column-selector-group label.selected.mseb-pill-partial,
.column-selector-group label:has(input:checked).mseb-pill-partial {
    background: repeating-linear-gradient(
        -45deg,
        var(--primary-soft-strong) 0px,
        var(--primary-soft-strong) 5px,
        var(--primary-border) 5px,
        var(--primary-border) 10px
    ) !important;
    border: 1.5px solid var(--primary-color) !important;
    color: var(--primary-text-strong) !important;
}

.mseb-pill-group label.mseb-pill-partial input[type="checkbox"]:indeterminate,
.column-selector-group label.mseb-pill-partial input[type="checkbox"]:indeterminate {
    background-color: var(--primary-color) !important;
    border-color: var(--primary-color) !important;
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'%3E%3Cpath stroke='white' stroke-width='2.4' stroke-linecap='round' d='M3.5 8h9'/%3E%3C/svg%3E") !important;
    background-position: center !important;
    background-repeat: no-repeat !important;
    background-size: 100% 100% !important;
}

.mseb-pill-group label.selected.mseb-pill-unavailable,
.mseb-pill-group label:has(input:checked).mseb-pill-unavailable,
.column-selector-group label.selected.mseb-pill-unavailable,
.column-selector-group label:has(input:checked).mseb-pill-unavailable {
    background: var(--bg-muted) !important;
    border: 1px dashed var(--border-strong) !important;
    color: var(--text-faint) !important;
}

/* ==========================================================================
   Leaderboard Table Styling (Gradio 5 Safe — Zero Width Runaway)
   ========================================================================== */
.leaderboard-table {
    width: 100% !important;
    max-width: 100% !important;
    border-radius: 0.65rem;
    border: 1px solid var(--border-color);
    background: var(--bg-card);
    overflow: hidden;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    margin-top: 0.5rem;
}

.leaderboard-table > div:not(.cell-menu):not(.filter-menu),
.leaderboard-table .wrap,
.leaderboard-table .table-wrap {
    width: 100% !important;
    max-width: 100% !important;
}

.leaderboard-table .cell-menu {
    width: auto !important;
    min-width: 168px !important;
    max-width: 240px !important;
    z-index: 1200 !important;
    background: var(--bg-card) !important;
    border: 1px solid var(--border-strong) !important;
    border-radius: 0.5rem !important;
    padding: 0.3rem !important;
    box-shadow: 0 8px 24px rgba(15, 23, 42, 0.14) !important;
}

.leaderboard-table .cell-menu button {
    width: 100% !important;
    padding: 0.36rem 0.55rem !important;
    color: var(--text-strong) !important;
    font-size: 0.82rem !important;
    font-weight: 500 !important;
    white-space: nowrap !important;
}

.leaderboard-table .cell-menu button:hover {
    background-color: var(--primary-soft) !important;
    color: var(--link-color) !important;
}

.leaderboard-table .filter-menu {
    width: auto !important;
    max-width: 380px !important;
    z-index: 1201 !important;
}

/* Shrink Gradio's default row/column selection handles on selected cells */
.leaderboard-table .selection-button {
    width: 7px !important;
    height: 11px !important;
    min-width: 0 !important;
    min-height: 0 !important;
    padding: 0 !important;
    opacity: 0.7 !important;
    border-radius: 2px !important;
}

.leaderboard-table .selection-button:hover {
    opacity: 1 !important;
}

.leaderboard-table .selection-button-column {
    top: -8px !important;
}

.leaderboard-table .selection-button-column.move-down {
    top: auto !important;
    bottom: -8px !important;
}

.leaderboard-table .selection-button-row {
    left: -7px !important;
}

.leaderboard-table .selection-button-row.move-right {
    left: auto !important;
    right: -7px !important;
}

.leaderboard-table .table-wrap {
    overflow: hidden !important;
}

/* Always-visible table scrollbars. ChromeOS (and Android, or macOS with "show
   scroll bars when scrolling") draw overlay scrollbars that stay hidden until
   the table is scrolled, so mouse users had no scrollbar to grab. Gradio sets
   `scrollbar-width: thin` and `scrollbar-color` on the scroller, which keep
   overlay mode and override ::-webkit-scrollbar, so reset them to auto: Chrome
   always draws ::-webkit-scrollbar-styled scrollbars as classic scrollbars. */
.leaderboard-table .virtual-table-viewport {
    scrollbar-width: auto !important;
    scrollbar-color: auto !important;
}

.leaderboard-table .virtual-table-viewport::-webkit-scrollbar {
    width: 10px;
    height: 10px;
}

.leaderboard-table .virtual-table-viewport::-webkit-scrollbar-track,
.leaderboard-table .virtual-table-viewport::-webkit-scrollbar-corner {
    background: var(--bg-subtle);
}

.leaderboard-table .virtual-table-viewport::-webkit-scrollbar-thumb {
    background: var(--border-strong);
    border: 2px solid var(--bg-subtle);
    border-radius: 5px;
}

.leaderboard-table .virtual-table-viewport::-webkit-scrollbar-thumb:hover {
    background: var(--text-muted);
}

/* No width override: Gradio 6.33 renders the header as its own <table> with
   an inline width equal to the body rows' column sum. Stretching it to 100%
   widened the header cells but not the body cells, so headers drifted right
   of their columns whenever the table was narrower than the viewport. */
.leaderboard-table table {
    border-collapse: separate !important;
    border-spacing: 0 !important;
    font-size: 0.88rem;
}

/* Cap the table to the viewport space below its top edge so its bottom edge
   (and horizontal scrollbar) is on screen on load. Head JS sets
   --mseb-table-max from the table's current position and updates it as the
   page scrolls, so the table grows until it fills the space below the sticky
   top bar. The fallback applies before the JS runs. */
.leaderboard-table .virtual-table-viewport {
    max-height: var(
        --mseb-table-max,
        max(420px, calc(100vh - var(--mseb-sticky-top, 4.5rem) - 1.5rem))
    ) !important;
}

.leaderboard-table table[aria-hidden="true"] {
    width: max-content !important;
}

.leaderboard-table table[aria-hidden="true"] th,
.leaderboard-table table[aria-hidden="true"] td {
    width: auto !important;
    white-space: nowrap !important;
}

.leaderboard-table th {
    background-color: var(--bg-subtle) !important;
    color: var(--text-body) !important;
    font-size: 0.81rem !important;
    font-weight: 700 !important;
    padding: 0.38rem 0.32rem !important;
    box-sizing: border-box !important;
    text-align: center !important;
    border-bottom: 2px solid var(--border-color) !important;
    white-space: nowrap !important;
    position: sticky;
    top: 0;
    z-index: 10;
}

.leaderboard-table th:first-child,
.leaderboard-table .body-cell:first-child {
    text-align: center !important;
}

.leaderboard-table th:nth-child(2),
.leaderboard-table .body-cell:nth-child(2) {
    text-align: left !important;
}

.leaderboard-table th:nth-child(3),
.leaderboard-table .body-cell:nth-child(3) {
    text-align: left !important;
}

/* Center headers over centered values (Rank, task / dataset score columns)
   on ranked tables only; Models and Tasks keep text columns left-aligned.
   Gradio lays header content out with flexbox, so text-align alone leaves the
   label left-justified; the cell menu button stays at the right edge. */
.mseb-ranked-table th:not(:nth-child(2)):not(:nth-child(3)) .cell-wrap {
    justify-content: center !important;
}

.mseb-ranked-table th:not(:nth-child(2)):not(:nth-child(3)) .header-content {
    flex: 1 1 auto !important;
    justify-content: center !important;
}

.mseb-ranked-table th:not(:nth-child(2)):not(:nth-child(3)) .header-button,
.mseb-ranked-table th:not(:nth-child(2)):not(:nth-child(3)) .header-button span {
    justify-content: center !important;
    text-align: center !important;
}

.leaderboard-table .body-cell {
    background-color: var(--bg-card);
    color: var(--text-body);
    padding: 0.38rem 0.5rem !important;
    box-sizing: border-box !important;
    border-bottom: 1px solid var(--border-soft) !important;
    text-align: center !important;
    vertical-align: middle !important;
    white-space: normal !important;
    overflow-wrap: break-word !important;
    word-break: normal !important;
}

.leaderboard-table .body-cell .cell-wrap {
    white-space: normal !important;
    overflow-wrap: break-word !important;
    word-break: normal !important;
}

.leaderboard-table .cell-wrap,
.leaderboard-table .body-cell > div,
.leaderboard-table th > div,
.leaderboard-table th span,
.leaderboard-table th button {
    padding: 0 !important;
    margin: 0 !important;
}

.leaderboard-table .virtual-row:hover .body-cell {
    background-color: var(--bg-subtle) !important;
}

.leaderboard-table .body-cell {
    cursor: pointer !important;
}

.leaderboard-table .body-cell:hover {
    background-color: var(--primary-soft) !important;
}

.leaderboard-table .body-cell a {
    color: var(--link-color) !important;
    font-weight: 600 !important;
    text-decoration: none !important;
}

.leaderboard-table .body-cell a:hover {
    text-decoration: underline !important;
}

.leaderboard-table .body-cell:not(:first-child):not(:nth-child(2)):not(:nth-child(3)) {
    font-family: var(--font-mono) !important;
    font-variant-numeric: tabular-nums;
}

.leaderboard-table .body-cell ul,
.leaderboard-table .body-cell ol,
.leaderboard-table .body-cell li {
    list-style: none !important;
    list-style-type: none !important;
    display: inline !important;
    margin: 0 !important;
    padding: 0 !important;
}

.leaderboard-table .body-cell li::marker,
.leaderboard-table .body-cell *::marker {
    content: "" !important;
    display: none !important;
}

/* Gradio 6.33 body cells lay out their value with flexbox (and a full-width
   span), so text-align on the cell alone does not position values. Ranked
   tables center values under their centered headers, except the Model and
   Tags columns; Models / Tasks tables keep every value left-aligned under
   their left-aligned headers. */
.mseb-ranked-table .body-cell .cell-wrap {
    justify-content: center !important;
}

.mseb-ranked-table .body-cell .cell-wrap > span {
    text-align: center !important;
}

.mseb-ranked-table .body-cell:nth-child(2) .cell-wrap,
.mseb-ranked-table .body-cell:nth-child(3) .cell-wrap,
.leaderboard-table:not(.mseb-ranked-table) .body-cell .cell-wrap {
    justify-content: flex-start !important;
}

.mseb-ranked-table .body-cell:nth-child(2) .cell-wrap > span,
.mseb-ranked-table .body-cell:nth-child(3) .cell-wrap > span,
.leaderboard-table:not(.mseb-ranked-table) .body-cell .cell-wrap > span {
    text-align: left !important;
}


.task-info-banner {
    background: var(--banner-gradient);
    border: 1px solid var(--info-border);
    border-radius: 0.5rem;
    padding: 0.72rem 1rem;
    margin-bottom: 0.75rem;
}

.task-info-title {
    font-weight: 700;
    font-size: 1rem;
    color: var(--info-text);
    margin-bottom: 0.2rem;
}

.task-info-desc {
    font-size: 0.86rem;
    color: var(--text-body);
}

.inactive-task-banner,
.empty-filter-banner {
    background: var(--warn-soft);
    border: 1px solid var(--warn-border);
    border-radius: 0.5rem;
    padding: 0.75rem 1rem;
    margin: 0.5rem 0;
    color: var(--warn-text);
    font-size: 0.88rem;
}

#citation-textbox textarea {
    font-family: var(--font-mono) !important;
    font-size: 0.84rem !important;
    background: var(--bg-subtle) !important;
}

.markdown-text h1 {
    font-size: 1.5rem;
    font-weight: 700;
    margin-top: 1rem;
    margin-bottom: 0.65rem;
    color: var(--text-main);
}

.markdown-text h2 {
    font-size: 1.2rem;
    font-weight: 700;
    margin-top: 1.15rem;
    margin-bottom: 0.45rem;
    color: var(--text-strong);
    border-bottom: 1px solid var(--border-color);
    padding-bottom: 0.3rem;
}

.markdown-text h3 {
    font-size: 1.05rem;
    font-weight: 600;
    margin-top: 0.85rem;
    margin-bottom: 0.35rem;
    color: var(--text-body);
}

.markdown-text p, .markdown-text li {
    font-size: 0.92rem;
    line-height: 1.6;
    color: var(--text-body);
}

/* ==========================================================================
   Rightmost Detailed Result Inspector Pane (Atlas-Inspired)
   ========================================================================== */
.mseb-detail-pane {
    display: flex !important;
    flex-direction: column !important;
    flex-wrap: nowrap !important;
    align-self: flex-start !important;
    /* Width is user-adjustable (drag the left edge); see head JS. */
    flex: 0 0 var(--mseb-detail-w, 390px) !important;
    width: var(--mseb-detail-w, 390px) !important;
    max-width: var(--mseb-detail-w, 390px) !important;
    min-width: 0 !important;
    position: sticky !important;
    top: var(--mseb-sticky-top, 4.5rem) !important;
    max-height: calc(100vh - var(--mseb-sticky-top, 4.5rem) - 4.5rem) !important;
    overflow-x: hidden !important;
    overflow-y: auto !important;
    background: var(--bg-card) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: 0.75rem !important;
    padding: 0.7rem 0.85rem 0.9rem 0.85rem !important;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.08) !important;
    box-sizing: border-box !important;
    gap: 0.5rem !important;
}

/* Gradio 6 keeps visible=False blocks in the DOM with class `hide`; the
   `display: flex !important` above would otherwise keep a closed pane shown. */
.mseb-detail-pane.hide {
    display: none !important;
}

.mseb-detail-pane > div {
    flex: 0 0 auto !important;
    width: 100% !important;
    max-width: 100% !important;
    min-width: 0 !important;
    height: auto !important;
}

/* Keep the title and close button visible while the pane body scrolls. */
.mseb-dp-topbar {
    position: sticky !important;
    top: -0.7rem !important;
    z-index: 5 !important;
    background: var(--bg-card) !important;
    margin-top: -0.7rem !important;
    padding-top: 0.7rem !important;
    display: flex !important;
    flex-direction: row !important;
    flex-wrap: nowrap !important;
    align-items: center !important;
    justify-content: space-between !important;
    width: 100% !important;
    border-bottom: 1px solid var(--border-color) !important;
    padding-bottom: 0.45rem !important;
    margin-bottom: 0.3rem !important;
    gap: 0.5rem !important;
}

.mseb-dp-topbar > div {
    flex: 0 0 auto !important;
    width: auto !important;
    min-width: fit-content !important;
    padding: 0 !important;
    margin: 0 !important;
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
}

.mseb-dp-topbar-title {
    font-size: 0.82rem;
    font-weight: 800;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    color: var(--text-muted);
}

.mseb-dp-close-btn button,
button.mseb-dp-close-btn {
    flex: 0 0 auto !important;
    min-width: 28px !important;
    width: 28px !important;
    height: 28px !important;
    padding: 0 !important;
    border-radius: 0.4rem !important;
    border: 1px solid var(--border-strong) !important;
    background: var(--bg-card) !important;
    color: var(--text-body) !important;
    font-size: 0.86rem !important;
    font-weight: 700 !important;
    line-height: 1 !important;
    cursor: pointer !important;
    box-shadow: none !important;
}

.mseb-dp-close-btn button:hover,
button.mseb-dp-close-btn:hover {
    background: var(--bg-muted) !important;
    color: var(--text-main) !important;
}

.mseb-dp-root {
    font-size: 0.82rem;
    color: var(--text-main);
    line-height: 1.45;
}

.mseb-dp-head {
    padding-bottom: 0.55rem;
    border-bottom: 1px solid var(--border-color);
    margin-bottom: 0.65rem;
}

.mseb-dp-kind {
    display: inline-block;
    font-size: 0.7rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--link-color);
    background: var(--primary-soft);
    border: 1px solid var(--primary-border);
    border-radius: 999px;
    padding: 0.08rem 0.48rem;
    margin-bottom: 0.32rem;
}

.mseb-dp-title {
    font-size: 0.96rem;
    font-weight: 800;
    color: var(--text-main);
    word-break: break-word;
}

.mseb-dp-sub {
    font-size: 0.78rem;
    color: var(--text-muted);
    margin-top: 0.12rem;
    word-break: break-word;
}

.mseb-dp-section {
    padding: 0.55rem 0;
    border-bottom: 1px solid var(--border-soft);
}

.mseb-dp-section:last-child {
    border-bottom: none;
}

.mseb-dp-section-title {
    display: flex;
    align-items: center;
    gap: 0.45rem;
    font-size: 0.78rem;
    font-weight: 700;
    color: var(--text-body);
    margin-bottom: 0.45rem;
}

.mseb-dp-kv-grid {
    display: flex;
    flex-direction: column;
    gap: 0.42rem;
}

.mseb-dp-kv-row {
    display: grid;
    grid-template-columns: 108px minmax(0, 1fr);
    gap: 0.5rem;
    align-items: start;
}

.mseb-dp-k {
    font-size: 0.75rem;
    color: var(--text-muted);
    font-weight: 600;
}

.mseb-dp-v {
    font-size: 0.78rem;
    color: var(--text-main);
    word-break: break-word;
}

.mseb-dp-big-val {
    font-family: var(--font-mono);
    font-size: 1.05rem;
    font-weight: 800;
    color: var(--text-main);
}

.mseb-dp-badge-op {
    display: inline-block;
    font-family: var(--font-mono);
    font-size: 0.71rem;
    font-weight: 700;
    background: var(--bg-muted);
    border: 1px solid var(--border-strong);
    color: var(--text-body);
    border-radius: 0.35rem;
    padding: 0.08rem 0.42rem;
}

.mseb-dp-badge-avail {
    display: inline-block;
    font-family: var(--font-mono);
    font-size: 0.7rem;
    font-weight: 700;
    background: var(--ok-soft);
    border: 1px solid var(--ok-border);
    color: var(--ok-text);
    border-radius: 999px;
    padding: 0.05rem 0.45rem;
}

.mseb-dp-badge-public {
    display: inline-block;
    font-size: 0.7rem;
    font-weight: 700;
    background: var(--primary-soft);
    color: var(--link-color);
    border: 1px solid var(--primary-border);
    border-radius: 999px;
    padding: 0.05rem 0.45rem;
}

.mseb-dp-badge-internal {
    display: inline-block;
    font-size: 0.7rem;
    font-weight: 700;
    background: var(--warn-soft);
    color: var(--warn-text);
    border: 1px solid var(--warn-border);
    border-radius: 999px;
    padding: 0.05rem 0.45rem;
}

.mseb-dp-formula-box {
    background: var(--bg-subtle);
    border: 1px solid var(--border-color);
    border-radius: 0.45rem;
    padding: 0.42rem 0.55rem;
    font-family: var(--font-mono);
    font-size: 0.74rem;
}

.mseb-dp-formula-op {
    font-weight: 700;
    color: var(--text-body);
}

.mseb-dp-formula-chips {
    display: flex;
    flex-wrap: wrap;
    gap: 0.25rem;
    padding: 0.22rem 0 0.22rem 0.65rem;
}

.mseb-dp-formula-chip {
    display: inline-block;
    background: var(--primary-soft-strong);
    color: var(--primary-text-strong);
    border-radius: 0.3rem;
    padding: 0.08rem 0.38rem;
    font-size: 0.71rem;
    font-weight: 600;
}

.mseb-dp-formula-more {
    background: var(--bg-muted-strong);
    color: var(--text-muted);
}

.mseb-dp-links {
    display: flex;
    flex-wrap: wrap;
    gap: 0.3rem;
    margin-top: 0.15rem;
}

.mseb-dp-link-pill {
    display: inline-flex;
    align-items: center;
    padding: 0.14rem 0.48rem;
    border-radius: 0.38rem;
    border: 1px solid var(--border-strong);
    background: var(--bg-card);
    color: var(--link-color) !important;
    font-size: 0.72rem;
    font-weight: 600;
    text-decoration: none !important;
    white-space: nowrap;
}

.mseb-dp-link-pill:hover {
    background: var(--primary-soft);
    border-color: var(--primary-border-strong);
}

.mseb-dp-inline-link {
    color: var(--link-color) !important;
    text-decoration: underline !important;
    word-break: break-all;
}

.mseb-dp-inputs {
    display: flex;
    flex-direction: column;
    gap: 0.45rem;
}

.mseb-dp-input-card {
    display: grid;
    grid-template-columns: minmax(0, 1fr) auto;
    gap: 0.5rem;
    padding: 0.45rem 0.55rem;
    background: var(--bg-subtle);
    border: 1px solid var(--border-color);
    border-radius: 0.45rem;
}

.mseb-dp-input-name {
    font-weight: 700;
    font-size: 0.78rem;
    color: var(--text-main);
    word-break: break-word;
}

.mseb-dp-input-kind {
    font-size: 0.69rem;
    color: var(--text-subtle);
    word-break: break-word;
}

.mseb-dp-input-right {
    text-align: right;
    display: flex;
    flex-direction: column;
    align-items: flex-end;
    gap: 0.22rem;
}

.mseb-dp-input-metric {
    font-size: 0.74rem;
    color: var(--text-muted);
    white-space: nowrap;
}

.mseb-dp-score-pill {
    display: inline-block;
    font-family: var(--font-mono);
    font-size: 0.76rem;
    font-weight: 700;
    background: var(--primary-soft-strong);
    color: var(--primary-text-strong);
    border-radius: 0.3rem;
    padding: 0.05rem 0.4rem;
}

.mseb-dp-score-pill-sm {
    display: inline-block;
    font-family: var(--font-mono);
    font-size: 0.71rem;
    font-weight: 700;
    background: var(--info-soft);
    color: var(--info-text);
    border-radius: 0.28rem;
    padding: 0.03rem 0.32rem;
}

.mseb-dp-score-missing {
    background: var(--bg-muted) !important;
    color: var(--text-subtle) !important;
}

.mseb-dp-calc-line {
    font-family: var(--font-mono);
    font-size: 0.71rem;
    color: var(--text-body);
    white-space: nowrap;
}

.mseb-dp-nested {
    margin-top: 0.2rem;
    width: 100%;
    text-align: left;
}

.mseb-dp-nested summary {
    cursor: pointer;
    font-size: 0.73rem;
    font-weight: 600;
    color: var(--text-body);
    user-select: none;
}

.mseb-dp-sub-list {
    display: flex;
    flex-direction: column;
    gap: 0.22rem;
    margin-top: 0.3rem;
    padding-left: 0.35rem;
    border-left: 2px solid var(--border-strong);
}

.mseb-dp-sub-item {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.4rem;
    font-size: 0.72rem;
}

.mseb-dp-sub-name {
    color: var(--text-body);
    word-break: break-word;
}

.mseb-dp-sub-right {
    display: inline-flex;
    align-items: center;
    gap: 0.25rem;
    flex-shrink: 0;
}

.mseb-dp-metrics-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.76rem;
    border: 1px solid var(--border-color);
    border-radius: 0.45rem;
    overflow: hidden;
}

.mseb-dp-metrics-table td {
    padding: 0.32rem 0.48rem;
    border-bottom: 1px solid var(--border-soft);
    vertical-align: top;
}

.mseb-dp-metric-primary {
    background: var(--primary-soft-strong) !important;
}

.mseb-dp-metric-primary .mseb-dp-metric-desc {
    color: var(--text-body);
}

.mseb-dp-metric-val {
    font-family: var(--font-mono);
    font-variant-numeric: tabular-nums;
    font-weight: 700;
    text-align: right;
    white-space: nowrap;
}

.mseb-dp-metric-desc {
    font-size: 0.69rem;
    color: var(--text-muted);
    margin-top: 0.1rem;
}

.mseb-dp-json-details summary {
    cursor: pointer;
    font-size: 0.78rem;
    font-weight: 700;
    color: var(--text-body);
    margin-bottom: 0.35rem;
}

.mseb-dp-json-pre {
    background: var(--bg-subtle);
    border: 1px solid var(--border-color);
    border-radius: 0.45rem;
    padding: 0.55rem 0.65rem;
    font-family: var(--font-mono);
    font-size: 0.71rem;
    line-height: 1.45;
    max-height: 360px;
    overflow: auto;
    white-space: pre-wrap;
    word-break: break-word;
    margin: 0;
}

.mseb-dp-empty {
    font-size: 0.78rem;
    color: var(--text-muted);
    padding: 0.45rem 0;
}
"""

# Viewport-dependent layout, injected through `gr.Blocks(head=...)` rather than
# CUSTOM_CSS: Gradio prefixes every custom-CSS selector inside @media with
# `.gradio-container... .contain`, so media rules there never match the outer
# containers. `:root` / `#id` selectors keep these above Gradio's specificity.
HEAD_CSS = """
@media (min-width: 721px) {
    /* Keep the leading columns (Rank + Model on leaderboards, the first column on
       Models / Tasks) visible when the table scrolls sideways. Gradio 6.33 no
       longer implements DataFrame pinned_columns; components.py tags the table
       with mseb-pin-<n>, and head JS sets --mseb-pin1-w to the first column's
       width. Phones (<=720px) skip pinning, which would leave ~120px for scores.
       Lives in HEAD_CSS because Gradio prefixes custom-CSS selectors, which would
       outrank a phone override. */
    .leaderboard-table.mseb-pin-1 .header-table th:first-child,
    .leaderboard-table.mseb-pin-1 .virtual-row > .body-cell:first-child,
    .leaderboard-table.mseb-pin-2 .header-table th:nth-child(-n+2),
    .leaderboard-table.mseb-pin-2 .virtual-row > .body-cell:nth-child(-n+2) {
        position: sticky !important;
        left: 0 !important;
        z-index: 4 !important;
    }

    .leaderboard-table.mseb-pin-2 .header-table th:nth-child(2),
    .leaderboard-table.mseb-pin-2 .virtual-row > .body-cell:nth-child(2) {
        left: var(--mseb-pin1-w, 52px) !important;
        box-shadow: 2px 0 0 var(--border-color) !important;
    }

    .leaderboard-table.mseb-pin-1 .header-table th:first-child,
    .leaderboard-table.mseb-pin-2 .header-table th:nth-child(-n+2) {
        z-index: 11 !important;
    }
}
@media (max-width: 1439px) {
    /* Details opens as an overlay so it never squeezes the table. */
    #mseb-detail-pane {
        position: fixed !important;
        top: var(--mseb-sticky-top, 4.5rem) !important;
        right: 0.75rem !important;
        bottom: 0.75rem !important;
        left: auto !important;
        height: auto !important;
        min-height: 0 !important;
        margin: 0 !important;
        width: min(var(--mseb-detail-w, 440px), calc(100vw - 1.5rem)) !important;
        min-width: 0 !important;
        max-width: none !important;
        /* Abspos alignment (align-self: flex-start, inherited from the
           in-flow rule) would otherwise pin tall content to y=0. */
        align-self: auto !important;
        max-height: calc(100vh - var(--mseb-sticky-top, 4.5rem) - 0.75rem) !important;
        flex: none !important;
        z-index: 1001 !important;
        overflow-y: auto !important;
        box-shadow: 0 12px 32px rgba(15, 23, 42, 0.28) !important;
    }
}
@media (max-width: 1080px) {
    :root .gradio-container.gradio-container {
        padding: 0.35rem 0.5rem !important;
    }
    :root .gradio-container main.fillable,
    :root .gradio-container .main.fillable {
        padding-left: 0 !important;
        padding-right: 0 !important;
    }
    :root .gradio-container .contain .mseb-workspace-row.mseb-workspace-row {
        flex-wrap: wrap !important;
    }
    /* Collapsed Filters button takes its own row above the table. */
    :root .gradio-container .contain .mseb-filters-rail.mseb-filters-rail {
        position: static !important;
        flex: 1 1 100% !important;
        width: 100% !important;
    }
    :root .gradio-container .contain .mseb-main-col.mseb-main-col {
        flex: 1 1 100% !important;
        min-width: 0 !important;
    }
    :root .gradio-container .contain .mseb-hero-card.mseb-hero-card {
        grid-template-columns: minmax(0, 1fr) !important;
    }
    :root .gradio-container .contain .mseb-hero-kpis.mseb-hero-kpis {
        grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
    }
    /* The tab strip overflows into a "..." menu on narrow windows, so the
       CSV button drops into the flow, right-aligned above the table. */
    :root .gradio-container .contain .mseb-csv-float.mseb-csv-float {
        position: static !important;
        align-self: flex-end !important;
    }
    /* No floating CSV button to make room for in the tab strip. */
    :root .gradio-container .contain .tab-buttons > .tab-wrapper.tab-wrapper {
        padding-right: 0 !important;
    }
    :root .gradio-container .contain .mseb-filters-sidebar.mseb-filters-sidebar {
        position: static !important;
        max-height: none !important;
        flex: 1 1 100% !important;
        width: 100% !important;
        max-width: 100% !important;
        min-width: 0 !important;
    }
}
@media (max-width: 720px) {
    /* A wrapped top bar is tall on phones; let it scroll away. */
    :root .gradio-container .contain .mseb-topbar.mseb-topbar {
        position: static !important;
    }
    /* Let the external links wrap instead of running off-screen. */
    :root .gradio-container .contain .mseb-topbar > div:has(.mseb-ext-links) {
        flex: 1 1 100% !important;
        min-width: 0 !important;
        max-width: 100% !important;
    }
    /* Pinned Rank + Model would leave ~120px for scores on a phone. */
    :root .gradio-container .contain .leaderboard-table .pinned-column.pinned-column {
        position: static !important;
    }
    #mseb-detail-pane {
        top: 0.75rem !important;
        left: 0.5rem !important;
        right: 0.5rem !important;
        width: auto !important;
        max-height: calc(100vh - 1.5rem) !important;
    }
}
"""

custom_css = CUSTOM_CSS
