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

:root {
    --primary-color: #2563eb;
    --primary-hover: #1d4ed8;
    --primary-soft: #eff6ff;
    --bg-page: #f8fafc;
    --bg-card: #ffffff;
    --bg-muted: #f1f5f9;
    --border-color: #e2e8f0;
    --border-strong: #cbd5e1;
    --text-main: #0f172a;
    --text-muted: #475569;
    --text-subtle: #64748b;
    --font-mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
}

html,
body,
gradio-app {
    overflow-x: clip !important;
    overflow-y: visible !important;
}

.gradio-container {
    width: 100% !important;
    max-width: min(1600px, 100%) !important;
    margin: 0 auto !important;
    padding-top: 0.35rem !important;
    background: var(--bg-page) !important;
    overflow-x: clip !important;
    overflow-y: visible !important;
}

/* ==========================================================================
   Always-Visible Sticky Top Bar (Home | Benchmarks | Models | Tasks | Links)
   ========================================================================== */
.mseb-topbar {
    position: sticky !important;
    top: 0 !important;
    z-index: 1000 !important;
    background: rgba(255, 255, 255, 0.97) !important;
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
    color: #ffffff;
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

.mseb-nav-btn button,
button.mseb-nav-btn {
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
    color: var(--primary-color) !important;
    border-bottom: 2.5px solid var(--primary-color) !important;
    background: transparent !important;
}

.mseb-ext-links {
    display: flex;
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
    background: #ffffff;
    color: #334155 !important;
    font-size: 0.82rem;
    font-weight: 600;
    text-decoration: none !important;
    white-space: nowrap;
    transition: border-color 0.15s ease, color 0.15s ease, background 0.15s ease;
}

.mseb-ext-link:hover {
    border-color: var(--primary-color);
    color: var(--primary-color) !important;
    background: var(--primary-soft);
}

.mseb-filters-toggle-btn button,
button.mseb-filters-toggle-btn {
    border-radius: 0.5rem !important;
    border: 1px solid var(--border-strong) !important;
    background: #ffffff !important;
    color: #1e293b !important;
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
    color: var(--primary-color) !important;
    background: var(--primary-soft) !important;
}

.mseb-filters-toggle-active button {
    border-color: #93c5fd !important;
    background: #eff6ff !important;
    color: #1d4ed8 !important;
}

/* ==========================================================================
   Main Two-Column Workspace (Content Left + Hideable Filters Right Pane)
   ========================================================================== */
.mseb-workspace-row {
    align-items: flex-start !important;
    gap: 1rem !important;
    overflow: visible !important;
}

.mseb-main-col {
    flex: 1 1 0% !important;
    min-width: 0 !important;
}

.mseb-main-col > div,
.mseb-main-col .column {
    flex: 0 0 auto !important;
    height: auto !important;
}

.mseb-filters-sidebar {
    position: sticky !important;
    top: 4.5rem !important;
    align-self: flex-start !important;
    max-height: calc(100vh - 7.75rem) !important;
    flex-wrap: nowrap !important;
    overflow-x: hidden !important;
    overflow-y: auto !important;
    box-sizing: border-box !important;
    flex: 0 0 340px !important;
    width: 340px !important;
    max-width: 340px !important;
    min-width: 310px !important;
    background: #ffffff !important;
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
.mseb-subfilter-card,
.mseb-subfilter-card > div {
    flex: 0 0 auto !important;
    height: auto !important;
    min-height: 0 !important;
}

.mseb-subfilter-card {
    background: #ffffff !important;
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
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    padding: 0.25rem 0.62rem !important;
    font-size: 0.76rem !important;
    font-weight: 600 !important;
    min-height: 30px !important;
    border-radius: 0.42rem !important;
    border: 1px solid var(--border-strong) !important;
    background: #ffffff !important;
    color: #334155 !important;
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
    color: var(--primary-color) !important;
}

/* Filter Cards (Model Filters vs Task Filters) */
.mseb-filter-group {
    background: #f8fafc !important;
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
    background: #ffffff !important;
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
    grid-template-columns: repeat(3, minmax(0, 1fr)) !important;
    gap: 0.2rem !important;
    background: #e2e8f0 !important;
    padding: 0.2rem !important;
    border-radius: 0.5rem !important;
}

.mseb-segmented-radio label {
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    text-align: center !important;
    padding: 0.34rem 0.25rem !important;
    border-radius: 0.375rem !important;
    border: none !important;
    background: transparent !important;
    color: #475569 !important;
    font-size: 0.75rem !important;
    font-weight: 600 !important;
    cursor: pointer !important;
    margin: 0 !important;
}

.mseb-segmented-radio label:has(input:checked),
.mseb-segmented-radio label.selected {
    background: #ffffff !important;
    color: var(--primary-color) !important;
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
    background: #ffffff !important;
    color: #334155 !important;
    cursor: pointer !important;
    margin: 0 !important;
    transition: all 0.12s ease !important;
}

.mseb-pill-group input[type="checkbox"] {
    width: 12px !important;
    height: 12px !important;
    margin: 0 !important;
}

.mseb-pill-group label:has(input:checked),
.mseb-pill-group label.selected {
    background: var(--primary-color) !important;
    border-color: var(--primary-color) !important;
    color: #ffffff !important;
}

.lang-item-scroll {
    display: block !important;
    max-height: 220px !important;
    overflow-x: hidden !important;
    overflow-y: auto !important;
    padding-right: 0.35rem !important;
    scrollbar-gutter: stable;
    scrollbar-width: thin;
    scrollbar-color: #cbd5e1 transparent;
}

.lang-item-scroll::-webkit-scrollbar {
    width: 6px;
}

.lang-item-scroll::-webkit-scrollbar-thumb {
    background: #cbd5e1;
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
.mseb-hero-card {
    display: grid;
    grid-template-columns: minmax(0, 1fr) auto;
    gap: 1rem;
    align-items: center;
    background: #ffffff;
    border: 1px solid var(--border-color);
    border-left: 5px solid #2563eb;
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
    color: #334155;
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
    background: #f8fafc;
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
    color: var(--primary-color) !important;
    border-bottom: 2.5px solid var(--primary-color) !important;
}

.filter-panel {
    background: #ffffff;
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
    justify-content: space-between !important;
    margin-bottom: 0.25rem !important;
    gap: 0.5rem !important;
    width: 100% !important;
}

.column-selector-header > div:first-child {
    flex: 1 1 0% !important;
    width: auto !important;
    min-width: 0 !important;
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
    color: #334155 !important;
}

.toggle-all-btn button,
button.toggle-all-btn {
    padding: 0.22rem 0.68rem !important;
    font-size: 0.76rem !important;
    font-weight: 600 !important;
    border-radius: 0.375rem !important;
    background-color: #ffffff !important;
    border: 1px solid var(--border-strong) !important;
    color: #334155 !important;
    cursor: pointer !important;
    width: auto !important;
    min-width: 94px !important;
    min-height: 28px !important;
    box-shadow: none !important;
}

.toggle-all-btn button:hover {
    background-color: var(--bg-muted) !important;
    border-color: #94a3b8 !important;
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
    background: #ffffff;
    border: 1px solid var(--border-strong);
    border-radius: 0.375rem;
    padding: 0.2rem 0.52rem;
    font-size: 0.8rem;
    cursor: pointer;
    color: #334155;
}

.column-selector-group label:has(input:checked),
.column-selector-group label.selected {
    background-color: var(--primary-color) !important;
    color: #ffffff !important;
    border-color: var(--primary-color) !important;
}

/* ==========================================================================
   Leaderboard Table Styling (Gradio 5 Safe — Zero Width Runaway)
   ========================================================================== */
.leaderboard-table {
    border-radius: 0.65rem;
    border: 1px solid var(--border-color);
    background: #ffffff;
    overflow: hidden;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    margin-top: 0.5rem;
}

.leaderboard-table .table-wrap {
    overflow: hidden !important;
}

.leaderboard-table table {
    width: 100% !important;
    border-collapse: separate !important;
    border-spacing: 0 !important;
    font-size: 0.88rem;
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
    background-color: #f8fafc !important;
    color: #334155 !important;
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
.leaderboard-table td:first-child {
    text-align: center !important;
}

.leaderboard-table th:nth-child(2),
.leaderboard-table td:nth-child(2) {
    text-align: left !important;
}

.leaderboard-table th:nth-child(3),
.leaderboard-table td:nth-child(3) {
    text-align: left !important;
}

.leaderboard-table td {
    padding: 0.38rem 0.5rem !important;
    box-sizing: border-box !important;
    border-bottom: 1px solid #f1f5f9 !important;
    text-align: center !important;
    vertical-align: middle !important;
    white-space: normal !important;
    overflow-wrap: break-word !important;
    word-break: normal !important;
}

.leaderboard-table td .cell-wrap {
    white-space: normal !important;
    overflow-wrap: break-word !important;
    word-break: normal !important;
}

.leaderboard-table .cell-wrap,
.leaderboard-table td > div,
.leaderboard-table th > div,
.leaderboard-table th span,
.leaderboard-table th button {
    padding: 0 !important;
    margin: 0 !important;
}

.leaderboard-table tr:hover td {
    background-color: #f8fafc !important;
}

.leaderboard-table td a {
    color: #1d4ed8 !important;
    font-weight: 600 !important;
    text-decoration: none !important;
}

.leaderboard-table td a:hover {
    text-decoration: underline !important;
}

.leaderboard-table td:not(:first-child):not(:nth-child(2)):not(:nth-child(3)) {
    font-family: var(--font-mono) !important;
    font-variant-numeric: tabular-nums;
}

.leaderboard-table td ul,
.leaderboard-table td ol,
.leaderboard-table td li {
    list-style: none !important;
    list-style-type: none !important;
    display: inline !important;
    margin: 0 !important;
    padding: 0 !important;
}

.leaderboard-table td li::marker,
.leaderboard-table td *::marker {
    content: "" !important;
    display: none !important;
}

.task-info-banner {
    background: linear-gradient(135deg, #eff6ff 0%, #f0fdfa 100%);
    border: 1px solid #bae6fd;
    border-radius: 0.5rem;
    padding: 0.72rem 1rem;
    margin-bottom: 0.75rem;
}

.task-info-title {
    font-weight: 700;
    font-size: 1rem;
    color: #0369a1;
    margin-bottom: 0.2rem;
}

.task-info-desc {
    font-size: 0.86rem;
    color: #334155;
}

.inactive-task-banner,
.empty-filter-banner {
    background: #fffbeb;
    border: 1px solid #fde68a;
    border-radius: 0.5rem;
    padding: 0.75rem 1rem;
    margin: 0.5rem 0;
    color: #92400e;
    font-size: 0.88rem;
}

#citation-textbox textarea {
    font-family: var(--font-mono) !important;
    font-size: 0.84rem !important;
    background: #f8fafc !important;
}

.markdown-text h1 {
    font-size: 1.5rem;
    font-weight: 700;
    margin-top: 1rem;
    margin-bottom: 0.65rem;
    color: #0f172a;
}

.markdown-text h2 {
    font-size: 1.2rem;
    font-weight: 700;
    margin-top: 1.15rem;
    margin-bottom: 0.45rem;
    color: #1e293b;
    border-bottom: 1px solid #e2e8f0;
    padding-bottom: 0.3rem;
}

.markdown-text h3 {
    font-size: 1.05rem;
    font-weight: 600;
    margin-top: 0.85rem;
    margin-bottom: 0.35rem;
    color: #334155;
}

.markdown-text p, .markdown-text li {
    font-size: 0.92rem;
    line-height: 1.6;
    color: #374151;
}

@media (max-width: 1080px) {
    .mseb-hero-card {
        grid-template-columns: 1fr;
    }
    .mseb-filters-sidebar {
        position: static !important;
        max-height: none !important;
        overflow-x: visible !important;
        overflow-y: visible !important;
        flex: 1 1 100% !important;
        width: 100% !important;
        max-width: 100% !important;
    }
}
"""

custom_css = CUSTOM_CSS
