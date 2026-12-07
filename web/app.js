/* =====================================================================
   CBIR · Recherche par forme — logique applicative
   Vanilla JS, aucune dépendance hors Chart.js. Tout est encapsulé dans une IIFE.
   Un seul objet d'état (`state`), de petites fonctions de rendu.
   ===================================================================== */
(function () {
    "use strict";

    /* ---------- 1. Constantes et libellés ---------- */
    const THEME_KEY = "cbir-theme";
    const MAX_UPLOAD_BYTES = 8 * 1024 * 1024;
    const K_UI_CAP = 30;
    const DEBOUNCE_MS = 250;
    const SVG_NS = "http://www.w3.org/2000/svg";

    // Libellés d'affichage (clés = identifiants de l'API ; repli sur la clé brute)
    const VECTOR_LABELS = { forme: "Forme / contour", squelette: "Squelette", concat: "Forme + squelette" };
    const DISTANCE_LABELS = { euclidean: "Euclidienne", l1: "Manhattan (L1)", cosine: "Cosinus" };
    const METRIC_KEYS = ["mAP", "P@5", "P@10", "R@10", "R-prec", "top1", "bullseye"];
    const TOAST_ICONS = { success: "i-circle-check", error: "i-circle-x", warning: "i-alert", info: "i-info" };

    /* ---------- 2. État global ---------- */
    const state = {
        theme: "dark",
        tab: "search",
        meta: null,
        images: [],
        imagesByName: new Map(),
        source: "database",          // "database" | "upload"
        selected: null,              // image de la base choisie
        upload: null,                // { file, objectUrl }
        revoke: [],                  // object URLs à libérer
        vector: "concat",
        distance: "cosine",
        k: 10,
        kMax: K_UI_CAP,
        controller: null,            // AbortController de la recherche en cours
        seq: 0,                      // numéro de la dernière recherche lancée
        debounce: 0,
        searching: false,
        lastQuery: null,             // requête utilisée par la dernière recherche
        response: null,              // dernière réponse /api/search réussie
        responseQuery: null,
        picker: { open: false, built: false, query: "", cls: "", lastFocus: null },
        base: { query: "", cls: "" },
        lightbox: { open: false, index: 0, lastFocus: null },
        eval: {
            status: "idle",          // idle | loading | ready | error
            data: null, rows: [], vectors: [], distances: [],
            sort: { key: "mAP", dir: "desc" },
            apDistance: ""
        },
        charts: {},
        chartsDirty: true,
        chartWarned: false
    };

    const dom = {};
    let pickerNav = null;
    let baseNav = null;
    let resultsNav = null;

    /* ---------- 3. Utilitaires ---------- */
    function el(tag, props, ...children) {
        const node = document.createElement(tag);
        if (props) {
            for (const [key, value] of Object.entries(props)) {
                if (value === null || value === undefined || value === false) continue;
                if (key === "className") node.className = value;
                else if (key === "text") node.textContent = value;
                else if (key === "dataset") Object.assign(node.dataset, value);
                else node.setAttribute(key, value === true ? "" : String(value));
            }
        }
        appendAll(node, children);
        return node;
    }

    function appendAll(node, children) {
        for (const child of children) {
            if (child === null || child === undefined || child === false) continue;
            if (Array.isArray(child)) appendAll(node, child);
            else node.append(child instanceof Node ? child : document.createTextNode(String(child)));
        }
    }

    function icon(id, extraClass) {
        const svg = document.createElementNS(SVG_NS, "svg");
        svg.setAttribute("class", "icon" + (extraClass ? " " + extraClass : ""));
        svg.setAttribute("aria-hidden", "true");
        const use = document.createElementNS(SVG_NS, "use");
        use.setAttribute("href", "#" + id);
        svg.appendChild(use);
        return svg;
    }

    function setHidden(node, hidden) {
        if (!node) return;
        if (hidden) node.setAttribute("hidden", "");
        else node.removeAttribute("hidden");
    }

    const fmtCache = {};
    function fmtN(value, digits) {
        if (!Number.isFinite(value)) return "—";
        if (!fmtCache[digits]) {
            fmtCache[digits] = new Intl.NumberFormat("fr-FR", { minimumFractionDigits: digits, maximumFractionDigits: digits });
        }
        return fmtCache[digits].format(value);
    }
    const fmtPct = (v) => (Number.isFinite(v) ? fmtN(v * 100, 1) + "\u00a0%" : "—");
    const clamp01 = (v) => Math.min(1, Math.max(0, Number.isFinite(v) ? v : 0));
    const plural = (n, one, many) => (n >= 2 ? many : one);
    const unique = (arr) => Array.from(new Set(arr));
    const mean = (arr) => (arr.length ? arr.reduce((s, v) => s + v, 0) / arr.length : NaN);
    const capitalize = (s) => { s = String(s || ""); return s.charAt(0).toUpperCase() + s.slice(1); };
    const vecLabel = (v) => VECTOR_LABELS[v] || String(v);
    const distLabel = (d) => DISTANCE_LABELS[d] || String(d);
    const reduceMotion = () => !!(window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches);

    // Teinte déterministe par classe (hash FNV-1a → HSL), aucune liste codée en dur
    function hueFor(name) {
        const s = String(name).toLowerCase();
        let h = 2166136261;
        for (let i = 0; i < s.length; i++) {
            h ^= s.charCodeAt(i);
            h = Math.imul(h, 16777619) >>> 0;
        }
        return h % 360;
    }
    function applyHue(node, name) { node.style.setProperty("--h", String(hueFor(name))); }

    function setChip(node, name) {
        if (name) {
            node.textContent = name;
            applyHue(node, name);
            setHidden(node, false);
        } else {
            node.textContent = "";
            setHidden(node, true);
        }
    }

    function formatBytes(n) {
        if (n < 1024) return n + " o";
        if (n < 1024 * 1024) return Math.round(n / 1024) + " Ko";
        return fmtN(n / (1024 * 1024), 1) + " Mo";
    }

    // N'accepte que des data-URI image, des chemins du même site et des blob:
    function safeSrc(u) {
        if (typeof u !== "string") return "";
        if (/^data:image\/(png|jpe?g|gif|webp|bmp);base64,/i.test(u)) return u;
        if (u.startsWith("/") && !u.startsWith("//")) return u;
        if (u.startsWith("blob:")) return u;
        return "";
    }

    function ordered(preferred, present) {
        const list = (preferred || []).filter((x) => present.includes(x));
        present.forEach((x) => { if (!list.includes(x)) list.push(x); });
        return list;
    }

    function getClasses() {
        if (state.meta && Array.isArray(state.meta.classes)) return state.meta.classes;
        const counts = new Map();
        state.images.forEach((i) => counts.set(i.class, (counts.get(i.class) || 0) + 1));
        return Array.from(counts, ([name, count]) => ({ name, count }));
    }
    function nImages() {
        return state.meta && Number.isFinite(state.meta.n_images) ? state.meta.n_images : state.images.length;
    }

    /* ---------- 4. Toasts ---------- */
    function toast(message, type, timeout) {
        type = TOAST_ICONS[type] ? type : "info";
        const duration = timeout || (type === "error" ? 7000 : 4500);
        const node = el("div", { className: "toast toast-" + type, role: type === "error" ? "alert" : "status" });
        const close = el("button", { className: "toast-close", type: "button", "aria-label": "Fermer la notification" }, icon("i-x"));
        node.append(icon(TOAST_ICONS[type], "toast-icon"), el("p", { className: "toast-msg", text: String(message) }), close);
        let timer = 0;
        const dismiss = () => {
            clearTimeout(timer);
            if (node.classList.contains("leaving")) return;
            node.classList.add("leaving");
            setTimeout(() => node.remove(), 220);
        };
        close.addEventListener("click", dismiss);
        node.addEventListener("mouseenter", () => clearTimeout(timer));
        node.addEventListener("mouseleave", () => { timer = setTimeout(dismiss, 2000); });
        dom.toastContainer.append(node);
        while (dom.toastContainer.children.length > 4) dom.toastContainer.firstElementChild.remove();
        timer = setTimeout(dismiss, duration);
    }

    /* ---------- 5. Thème ---------- */
    function storedTheme() {
        try {
            const t = localStorage.getItem(THEME_KEY);
            return t === "light" || t === "dark" ? t : null;
        } catch (e) { return null; }
    }

    function applyTheme(theme, persist) {
        state.theme = theme;
        document.documentElement.setAttribute("data-theme", theme);
        if (persist) {
            try { localStorage.setItem(THEME_KEY, theme); } catch (e) { /* stockage indisponible */ }
        }
        dom.themeToggle.setAttribute("title", theme === "dark" ? "Passer au thème clair" : "Passer au thème sombre");
        state.chartsDirty = true;
        ensureCharts();
    }

    function initTheme() {
        applyTheme(document.documentElement.getAttribute("data-theme") === "light" ? "light" : "dark", false);
        dom.themeToggle.addEventListener("click", () => applyTheme(state.theme === "dark" ? "light" : "dark", true));
        if (window.matchMedia) {
            const mq = window.matchMedia("(prefers-color-scheme: light)");
            const onChange = (e) => { if (!storedTheme()) applyTheme(e.matches ? "light" : "dark", false); };
            if (mq.addEventListener) mq.addEventListener("change", onChange);
        }
    }

    /* ---------- 6. Accès API ---------- */
    async function api(url, opts, config) {
        const silent = !!(config && config.silent);
        try {
            const res = await fetch(url, opts || {});
            let data = null;
            try {
                data = await res.json();
            } catch (err) {
                if (err && err.name === "AbortError") throw err;
                data = null;
            }
            if (!res.ok) {
                const msg = data && data.error ? String(data.error) : "Erreur " + res.status;
                if (!silent) toast(msg, "error");
                return { ok: false, status: res.status, data, error: msg };
            }
            if (data === null) {
                const msg = "Réponse invalide du serveur.";
                if (!silent) toast(msg, "error");
                return { ok: false, status: res.status, data: null, error: msg };
            }
            return { ok: true, status: res.status, data };
        } catch (err) {
            if (err && err.name === "AbortError") return { ok: false, aborted: true };
            const msg = "Impossible de joindre le serveur.";
            if (!silent) toast(msg, "error");
            return { ok: false, status: 0, data: null, error: msg };
        }
    }

    /* ---------- 7. Navigation clavier dans les galeries ---------- */
    function neighbor(items, current, key) {
        const r = current.getBoundingClientRect();
        const cx = r.left + r.width / 2;
        const cy = r.top + r.height / 2;
        const down = key === "ArrowDown";
        let best = null;
        let bestScore = Infinity;
        items.forEach((item) => {
            if (item === current) return;
            const b = item.getBoundingClientRect();
            const dy = b.top + b.height / 2 - cy;
            const dx = b.left + b.width / 2 - cx;
            if (down ? dy <= r.height / 2 : dy >= -r.height / 2) return;
            const score = Math.round(Math.abs(dy) / 8) * 100000 + Math.abs(dx);
            if (score < bestScore) { bestScore = score; best = item; }
        });
        return best;
    }

    function createGridNav(container, itemSel, options) {
        const roving = !!(options && options.roving);
        const all = () => Array.from(container.querySelectorAll(itemSel));
        const isShown = (node) => {
            for (let n = node; n && n !== container; n = n.parentElement) {
                if (n.hasAttribute("hidden")) return false;
            }
            return true;
        };
        const visible = () => all().filter(isShown);
        function setActive(item) { all().forEach((i) => { i.tabIndex = i === item ? 0 : -1; }); }
        function refresh(preferred) {
            if (!roving) return;
            const items = visible();
            setActive(preferred && items.includes(preferred) ? preferred : (items[0] || null));
        }
        if (roving) {
            container.addEventListener("focusin", (e) => {
                const item = e.target.closest(itemSel);
                if (item && container.contains(item)) setActive(item);
            });
        }
        container.addEventListener("keydown", (e) => {
            const current = e.target.closest(itemSel);
            if (!current || !container.contains(current)) return;
            const items = visible();
            const index = items.indexOf(current);
            let next = null;
            switch (e.key) {
                case "ArrowRight": next = items[index + 1]; break;
                case "ArrowLeft": next = items[index - 1]; break;
                case "ArrowDown":
                case "ArrowUp": next = neighbor(items, current, e.key); break;
                case "Home": next = items[0]; break;
                case "End": next = items[items.length - 1]; break;
                default: return;
            }
            e.preventDefault();
            if (next) { next.focus(); next.scrollIntoView({ block: "nearest" }); }
        });
        return { refresh, visible };
    }

    /* ---------- 8. Modales : verrouillage, focus, fermeture ---------- */
    function setModalOpen(on) {
        document.body.classList.toggle("modal-open", on);
        const app = document.querySelector(".app");
        if (app) {
            if ("inert" in app) app.inert = on;
            else app.setAttribute("aria-hidden", String(on));
        }
    }

    function trapFocus(e, container) {
        if (e.key !== "Tab" || !container) return;
        const focusable = Array.from(container.querySelectorAll("button, [href], input, select, textarea, [tabindex]"))
            .filter((n) => !n.disabled && n.tabIndex >= 0 && !n.closest("[hidden]"));
        if (!focusable.length) { e.preventDefault(); return; }
        const first = focusable[0];
        const last = focusable[focusable.length - 1];
        const active = document.activeElement;
        if (e.shiftKey && (active === first || !container.contains(active))) { e.preventDefault(); last.focus(); }
        else if (!e.shiftKey && (active === last || !container.contains(active))) { e.preventDefault(); first.focus(); }
    }

    // Ferme au clic sur le fond seulement si le clic a aussi commencé sur le fond
    function bindBackdropClose(backdrop, close) {
        let downOnBackdrop = false;
        backdrop.addEventListener("pointerdown", (e) => { downOnBackdrop = e.target === backdrop; });
        backdrop.addEventListener("click", (e) => { if (e.target === backdrop && downOnBackdrop) close(); });
    }

    /* ---------- 9. Filtres par classe (chips) ---------- */
    function buildChips(container, onChange) {
        container.replaceChildren();
        const make = (label, value, count, withDot) => {
            const btn = el("button", {
                className: "chip-btn", type: "button",
                "aria-pressed": value === "" ? "true" : "false",
                dataset: { value }
            });
            if (withDot) {
                const dot = el("span", { className: "chip-dot", "aria-hidden": "true" });
                applyHue(dot, value);
                btn.append(dot);
            }
            btn.append(el("span", { text: label }), el("span", { className: "chip-count", text: String(count) }));
            return btn;
        };
        container.append(make("Toutes", "", nImages(), false));
        getClasses().forEach((c) => container.append(make(c.name, c.name, c.count, true)));
        container.addEventListener("click", (e) => {
            const btn = e.target.closest(".chip-btn");
            if (!btn) return;
            container.querySelectorAll(".chip-btn").forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
            onChange(btn.dataset.value);
        });
    }

    /* ---------- 10. Chargement des données de base ---------- */
    async function loadData() {
        setBaseLoading(true);
        const [metaRes, imgRes] = await Promise.all([api("/api/meta"), api("/api/images")]);
        if (metaRes.ok) state.meta = metaRes.data;
        if (imgRes.ok && imgRes.data && Array.isArray(imgRes.data.images)) {
            state.images = imgRes.data.images;
            state.imagesByName = new Map(state.images.map((i) => [i.name, i]));
        }
        applyMeta();
        buildBase();
        setBaseLoading(false);
        updateSelectedCard();
        updateSearchButton();
    }

    function toggleOptions(container, allowed) {
        container.querySelectorAll("input").forEach((input) => {
            const ok = !Array.isArray(allowed) || allowed.includes(input.value);
            input.disabled = !ok;
            const label = input.closest("label");
            if (label) setHidden(label, !ok);
        });
    }

    function availableValues(container) {
        return Array.from(container.querySelectorAll("input")).filter((i) => !i.disabled).map((i) => i.value);
    }
    function pickDefault(values, preferred) {
        return values.includes(preferred) ? preferred : (values[0] || preferred);
    }
    function defaultParams() {
        return {
            vector: pickDefault(availableValues(dom.vectorCards), "concat"),
            distance: pickDefault(availableValues(dom.distanceSeg), "cosine"),
            k: Math.min(10, state.kMax)
        };
    }

    function applyMeta() {
        const meta = state.meta;
        dom.statImages.textContent = String(nImages());
        dom.statClasses.textContent = String(getClasses().length);
        const apiKMax = meta && Number.isFinite(meta.k_max) ? meta.k_max : K_UI_CAP;
        state.kMax = Math.max(1, Math.min(K_UI_CAP, apiKMax));
        dom.kSlider.max = String(state.kMax);
        dom.kMaxLabel.textContent = String(state.kMax);
        if (meta) {
            toggleOptions(dom.vectorCards, meta.vectors);
            toggleOptions(dom.distanceSeg, meta.distances);
        }
        const d = defaultParams();
        state.vector = d.vector;
        state.distance = d.distance;
        state.k = d.k;
        syncControls();
    }

    function syncControls() {
        dom.vectorCards.querySelectorAll("input").forEach((i) => { i.checked = i.value === state.vector; });
        dom.distanceSeg.querySelectorAll("input").forEach((i) => { i.checked = i.value === state.distance; });
        dom.kSlider.value = String(state.k);
        updateKDisplay();
    }

    function updateKDisplay() {
        const min = Number(dom.kSlider.min) || 1;
        const max = Number(dom.kSlider.max) || 1;
        const pct = max > min ? ((state.k - min) / (max - min)) * 100 : 100;
        dom.kSlider.style.setProperty("--fill", pct + "%");
        dom.kValue.textContent = String(state.k);
        dom.kSlider.setAttribute("aria-valuetext", state.k + " " + plural(state.k, "résultat", "résultats"));
    }

    /* ---------- 11. Onglets ---------- */
    function setTab(name, options) {
        state.tab = name;
        const panels = { search: dom.panelSearch, compare: dom.panelCompare, base: dom.panelBase };
        dom.tabs.forEach((btn) => {
            const on = btn.dataset.tab === name;
            btn.classList.toggle("active", on);
            btn.setAttribute("aria-selected", String(on));
            btn.tabIndex = on ? 0 : -1;
            if (on && options && options.focus) btn.focus();
        });
        Object.keys(panels).forEach((key) => {
            setHidden(panels[key], key !== name);
            panels[key].classList.toggle("active", key === name);
        });
        if (name === "compare") loadEvaluation(false);
        if (name === "base" && baseNav) baseNav.refresh();
    }

    function onTabKeydown(e) {
        const index = dom.tabs.findIndex((b) => b.dataset.tab === state.tab);
        let next = -1;
        if (e.key === "ArrowRight") next = (index + 1) % dom.tabs.length;
        else if (e.key === "ArrowLeft") next = (index - 1 + dom.tabs.length) % dom.tabs.length;
        else if (e.key === "Home") next = 0;
        else if (e.key === "End") next = dom.tabs.length - 1;
        if (next < 0) return;
        e.preventDefault();
        setTab(dom.tabs[next].dataset.tab, { focus: true });
    }

    /* ---------- 12. Requête : source, sélection, téléversement ---------- */
    function currentQuery() {
        if (state.source === "upload") {
            if (!state.upload) return null;
            return { type: "upload", file: state.upload.file, objectUrl: state.upload.objectUrl, label: state.upload.file.name };
        }
        if (!state.selected) return null;
        return { type: "database", name: state.selected.name, url: state.selected.url, cls: state.selected.class };
    }

    function sameQuery(a, b) {
        if (!a || !b || a.type !== b.type) return false;
        return a.type === "database" ? a.name === b.name : a.file === b.file;
    }

    function updateSearchButton() {
        dom.searchBtn.disabled = !currentQuery();
    }

    function setSource(src) {
        state.source = src;
        dom.sourceRadios.forEach((r) => { r.checked = r.value === src; });
        setHidden(dom.dbPicker, src !== "database");
        setHidden(dom.uploadPicker, src !== "upload");
        updateSearchButton();
    }

    function updateSelectedCard() {
        const s = state.selected;
        dom.selName.textContent = s ? s.name : "Aucune image";
        setChip(dom.selClass, s ? s.class : null);
        if (s) {
            dom.selThumb.src = safeSrc(s.url);
            dom.selThumb.alt = "Miniature de " + s.name;
        }
        setHidden(dom.selThumb, !s);
        setHidden(dom.selPlaceholder, !!s);
        dom.openPickerLabel.textContent = s ? "Changer" : "Choisir une image";
    }

    function validateFile(file) {
        if (!file) return "Aucun fichier sélectionné.";
        if (!file.type || !file.type.startsWith("image/")) return "Format non pris en charge : sélectionnez une image.";
        if (file.size > MAX_UPLOAD_BYTES) return "Fichier trop volumineux (8 Mo maximum).";
        return "";
    }

    // Liste déroulante « classe réelle » (facultative) pour obtenir les métriques sur une image téléversée
    function fillUploadClassSelect() {
        const sel = dom.uploadClassSelect;
        if (!sel || sel.options.length > 1) return;
        getClasses().filter((c) => c.count > 1).forEach((c) => {
            const o = document.createElement("option");
            o.value = c.name;
            o.textContent = c.name;
            sel.appendChild(o);
        });
    }

    function renderUploadCard() {
        const u = state.upload;
        setHidden(dom.dropZone, !!u);
        setHidden(dom.uploadCard, !u);
        setHidden(dom.uploadClassField, !u);
        setChip(dom.uploadClass, null);
        if (u) {
            fillUploadClassSelect();
            dom.uploadClassSelect.value = u.cls || "";
            dom.uploadThumb.src = u.objectUrl;
            dom.uploadName.textContent = u.file.name;
            dom.uploadName.title = u.file.name;
            dom.uploadSize.textContent = formatBytes(u.file.size);
        }
    }

    function flushRevoked(keep) {
        state.revoke = state.revoke.filter((url) => {
            if (url === keep) return true;
            URL.revokeObjectURL(url);
            return false;
        });
    }

    function setUpload(file) {
        const problem = validateFile(file);
        if (problem) { toast(problem, "error"); return; }
        if (state.upload) state.revoke.push(state.upload.objectUrl);
        state.upload = { file, objectUrl: URL.createObjectURL(file) };
        renderUploadCard();
        setSource("upload");
        runSearch();
        scrollToQuery();
    }

    function removeUpload() {
        if (!state.upload) return;
        const shown = state.responseQuery && state.responseQuery.type === "upload";
        const inFlight = state.searching && state.lastQuery && state.lastQuery.type === "upload";
        state.revoke.push(state.upload.objectUrl);
        state.upload = null;
        renderUploadCard();
        if (state.lastQuery && state.lastQuery.type === "upload") {
            cancelSearch();
            state.lastQuery = null;
        }
        if (shown) {
            state.response = null;
            state.responseQuery = null;
            resetResultsView();
        } else if (inFlight) {
            restoreAfterFailure();
        }
        flushRevoked(state.responseQuery && state.responseQuery.type === "upload" ? state.responseQuery.objectUrl : null);
        updateSearchButton();
    }

    function bindUpload() {
        const zone = dom.dropZone;
        let depth = 0;
        zone.addEventListener("click", () => dom.fileInput.click());
        zone.addEventListener("keydown", (e) => {
            if (e.key === "Enter" || e.key === " ") { e.preventDefault(); dom.fileInput.click(); }
        });
        zone.addEventListener("dragenter", (e) => { e.preventDefault(); depth++; zone.classList.add("drag-over"); });
        zone.addEventListener("dragover", (e) => { e.preventDefault(); });
        zone.addEventListener("dragleave", () => { depth = Math.max(0, depth - 1); if (!depth) zone.classList.remove("drag-over"); });
        zone.addEventListener("drop", (e) => {
            e.preventDefault();
            depth = 0;
            zone.classList.remove("drag-over");
            const files = e.dataTransfer && e.dataTransfer.files;
            if (files && files.length) setUpload(files[0]);
        });
        dom.fileInput.addEventListener("change", () => {
            const file = dom.fileInput.files && dom.fileInput.files[0];
            dom.fileInput.value = "";
            if (file) setUpload(file);
        });
        dom.uploadRemove.addEventListener("click", removeUpload);
        dom.uploadClassSelect.addEventListener("change", () => {
            if (state.upload) state.upload.cls = dom.uploadClassSelect.value || "";
        });
    }

    /* ---------- 13. Sélecteur d'image (modale) ---------- */
    function buildPickerItem(img) {
        return el("button", {
            className: "picker-item", type: "button", role: "option", tabindex: "-1",
            "aria-selected": "false", title: img.name,
            "aria-label": img.name + ", classe " + img.class,
            dataset: { name: img.name, cls: img.class }
        },
            el("div", { className: "tile tile-dark" },
                el("img", { src: safeSrc(img.url), alt: "", loading: "lazy", decoding: "async" })),
            el("span", { className: "picker-name", text: img.name }));
    }

    function ensurePicker() {
        if (state.picker.built) return;
        state.picker.built = true;
        buildChips(dom.pickerChips, (cls) => { state.picker.cls = cls; filterPicker(); });
        const frag = document.createDocumentFragment();
        state.images.forEach((img) => frag.append(buildPickerItem(img)));
        dom.pickerGrid.append(frag);
        pickerNav = createGridNav(dom.pickerGrid, ".picker-item", { roving: true });
    }

    function selectedPickerItem() {
        return dom.pickerGrid.querySelector('.picker-item[aria-selected="true"]');
    }

    function markPickerSelection() {
        const sel = state.selected && state.selected.name;
        dom.pickerGrid.querySelectorAll(".picker-item").forEach((item) => {
            const on = item.dataset.name === sel;
            item.setAttribute("aria-selected", String(on));
            const check = item.querySelector(".picker-check");
            if (on && !check) item.append(el("span", { className: "picker-check" }, icon("i-check")));
            if (!on && check) check.remove();
        });
    }

    function filterPicker() {
        const q = state.picker.query.trim().toLowerCase();
        const cls = state.picker.cls;
        let count = 0;
        dom.pickerGrid.querySelectorAll(".picker-item").forEach((item) => {
            const ok = (!cls || item.dataset.cls === cls) && (!q || item.dataset.name.toLowerCase().includes(q));
            item.hidden = !ok;
            if (ok) count++;
        });
        setHidden(dom.pickerEmpty, count > 0);
        setHidden(dom.pickerGrid, count === 0);
        const total = state.images.length;
        dom.pickerCount.textContent = count === total
            ? total + " " + plural(total, "image", "images")
            : count + " sur " + total + " " + plural(total, "image", "images");
        if (pickerNav) pickerNav.refresh(selectedPickerItem());
    }

    function openPicker() {
        if (!state.images.length) { toast("La base d’images n’est pas encore disponible.", "warning"); return; }
        state.picker.lastFocus = document.activeElement;
        ensurePicker();
        markPickerSelection();
        filterPicker();
        setHidden(dom.pickerModal, false);
        state.picker.open = true;
        setModalOpen(true);
        const selected = selectedPickerItem();
        pickerNav.refresh(selected);
        if (selected && !selected.hidden) selected.scrollIntoView({ block: "center" });
        const fine = window.matchMedia && window.matchMedia("(pointer: fine)").matches;
        if (fine) dom.pickerSearch.focus();
        else {
            const target = selected && !selected.hidden ? selected : pickerNav.visible()[0];
            (target || dom.pickerClose).focus();
        }
    }

    function closePicker() {
        if (!state.picker.open) return;
        state.picker.open = false;
        setHidden(dom.pickerModal, true);
        setModalOpen(false);
        const back = state.picker.lastFocus;
        (back && document.contains(back) ? back : dom.openPicker).focus();
    }

    function choosePickerImage(img) {
        state.selected = img;
        updateSelectedCard();
        setSource("database");
        closePicker();
        runSearch();
        scrollToQuery();
    }

    function handlePickerKey(e) {
        if (e.key === "Escape") { e.preventDefault(); closePicker(); return; }
        if (e.key === "Tab") { trapFocus(e, dom.pickerModal.querySelector(".modal")); return; }
        if (e.key === "ArrowDown" && e.target === dom.pickerSearch) {
            const items = pickerNav.visible();
            if (!items.length) return;
            e.preventDefault();
            const sel = selectedPickerItem();
            (sel && items.includes(sel) ? sel : items[0]).focus();
        }
    }

    /* ---------- 14. Recherche ---------- */
    function cancelSearch() {
        clearTimeout(state.debounce);
        if (state.controller) state.controller.abort();
        state.controller = null;
        state.seq++;
        setSearching(false);
    }

    function setSearching(on) {
        state.searching = on;
        dom.searchBtn.setAttribute("aria-busy", String(on));
        setHidden(dom.searchSpinner, !on);
        setHidden(dom.searchIcon, on);
        dom.searchBtnText.textContent = on ? "Recherche…" : "Rechercher";
    }

    function scheduleSearch() {
        if (!state.lastQuery) return;
        clearTimeout(state.debounce);
        state.debounce = setTimeout(() => runSearch(state.lastQuery), DEBOUNCE_MS);
    }

    async function runSearch(query) {
        const q = query || currentQuery();
        if (!q) {
            toast(state.source === "upload" ? "Téléversez d’abord une image." : "Choisissez d’abord une image.", "warning");
            return;
        }
        clearTimeout(state.debounce);
        if (state.controller) state.controller.abort();
        const controller = new AbortController();
        state.controller = controller;
        const seq = ++state.seq;
        const isNew = !sameQuery(state.lastQuery, q);
        state.lastQuery = q;
        setSearching(true);
        showLoadingView(q, isNew);

        const fd = new FormData();
        if (q.type === "database") fd.append("name", q.name);
        else {
            fd.append("file", q.file, q.file.name);
            if (state.upload && state.upload.cls) fd.append("class", state.upload.cls);
        }
        fd.append("vector", state.vector);
        fd.append("distance", state.distance);
        fd.append("k", String(state.k));

        const res = await api("/api/search", { method: "POST", body: fd, signal: controller.signal });
        if (seq !== state.seq) return;           // une recherche plus récente a pris le relais
        state.controller = null;
        setSearching(false);
        if (!res.ok) { restoreAfterFailure(); return; }
        renderResponse(res.data, q);
    }

    function restoreAfterFailure() {
        if (state.response && state.responseQuery) {
            renderResponse(state.response, state.responseQuery);
        } else {
            state.lastQuery = null;
            resetResultsView();
        }
    }

    function resetResultsView() {
        setHidden(dom.queryCard, true);
        setHidden(dom.kpiStrip, true);
        setHidden(dom.metricsBanner, true);
        setHidden(dom.resultsSection, true);
        dom.resultsGrid.replaceChildren();
        setHidden(dom.searchEmpty, false);
    }

    /* ---------- 15. Rendu de la recherche ---------- */
    function setPipelineLoading(on) {
        [dom.pipeMask, dom.pipeContour, dom.pipeSkeleton].forEach((img) => {
            setHidden(img, on);
            img.parentElement.classList.toggle("skeleton", on);
        });
    }

    function setPreviewImg(img, src) {
        const safe = safeSrc(src);
        if (safe) { img.src = safe; setHidden(img, false); }
        else { img.removeAttribute("src"); setHidden(img, true); }
        img.parentElement.classList.remove("skeleton");
    }

    function fillQueryHeader(q) {
        const name = q.type === "database" ? q.name : q.label;
        dom.qcName.textContent = name;
        dom.qcName.title = name;
        setChip(dom.qcClass, q.type === "database" ? q.cls : null);
        dom.qcSource.textContent = q.type === "database" ? "Base de données" : "Téléversée";
        setHidden(dom.qcInferred, true);
        const src = safeSrc(q.type === "database" ? q.url : q.objectUrl);
        if (src) dom.pipeOriginal.src = src;
        dom.pipeOriginal.alt = "Image originale : " + name;
    }

    function renderResultSkeletons(n) {
        dom.resultsGrid.replaceChildren();
        dom.resultsGrid.setAttribute("aria-busy", "true");
        const frag = document.createDocumentFragment();
        for (let i = 0; i < n; i++) frag.append(el("div", { className: "skeleton sk-result", "aria-hidden": "true" }));
        dom.resultsGrid.append(frag);
    }

    function showLoadingView(q, isNew) {
        setHidden(dom.searchEmpty, true);
        setHidden(dom.queryCard, false);
        setHidden(dom.resultsSection, false);
        setHidden(dom.kpiStrip, true);
        setHidden(dom.metricsBanner, true);
        setHidden(dom.noResults, true);
        dom.downloadCsv.disabled = true;
        dom.resultsMeta.textContent = "Recherche en cours…";
        if (isNew) {
            fillQueryHeader(q);
            setPipelineLoading(true);
        }
        renderResultSkeletons(state.k);
    }

    function animatePct(node, value) {
        node.style.setProperty("--pct", "0");
        void node.getBoundingClientRect();
        requestAnimationFrame(() => node.style.setProperty("--pct", String(clamp01(value))));
    }

    function renderMetrics(metrics, results, settings) {
        const has = !!metrics;
        setHidden(dom.kpiStrip, !has);
        setHidden(dom.metricsBanner, has);
        if (!has) return;
        const k = settings && settings.k ? settings.k : results.length;
        dom.kpiPrecisionLabel.textContent = "Précision@" + k;
        dom.kpiPrecisionVal.textContent = fmtPct(metrics.precision_at_k);
        dom.kpiApVal.textContent = fmtPct(metrics.average_precision);
        const relevant = results.filter((r) => r.relevant === true).length;
        dom.kpiRelVal.textContent = relevant + " / " + results.length;
        animatePct(dom.kpiPrecisionRing, metrics.precision_at_k);
        animatePct(dom.kpiApBar, metrics.average_precision);
        animatePct(dom.kpiRelBar, results.length ? relevant / results.length : 0);
    }

    function buildResultCard(r, index, maxDist) {
        const rel = r.relevant === true ? "true" : r.relevant === false ? "false" : "null";
        const relText = rel === "true" ? "pertinent" : rel === "false" ? "non pertinent" : "";
        const card = el("article", {
            className: "result-card rel-" + rel, role: "listitem", tabindex: "0",
            dataset: { index: String(index) },
            "aria-label": "Rang " + r.rank + " : " + r.name + ", classe " + (r.class || "inconnue") +
                ", distance " + fmtN(r.distance, 4) + (relText ? ", " + relText : "") +
                ". Entrée pour utiliser comme requête."
        });
        card.style.setProperty("--i", String(Math.min(index, 20)));

        const media = el("div", { className: "result-media tile tile-dark" },
            el("img", { src: safeSrc(r.url), alt: "", loading: "lazy", decoding: "async" }),
            el("span", { className: "rank-badge", text: "#" + r.rank }));
        if (rel !== "null") {
            media.append(el("span", {
                className: "rel-icon rel-" + rel, role: "img",
                "aria-label": rel === "true" ? "Pertinent" : "Non pertinent"
            }, icon(rel === "true" ? "i-check" : "i-x")));
        }
        media.append(el("button", {
            className: "zoom-btn", type: "button", title: "Agrandir", "aria-label": "Agrandir " + r.name
        }, icon("i-zoom")));

        const chip = el("span", { className: "chip", text: r.class || "—" });
        if (r.class) applyHue(chip, r.class);

        const sim = maxDist > 0 ? 1 - r.distance / maxDist : 1;
        const fill = el("span", { className: "sim-fill" });
        fill.style.setProperty("--pct", "0");
        fill.dataset.target = String(clamp01(sim));

        card.append(media, el("div", { className: "result-body" },
            el("p", { className: "file-name", text: r.name, title: r.name }),
            chip,
            el("div", { className: "dist-row" },
                el("span", { className: "result-dist", text: "d = " + fmtN(r.distance, 4) }),
                el("div", { className: "sim-bar", title: "Similarité relative : " + fmtPct(sim), "aria-hidden": "true" }, fill))));
        return card;
    }

    function renderResults(results) {
        dom.resultsGrid.replaceChildren();
        dom.resultsGrid.setAttribute("aria-busy", "false");
        const maxDist = results.reduce((m, r) => Math.max(m, Number(r.distance) || 0), 0);
        const frag = document.createDocumentFragment();
        results.forEach((r, i) => frag.append(buildResultCard(r, i, maxDist)));
        dom.resultsGrid.append(frag);
        requestAnimationFrame(() => requestAnimationFrame(() => {
            dom.resultsGrid.querySelectorAll(".sim-fill").forEach((f) => f.style.setProperty("--pct", f.dataset.target));
        }));
    }

    function renderResponse(data, q) {
        state.response = data;
        state.responseQuery = q;
        state.lastQuery = q;
        flushRevoked(q.type === "upload" ? q.objectUrl : null);

        const results = Array.isArray(data.results) ? data.results : [];
        const settings = data.settings || {};
        const info = data.query || {};
        const name = info.name || (q.type === "upload" ? q.label : q.name);
        const cls = info.class || null;

        setHidden(dom.searchEmpty, true);
        setHidden(dom.queryCard, false);
        setHidden(dom.resultsSection, false);

        // Carte « pipeline »
        dom.qcName.textContent = name;
        dom.qcName.title = name;
        setChip(dom.qcClass, cls);
        dom.qcSource.textContent = q.type === "upload" ? "Téléversée" : "Base de données";
        setHidden(dom.qcInferred, !(q.type === "upload" && cls));
        const original = safeSrc(info.url) || safeSrc(q.type === "upload" ? q.objectUrl : q.url);
        if (original) dom.pipeOriginal.src = original;
        dom.pipeOriginal.alt = "Image originale : " + name;
        const preview = data.preview || {};
        setPipelineLoading(false);
        setPreviewImg(dom.pipeMask, preview.mask);
        setPreviewImg(dom.pipeContour, preview.contour);
        setPreviewImg(dom.pipeSkeleton, preview.skeleton);
        if (q.type === "upload") setChip(dom.uploadClass, cls);

        // Résumé annoncé aux lecteurs d'écran
        dom.resultsMeta.textContent = results.length + " " + plural(results.length, "résultat", "résultats") +
            " pour " + name + " · " + vecLabel(settings.vector || state.vector) + " · " + distLabel(settings.distance || state.distance);
        setHidden(dom.noResults, results.length > 0);
        dom.downloadCsv.disabled = !results.length;

        renderMetrics(data.metrics || null, results, settings);
        renderResults(results);
    }

    function scrollToQuery() {
        const target = dom.queryCard.hasAttribute("hidden") ? dom.panelSearch : dom.queryCard;
        target.scrollIntoView({ behavior: reduceMotion() ? "auto" : "smooth", block: "start" });
    }

    function useAsQuery(item) {
        if (!item) return;
        state.selected = state.imagesByName.get(item.name) || { name: item.name, class: item.class, url: item.url };
        updateSelectedCard();
        setSource("database");
        runSearch();
        scrollToQuery();
    }

    function resetAll() {
        cancelSearch();
        if (state.lightbox.open) closeLightbox(false);
        state.selected = null;
        if (state.upload) { state.revoke.push(state.upload.objectUrl); state.upload = null; }
        state.response = null;
        state.responseQuery = null;
        state.lastQuery = null;
        flushRevoked(null);
        const d = defaultParams();
        state.vector = d.vector;
        state.distance = d.distance;
        state.k = d.k;
        syncControls();
        setSource("database");
        updateSelectedCard();
        renderUploadCard();
        resetResultsView();
        updateSearchButton();
        toast("Recherche réinitialisée.", "info", 2500);
    }

    /* ---------- 16. Export CSV ---------- */
    // Réglages du fichier téléchargé : par défaut CSV « international » (virgule + point décimal),
    // lu directement par Excel configuré en anglais, Google Sheets, LibreOffice (réglages US) et pandas.
    // Pour un Excel configuré en FRANÇAIS (séparateur « ; », virgule décimale), mettre CSV_SEPARATOR = ";" et CSV_DECIMAL = ",".
    const CSV_SEPARATOR = ",";
    const CSV_DECIMAL = ".";

    // Construit le texte CSV de la dernière recherche (fonction pure : réponse API + options).
    function buildCsv(response, queryName, opts) {
        const sep = opts.sep, dec = opts.decimal, eol = opts.eol || "\n";
        const results = (response && response.results) || [];
        const settings = (response && response.settings) || {};
        const query = (response && response.query) || {};
        const text = (v) => {                       // texte : guillemets si besoin + neutralisation des formules Excel
            let s = v === null || v === undefined ? "" : String(v);
            if (/^[=+\-@\t\r]/.test(s)) s = "'" + s;
            return new RegExp('["\\n\\r' + sep + ']').test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
        };
        const num = (v, digits) => (Number.isFinite(v) ? v.toFixed(digits).replace(".", dec) : "");
        const header = ["requete", "classe_requete", "vecteur", "mesure_distance", "k", "rang", "image", "classe", "distance", "pertinent"];
        const rows = results.map((r) => [
            text(queryName), text(query.class || ""), text(settings.vector || ""), text(settings.distance || ""),
            String(settings.k !== undefined ? settings.k : results.length),
            String(r.rank), text(r.name), text(r.class), num(r.distance, 4),
            r.relevant === true ? "oui" : r.relevant === false ? "non" : ""
        ].join(sep));
        return [header.join(sep)].concat(rows).join(eol);
    }

    function currentQueryName() {
        const r = state.response && state.response.query;
        const q = state.responseQuery;
        return (r && r.name) || (q && (q.label || q.name)) || "requete";
    }

    function downloadCsv() {
        const results = state.response && state.response.results;
        if (!results || !results.length) { toast("Aucun résultat à télécharger.", "warning"); return; }
        const settings = state.response.settings || {};
        const base = currentQueryName().replace(/\.[A-Za-z0-9]{1,5}$/, "");
        const safe = (v) => String(v || "").replace(/[^A-Za-z0-9._-]+/g, "_");
        const filename = ["cbir", safe(base), safe(settings.vector), safe(settings.distance), "k" + results.length].join("_") + ".csv";
        // BOM UTF-8 + fins de ligne CRLF : accents corrects et ouverture propre dans Excel
        const content = "\uFEFF" + buildCsv(state.response, currentQueryName(), { sep: CSV_SEPARATOR, decimal: CSV_DECIMAL, eol: "\r\n" }) + "\r\n";
        try {
            const blob = new Blob([content], { type: "text/csv;charset=utf-8" });
            const url = URL.createObjectURL(blob);
            const a = el("a", { href: url, download: filename });
            a.style.display = "none";
            document.body.append(a);
            a.click();
            a.remove();
            setTimeout(() => URL.revokeObjectURL(url), 4000);
            toast("Fichier téléchargé : " + filename, "success");
        } catch (e) {
            toast("Impossible de générer le fichier CSV.", "error");
        }
    }

    /* ---------- 17. Lightbox ---------- */
    const currentResults = () => (state.response && Array.isArray(state.response.results) ? state.response.results : []);

    function renderLightbox() {
        const results = currentResults();
        const r = results[state.lightbox.index];
        if (!r) return;
        dom.lbImg.src = safeSrc(r.url);
        dom.lbImg.alt = r.name + ", classe " + (r.class || "inconnue");
        dom.lbName.textContent = r.name;
        setChip(dom.lbClass, r.class);
        dom.lbRank.textContent = "Rang " + r.rank + " sur " + results.length;
        dom.lbDist.textContent = "Distance " + fmtN(r.distance, 4);
        if (r.relevant === true || r.relevant === false) {
            const ok = r.relevant === true;
            dom.lbRel.className = "badge " + (ok ? "badge-success" : "badge-danger");
            dom.lbRel.replaceChildren(icon(ok ? "i-check" : "i-x"), ok ? "Pertinent" : "Non pertinent");
            setHidden(dom.lbRel, false);
        } else {
            setHidden(dom.lbRel, true);
        }
        const many = results.length > 1;
        dom.lbPrev.disabled = !many;
        dom.lbNext.disabled = !many;
    }

    function openLightbox(index, trigger) {
        if (!currentResults().length) return;
        state.lightbox = { open: true, index, lastFocus: trigger || document.activeElement };
        renderLightbox();
        setHidden(dom.lightbox, false);
        setModalOpen(true);
        dom.lbClose.focus();
    }

    function closeLightbox(restoreFocus) {
        if (!state.lightbox.open) return;
        state.lightbox.open = false;
        setHidden(dom.lightbox, true);
        setModalOpen(false);
        const back = state.lightbox.lastFocus;
        if (restoreFocus !== false && back && document.contains(back)) back.focus();
    }

    function stepLightbox(delta) {
        const n = currentResults().length;
        if (n < 2) return;
        state.lightbox.index = (state.lightbox.index + delta + n) % n;
        renderLightbox();
    }

    function handleLightboxKey(e) {
        if (e.key === "Escape") { e.preventDefault(); closeLightbox(); }
        else if (e.key === "ArrowLeft") { e.preventDefault(); stepLightbox(-1); }
        else if (e.key === "ArrowRight") { e.preventDefault(); stepLightbox(1); }
        else if (e.key === "Tab") trapFocus(e, dom.lightbox.querySelector(".lightbox"));
    }

    /* ---------- 18. Onglet « Base d'images » ---------- */
    function setBaseLoading(on) {
        if (!dom.baseSkeletonGrid.children.length) {
            for (let i = 0; i < 12; i++) dom.baseSkeletonGrid.append(el("div", { className: "skeleton sk-tile" }));
        }
        setHidden(dom.baseLoading, !on);
        dom.panelBase.setAttribute("aria-busy", String(on));
    }

    function buildBaseItem(img) {
        return el("button", {
            className: "base-item", type: "button", tabindex: "-1", title: img.name,
            "aria-label": img.name + ", classe " + img.class + ". Lancer une recherche avec cette image.",
            dataset: { name: img.name, cls: img.class }
        },
            el("div", { className: "tile tile-dark" },
                el("img", { src: safeSrc(img.url), alt: "", loading: "lazy", decoding: "async" })),
            el("span", { className: "base-item-name", text: img.name }));
    }

    function buildBase() {
        dom.baseSections.replaceChildren();
        if (!state.images.length) {
            dom.baseEmpty.querySelector("h2").textContent = "Base d’images indisponible";
            dom.baseEmpty.querySelector("p").textContent = "Impossible de charger la liste des images.";
            setHidden(dom.baseEmpty, false);
            return;
        }
        buildChips(dom.baseChips, (cls) => { state.base.cls = cls; filterBase(); });

        const groups = new Map();
        getClasses().forEach((c) => groups.set(c.name, []));
        state.images.forEach((img) => {
            if (!groups.has(img.class)) groups.set(img.class, []);
            groups.get(img.class).push(img);
        });
        const classInfo = new Map(getClasses().map((c) => [c.name, c.count]));

        groups.forEach((list, cls) => {
            if (!list.length) return;
            const count = classInfo.has(cls) ? classInfo.get(cls) : list.length;
            const dot = el("span", { className: "class-dot", "aria-hidden": "true" });
            applyHue(dot, cls);
            const head = el("div", { className: "base-section-head" },
                dot,
                el("h2", { text: cls }),
                el("span", { className: "base-count", text: count + " " + plural(count, "image", "images") }));
            if (count === 1) {
                head.append(el("span", { className: "base-note" }, icon("i-info"), "Une seule image : non utilisée comme requête d’évaluation"));
            }
            const grid = el("div", { className: "base-grid" });
            list.forEach((img) => grid.append(buildBaseItem(img)));
            dom.baseSections.append(el("section", { className: "base-section", dataset: { cls } }, head, grid));
        });

        baseNav = createGridNav(dom.baseSections, ".base-item", { roving: true });
        filterBase();
    }

    function filterBase() {
        const q = state.base.query.trim().toLowerCase();
        const cls = state.base.cls;
        let total = 0;
        dom.baseSections.querySelectorAll(".base-section").forEach((section) => {
            let visible = 0;
            section.querySelectorAll(".base-item").forEach((item) => {
                const ok = (!cls || item.dataset.cls === cls) && (!q || item.dataset.name.toLowerCase().includes(q));
                item.hidden = !ok;
                if (ok) visible++;
            });
            section.hidden = visible === 0;
            total += visible;
        });
        if (state.images.length) {
            dom.baseEmpty.querySelector("h2").textContent = "Aucune image trouvée";
            dom.baseEmpty.querySelector("p").textContent = "Modifiez la recherche ou le filtre de classe.";
            setHidden(dom.baseEmpty, total > 0);
        }
        if (baseNav) baseNav.refresh();
    }

    /* ---------- 19. Onglet « Comparaison » ---------- */
    function setEvalView(status, message) {
        setHidden(dom.evalLoading, status !== "loading");
        setHidden(dom.evalEmpty, status !== "error");
        setHidden(dom.evalContent, status !== "ready");
        dom.panelCompare.setAttribute("aria-busy", String(status === "loading"));
        if (status === "error") dom.evalErrorMsg.textContent = message || "Évaluation indisponible.";
    }

    async function loadEvaluation(force) {
        const ev = state.eval;
        if (ev.status === "loading") return;
        if (ev.status === "ready" && !force) { ensureCharts(); return; }
        if (ev.status === "error" && !force) return;
        ev.status = "loading";
        setEvalView("loading");
        const res = await api("/api/evaluate");
        if (!res.ok || !res.data || !Array.isArray(res.data.table) || !res.data.table.length) {
            ev.status = "error";
            setEvalView("error", res.ok ? "Aucune donnée d’évaluation disponible." : res.error);
            return;
        }
        ev.data = res.data;
        ev.rows = res.data.table;
        ev.status = "ready";
        setEvalView("ready");
        renderEvaluation();
    }

    function bestRow(rows) {
        return rows.reduce((b, r) => (!b || r.mAP > b.mAP ? r : b), null);
    }

    function renderEvaluation() {
        const ev = state.eval;
        const metaVectors = state.meta && state.meta.vectors;
        const metaDistances = state.meta && state.meta.distances;
        ev.vectors = ordered(metaVectors, unique(ev.rows.map((r) => r.vector)));
        ev.distances = ordered(metaDistances, unique(ev.rows.map((r) => r.distance)));
        renderInsights();
        renderTable(true);
        updateSortHeaders();
        renderProtocolNote();
        setupApSelector();
        const hasPerClass = !!(ev.data.per_class && Object.keys(ev.data.per_class).length);
        const hasWeighting = !!(ev.data.weighting && Object.keys(ev.data.weighting).length);
        setHidden(dom.chartApCard, !hasPerClass);
        setHidden(dom.chartWeightCard, !hasWeighting);
        state.chartsDirty = true;
        ensureCharts();
    }

    function renderInsights() {
        const rows = state.eval.rows;
        const best = bestRow(rows);
        dom.insightBestValue.textContent = best ? vecLabel(best.vector) + " · " + distLabel(best.distance) : "—";
        dom.insightBestSub.textContent = best ? "mAP = " + fmtN(best.mAP, 3) : "";

        const averages = state.eval.vectors
            .map((v) => {
                const rs = rows.filter((r) => r.vector === v);
                return { v, avg: mean(rs.map((r) => r.mAP)), n: rs.length };
            })
            .filter((x) => x.n && Number.isFinite(x.avg));
        const bestVec = averages.reduce((b, x) => (!b || x.avg > b.avg ? x : b), null);
        dom.insightVectorValue.textContent = bestVec ? vecLabel(bestVec.v) : "—";
        dom.insightVectorSub.textContent = bestVec
            ? "mAP moyenne " + fmtN(bestVec.avg, 3) + " sur " + bestVec.n + " " + plural(bestVec.n, "distance", "distances")
            : "";

        const concat = bestRow(rows.filter((r) => r.vector === "concat"));
        const forme = bestRow(rows.filter((r) => r.vector === "forme"));
        if (concat && forme) {
            const diff = concat.mAP - forme.mAP;
            const eps = 1e-9;
            const sign = diff > eps ? "+" : diff < -eps ? "\u2212" : "";
            const kind = diff > eps ? "positive" : diff < -eps ? "negative" : "neutral";
            dom.insightGainValue.className = "insight-value " + kind;
            dom.insightGainValue.textContent = sign + fmtN(Math.abs(diff) * 100, 1) + " pts";
            dom.insightGainSub.textContent = vecLabel("concat") + " " + fmtN(concat.mAP, 3) + " (" + distLabel(concat.distance) +
                ") contre " + vecLabel("forme") + " " + fmtN(forme.mAP, 3) + " (" + distLabel(forme.distance) + ")";
        } else {
            dom.insightGainValue.className = "insight-value neutral";
            dom.insightGainValue.textContent = "—";
            dom.insightGainSub.textContent = "Données insuffisantes pour comparer.";
        }
    }

    function sortedRows() {
        const { key, dir } = state.eval.sort;
        const m = dir === "asc" ? 1 : -1;
        const textual = key === "vector" || key === "distance";
        return state.eval.rows.slice().sort((a, b) => {
            let cmp;
            if (textual) {
                const la = key === "vector" ? vecLabel(a[key]) : distLabel(a[key]);
                const lb = key === "vector" ? vecLabel(b[key]) : distLabel(b[key]);
                cmp = la.localeCompare(lb, "fr");
            } else {
                cmp = (Number(a[key]) || 0) - (Number(b[key]) || 0);
            }
            return cmp !== 0 ? m * cmp : (b.mAP || 0) - (a.mAP || 0);
        });
    }

    function renderTable(animate) {
        const rows = sortedRows();
        const best = {};
        METRIC_KEYS.forEach((k) => {
            const values = rows.map((r) => Number(r[k])).filter(Number.isFinite);
            best[k] = values.length ? Math.max(...values) : NaN;
        });
        dom.evalBody.replaceChildren();
        rows.forEach((r) => {
            const tr = el("tr");
            tr.append(el("th", { scope: "row", className: "vec-name", text: vecLabel(r.vector) }));
            tr.append(el("td", { text: distLabel(r.distance) }));
            METRIC_KEYS.forEach((k) => {
                const v = Number(r[k]);
                const finite = Number.isFinite(v);
                const isBest = finite && Math.abs(v - best[k]) < 1e-9;
                const td = el("td", { className: "num" + (isBest ? " best" : "") });
                if (finite) {
                    const bar = el("span", { className: "cell-bar", dataset: { target: String(clamp01(v)) } });
                    bar.style.setProperty("--pct", animate ? "0" : String(clamp01(v)));
                    td.append(bar, el("span", { className: "cell-val" },
                        fmtN(v, 3),
                        isBest ? el("span", { className: "best-badge", title: "Meilleure valeur de la colonne" }, icon("i-check"), "max") : null));
                } else {
                    td.append(el("span", { className: "cell-val", text: "—" }));
                }
                tr.append(td);
            });
            dom.evalBody.append(tr);
        });
        if (animate) {
            requestAnimationFrame(() => requestAnimationFrame(() => {
                dom.evalBody.querySelectorAll(".cell-bar").forEach((b) => b.style.setProperty("--pct", b.dataset.target));
            }));
        }
    }

    function updateSortHeaders() {
        const { key, dir } = state.eval.sort;
        dom.evalThead.querySelectorAll("th").forEach((th) => {
            const btn = th.querySelector(".th-btn");
            if (!btn) return;
            th.setAttribute("aria-sort", btn.dataset.key === key ? (dir === "asc" ? "ascending" : "descending") : "none");
        });
    }

    function onSortClick(e) {
        const btn = e.target.closest(".th-btn");
        if (!btn) return;
        const key = btn.dataset.key;
        const sort = state.eval.sort;
        if (sort.key === key) {
            sort.dir = sort.dir === "asc" ? "desc" : "asc";
        } else {
            sort.key = key;
            sort.dir = key === "vector" || key === "distance" ? "asc" : "desc";
        }
        updateSortHeaders();
        renderTable(false);
    }

    function renderProtocolNote() {
        const singles = getClasses().filter((c) => c.count === 1);
        const queries = nImages() - singles.reduce((s, c) => s + c.count, 0);
        let text = "Protocole : leave-one-out, " + queries + " " + plural(queries, "requête", "requêtes") + ".";
        if (singles.length) {
            text += " " + (singles.length > 1 ? "Les classes" : "La classe") + " « " + singles.map((c) => capitalize(c.name)).join(", ") +
                " » " + (singles.length > 1 ? "ne comptent" : "ne compte") + " qu’une seule image et " +
                (singles.length > 1 ? "ne peuvent" : "ne peut") + " pas servir de requête.";
        }
        dom.protocolNote.textContent = text;
    }

    function setupApSelector() {
        const perClass = state.eval.data.per_class || {};
        const keys = ordered(state.eval.distances, Object.keys(perClass));
        dom.apDistanceSeg.replaceChildren();
        if (!keys.length) return;
        if (!keys.includes(state.eval.apDistance)) {
            const best = bestRow(state.eval.rows);
            state.eval.apDistance = best && keys.includes(best.distance) ? best.distance : keys[0];
        }
        keys.forEach((d) => {
            const input = el("input", { type: "radio", name: "ap-distance", value: d });
            input.checked = d === state.eval.apDistance;
            dom.apDistanceSeg.append(el("label", { className: "seg-item" }, input, el("span", { text: distLabel(d) })));
        });
    }

    /* ---------- 20. Graphiques (Chart.js, thème dynamique) ---------- */
    function cssVar(name) {
        return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    }

    function chartTheme() {
        return {
            colors: ["--chart-1", "--chart-2", "--chart-3", "--chart-4"].map(cssVar),
            grid: cssVar("--chart-grid"),
            text: cssVar("--chart-text"),
            strong: cssVar("--text"),
            surface: cssVar("--surface-2"),
            border: cssVar("--border-strong"),
            font: getComputedStyle(document.body).fontFamily
        };
    }

    function chartOptions(t) {
        const font = { family: t.font, size: 12 };
        return {
            responsive: true,
            maintainAspectRatio: false,
            animation: reduceMotion() ? false : { duration: 700, easing: "easeOutQuart" },
            interaction: { mode: "index", intersect: false },
            plugins: {
                legend: {
                    position: "top", align: "end",
                    labels: { color: t.text, usePointStyle: true, boxWidth: 10, boxHeight: 10, padding: 16, font }
                },
                tooltip: {
                    backgroundColor: t.surface, titleColor: t.strong, bodyColor: t.strong,
                    borderColor: t.border, borderWidth: 1, padding: 10, cornerRadius: 10, boxPadding: 4,
                    usePointStyle: true,
                    titleFont: { family: t.font, weight: "600" }, bodyFont: { family: t.font },
                    callbacks: { label: (ctx) => " " + ctx.dataset.label + " : " + fmtN(ctx.parsed.y, 3) }
                }
            },
            scales: {
                x: { grid: { display: false }, border: { color: t.grid }, ticks: { color: t.text, font } },
                y: {
                    min: 0, max: 1,
                    grid: { color: t.grid }, border: { display: false },
                    ticks: { color: t.text, font, callback: (v) => fmtN(Number(v), 1) }
                }
            }
        };
    }

    function destroyCharts() {
        Object.values(state.charts).forEach((c) => c.destroy());
        state.charts = {};
    }

    function ensureCharts() {
        if (state.eval.status !== "ready" || state.tab !== "compare" || !state.chartsDirty) return;
        if (typeof Chart === "undefined") {
            if (!state.chartWarned) {
                state.chartWarned = true;
                toast("Chart.js n’a pas pu être chargé : les graphiques sont indisponibles.", "warning");
            }
            return;
        }
        state.chartsDirty = false;
        destroyCharts();
        renderMapChart();
        renderApChart();
        renderWeightChart();
    }

    function renderMapChart() {
        const t = chartTheme();
        const { rows, vectors, distances } = state.eval;
        const datasets = distances.map((d, i) => ({
            label: distLabel(d),
            data: vectors.map((v) => {
                const r = rows.find((x) => x.vector === v && x.distance === d);
                return r ? r.mAP : null;
            }),
            backgroundColor: t.colors[i % t.colors.length],
            borderRadius: 6, borderSkipped: false, maxBarThickness: 44
        }));
        state.charts.map = new Chart(dom.chartMap, {
            type: "bar",
            data: { labels: vectors.map(vecLabel), datasets },
            options: chartOptions(t)
        });
    }

    function renderApChart() {
        if (typeof Chart === "undefined" || !dom.chartAp) return;
        if (state.charts.ap) { state.charts.ap.destroy(); delete state.charts.ap; }
        const perClass = (state.eval.data && state.eval.data.per_class) || {};
        const byVec = perClass[state.eval.apDistance];
        if (!byVec) return;
        const t = chartTheme();
        const vectors = state.eval.vectors.filter((v) => byVec[v]);
        const present = unique([].concat(...vectors.map((v) => Object.keys(byVec[v]))));
        const classNames = ordered(getClasses().map((c) => c.name), present);
        const datasets = vectors.map((v, i) => ({
            label: vecLabel(v),
            data: classNames.map((c) => (Number.isFinite(byVec[v][c]) ? byVec[v][c] : null)),
            backgroundColor: t.colors[i % t.colors.length],
            borderRadius: 4, borderSkipped: false, maxBarThickness: 26
        }));
        state.charts.ap = new Chart(dom.chartAp, {
            type: "bar",
            data: { labels: classNames.map(capitalize), datasets },
            options: chartOptions(t)
        });
    }

    function renderWeightChart() {
        const w = (state.eval.data && state.eval.data.weighting) || {};
        const alphas = Object.keys(w).sort((a, b) => parseFloat(a) - parseFloat(b));
        if (!alphas.length) return;
        const t = chartTheme();
        const labels = alphas.map((a) => String(parseFloat(a)).replace(".", ","));
        const make = (label, key, color, pointStyle) => ({
            label,
            data: alphas.map((a) => (w[a] && Number.isFinite(w[a][key]) ? w[a][key] : null)),
            borderColor: color, backgroundColor: color,
            borderWidth: 2.5, tension: 0.3, pointStyle, pointRadius: 5, pointHoverRadius: 7
        });
        const options = chartOptions(t);
        delete options.scales.y.min;
        options.scales.y.grace = "5%";
        options.scales.x.title = { display: true, text: "α (poids du squelette)", color: t.text, font: { family: t.font, size: 12 } };
        options.plugins.tooltip.callbacks.title = (items) => "α = " + items[0].label;
        state.charts.weight = new Chart(dom.chartWeight, {
            type: "line",
            data: { labels, datasets: [make("mAP", "mAP", t.colors[0], "circle"), make("P@10", "P@10", t.colors[1], "rectRot")] },
            options
        });
    }

    /* ---------- 21. Liaison des événements ---------- */
    function bindEvents() {
        // Onglets
        dom.tabs.forEach((btn) => btn.addEventListener("click", () => setTab(btn.dataset.tab)));
        dom.tablist.addEventListener("keydown", onTabKeydown);

        // Source de la requête
        dom.sourceRadios.forEach((r) => r.addEventListener("change", () => { if (r.checked) setSource(r.value); }));
        dom.openPicker.addEventListener("click", openPicker);
        dom.emptyPickBtn.addEventListener("click", () => {
            if (state.source === "upload") dom.fileInput.click();
            else openPicker();
        });
        bindUpload();

        // Sélecteur modal
        dom.pickerClose.addEventListener("click", closePicker);
        bindBackdropClose(dom.pickerModal, closePicker);
        dom.pickerSearch.addEventListener("input", () => { state.picker.query = dom.pickerSearch.value; filterPicker(); });
        dom.pickerGrid.addEventListener("click", (e) => {
            const item = e.target.closest(".picker-item");
            if (item) choosePickerImage(state.imagesByName.get(item.dataset.name));
        });

        // Paramètres (la recherche ne se relance que sur clic du bouton « Rechercher »)
        dom.vectorCards.addEventListener("change", (e) => {
            if (e.target.name === "vector") { state.vector = e.target.value; }
        });
        dom.distanceSeg.addEventListener("change", (e) => {
            if (e.target.name === "distance") { state.distance = e.target.value; }
        });
        dom.kSlider.addEventListener("input", () => {
            state.k = Number(dom.kSlider.value);
            updateKDisplay();
        });
        dom.searchBtn.addEventListener("click", () => runSearch());
        dom.resetBtn.addEventListener("click", resetAll);

        // Résultats
        dom.resultsGrid.addEventListener("click", (e) => {
            const card = e.target.closest(".result-card");
            if (!card) return;
            const index = Number(card.dataset.index);
            const zoom = e.target.closest(".zoom-btn");
            if (zoom) { openLightbox(index, zoom); return; }
            useAsQuery(currentResults()[index]);
        });
        dom.resultsGrid.addEventListener("keydown", (e) => {
            const card = e.target.closest(".result-card");
            if (!card || e.target !== card) return;
            if (e.key === "Enter" || e.key === " ") {
                e.preventDefault();
                useAsQuery(currentResults()[Number(card.dataset.index)]);
            }
        });
        resultsNav = createGridNav(dom.resultsGrid, ".result-card", { roving: false });
        dom.downloadCsv.addEventListener("click", downloadCsv);

        // Lightbox
        dom.lbClose.addEventListener("click", () => closeLightbox());
        dom.lbPrev.addEventListener("click", () => stepLightbox(-1));
        dom.lbNext.addEventListener("click", () => stepLightbox(1));
        dom.lbUse.addEventListener("click", () => {
            const r = currentResults()[state.lightbox.index];
            closeLightbox(false);
            useAsQuery(r);
        });
        bindBackdropClose(dom.lightbox, () => closeLightbox());

        // Comparaison
        dom.evalRetry.addEventListener("click", () => loadEvaluation(true));
        dom.evalThead.addEventListener("click", onSortClick);
        dom.apDistanceSeg.addEventListener("change", (e) => {
            if (e.target.name === "ap-distance") {
                state.eval.apDistance = e.target.value;
                renderApChart();
            }
        });

        // Base d'images
        dom.baseSearch.addEventListener("input", () => { state.base.query = dom.baseSearch.value; filterBase(); });
        dom.baseSections.addEventListener("click", (e) => {
            const item = e.target.closest(".base-item");
            if (!item) return;
            const img = state.imagesByName.get(item.dataset.name);
            if (!img) return;
            setTab("search");
            useAsQuery(img);
        });

        // Clavier global (modales)
        document.addEventListener("keydown", (e) => {
            if (state.lightbox.open) handleLightboxKey(e);
            else if (state.picker.open) handlePickerKey(e);
        });
    }

    /* ---------- 22. Collecte des éléments du DOM ---------- */
    function collectDom() {
        const ids = {
            themeToggle: "theme-toggle",
            panelSearch: "panel-search", panelCompare: "panel-compare", panelBase: "panel-base",
            dbPicker: "db-picker", selThumb: "sel-thumb", selPlaceholder: "sel-placeholder",
            selName: "sel-name", selClass: "sel-class", openPicker: "open-picker", openPickerLabel: "open-picker-label",
            uploadPicker: "upload-picker", dropZone: "drop-zone", fileInput: "file-input",
            uploadCard: "upload-card", uploadThumb: "upload-thumb", uploadName: "upload-name",
            uploadSize: "upload-size", uploadClass: "upload-class", uploadRemove: "upload-remove",
            uploadClassField: "upload-class-field", uploadClassSelect: "upload-class-select",
            vectorCards: "vector-cards", distanceSeg: "distance-seg",
            kSlider: "k-slider", kValue: "k-value", kMaxLabel: "k-max-label",
            searchBtn: "search-btn", resetBtn: "reset-btn",
            searchEmpty: "search-empty", emptyPickBtn: "empty-pick-btn",
            queryCard: "query-card", qcName: "qc-name", qcClass: "qc-class", qcSource: "qc-source", qcInferred: "qc-inferred",
            pipeOriginal: "pipe-original", pipeMask: "pipe-mask", pipeContour: "pipe-contour", pipeSkeleton: "pipe-skeleton",
            kpiStrip: "kpi-strip", kpiPrecisionRing: "kpi-precision-ring", kpiPrecisionLabel: "kpi-precision-label",
            kpiPrecisionVal: "kpi-precision-val", kpiApVal: "kpi-ap-val", kpiApBar: "kpi-ap-bar",
            kpiRelVal: "kpi-rel-val", kpiRelBar: "kpi-rel-bar", metricsBanner: "metrics-banner",
            resultsSection: "results-section", resultsMeta: "results-meta", downloadCsv: "download-csv",
            resultsGrid: "results-grid", noResults: "no-results",
            evalLoading: "eval-loading", evalEmpty: "eval-empty", evalErrorMsg: "eval-error-msg",
            evalRetry: "eval-retry", evalContent: "eval-content",
            insightBestValue: "insight-best-value", insightBestSub: "insight-best-sub",
            insightVectorValue: "insight-vector-value", insightVectorSub: "insight-vector-sub",
            insightGainValue: "insight-gain-value", insightGainSub: "insight-gain-sub",
            evalTable: "eval-table", evalBody: "eval-body", protocolNote: "protocol-note",
            chartMap: "chart-map", chartAp: "chart-ap", chartWeight: "chart-weight", apDistanceSeg: "ap-distance-seg",
            statImages: "stat-images", statClasses: "stat-classes", baseSearch: "base-search", baseChips: "base-chips",
            baseLoading: "base-loading", baseSkeletonGrid: "base-skeleton-grid", baseSections: "base-sections", baseEmpty: "base-empty",
            pickerModal: "picker-modal", pickerClose: "picker-close", pickerSearch: "picker-search",
            pickerChips: "picker-chips", pickerGrid: "picker-grid", pickerEmpty: "picker-empty", pickerCount: "picker-count",
            lightbox: "lightbox", lbClose: "lb-close", lbPrev: "lb-prev", lbNext: "lb-next", lbImg: "lb-img",
            lbName: "lb-name", lbClass: "lb-class", lbRank: "lb-rank", lbDist: "lb-dist", lbRel: "lb-rel", lbUse: "lb-use",
            toastContainer: "toast-container"
        };
        Object.keys(ids).forEach((key) => { dom[key] = document.getElementById(ids[key]); });
        dom.tabs = Array.from(document.querySelectorAll(".tab-btn"));
        dom.tablist = document.querySelector(".tabs");
        dom.sourceRadios = Array.from(document.querySelectorAll('input[name="query-source"]'));
        dom.searchIcon = dom.searchBtn.querySelector(".btn-icon");
        dom.searchSpinner = dom.searchBtn.querySelector(".spinner");
        dom.searchBtnText = dom.searchBtn.querySelector(".btn-text");
        dom.chartApCard = dom.chartAp.closest(".card");
        dom.chartWeightCard = dom.chartWeight.closest(".card");
        dom.evalThead = dom.evalTable.querySelector("thead");
    }

    /* ---------- 23. Initialisation ---------- */
    function init() {
        collectDom();
        initTheme();
        bindEvents();
        // Les cartes ne sont pas annoncées une à une : on annonce un résumé via #results-meta
        dom.resultsGrid.setAttribute("aria-live", "off");
        dom.queryCard.setAttribute("aria-live", "off");
        dom.resultsMeta.setAttribute("role", "status");
        dom.resultsMeta.setAttribute("aria-live", "polite");
        updateKDisplay();
        updateSearchButton();
        loadData();
    }

    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
    else init();
})();