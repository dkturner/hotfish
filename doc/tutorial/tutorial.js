// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

const chapters = [...document.querySelectorAll(".chapter")];
const links = [...document.querySelectorAll("[data-step]")];
const progress = document.querySelector("#visited");
const progressText = document.querySelector("#progress-text");
const copyStatus = document.querySelector("#copy-status");
const storageKey = "hotfish-tutorial-visited";
let current;

function loadProgress() {
    try {
        const saved = JSON.parse(localStorage.getItem(storageKey) || "[]");
        return new Set(chapters.map(chapter => chapter.id).filter(id => Array.isArray(saved) && saved.includes(id)));
    } catch {
        return new Set();
    }
}

const visited = loadProgress();

function selectChapter(focusHeading = false) {
    let hash;
    try {
        hash = decodeURIComponent(location.hash.slice(1));
    } catch {
        hash = "";
    }
    const target = document.getElementById(hash);
    if (target?.id === "lesson" && current) return;
    const chapter = target?.closest(".chapter") ?? chapters[0];
    const changed = current !== chapter;
    current = chapter;
    for (const section of chapters) section.hidden = section !== chapter;
    loadChapterExamples(chapter);

    visited.add(chapter.id);
    try {
        localStorage.setItem(storageKey, JSON.stringify([...visited]));
    } catch {
        // The tutorial also works with local storage disabled.
    }

    for (const link of links) {
        if (link.dataset.step === chapter.id) link.setAttribute("aria-current", "page");
        else link.removeAttribute("aria-current");
        link.classList.toggle("visited", visited.has(link.dataset.step));
    }
    progress.value = visited.size;
    progressText.textContent = visited.size + " of " + chapters.length + " chapters visited";
    const heading = chapter.querySelector("h1");
    document.title = heading.textContent.replace(/\s+/g, " ").trim() + " · Hotfish Python tutorial";

    if (target && target !== chapter && chapter.contains(target)) {
        target.scrollIntoView();
    } else if (changed) {
        if (focusHeading) heading.focus({preventScroll: true});
        window.scrollTo(0, 0);
    }
}

async function copyCode(button) {
    const code = document.getElementById(button.dataset.copy);
    try {
        await navigator.clipboard.writeText(code.textContent);
    } catch {
        const field = document.createElement("textarea");
        field.className = "clipboard";
        field.setAttribute("aria-label", "Code to copy");
        field.value = code.textContent;
        document.body.append(field);
        field.select();
        let copied = false;
        try {
            copied = document.execCommand("copy");
        } catch {
            // Select the code below if the browser blocks copying.
        } finally {
            field.remove();
            button.focus({preventScroll: true});
        }
        if (!copied) {
            const range = document.createRange();
            range.selectNodeContents(code);
            const selection = window.getSelection();
            selection.removeAllRanges();
            selection.addRange(range);
            copyStatus.textContent = "Code selected. Use your keyboard to copy it.";
            return;
        }
    }
    button.textContent = "Copied";
    copyStatus.textContent = "Code copied.";
    window.setTimeout(() => { button.textContent = "Copy"; }, 1500);
}

const sources = new Map();

function loadSource(path) {
    if (!sources.has(path)) {
        sources.set(path, fetch(path).then(response => {
            if (!response.ok) throw new Error(`Unable to load ${path}`);
            return response.text();
        }));
    }
    return sources.get(path);
}

function excerpt(source, start, end) {
    const lines = source.trimEnd().split(/\r?\n/);
    const first = lines.findIndex(line => line.trim() === start);
    const last = end === undefined
        ? lines.length - 1
        : lines.findIndex((line, index) => index >= first && line.trim() === end);
    if (first < 0 || last < first) throw new Error("Example excerpt was not found");

    const indent = lines[first].match(/^\s*/)[0];
    return lines.slice(first, last + 1)
        .map(line => line.startsWith(indent) ? line.slice(indent.length) : line)
        .join("\n");
}

async function loadExample(code, button) {
    try {
        const source = await loadSource(code.dataset.source);
        code.textContent = code.dataset.start
            ? excerpt(source, code.dataset.start, code.dataset.end)
            : source.trimEnd();
    } catch {
        code.textContent = "Could not load this code block. Reload the lesson to try again.";
        return;
    }
    button.hidden = false;
    window.Prism?.highlightElement(code);
}

const loadedChapters = new Set();

function loadChapterExamples(chapter) {
    if (loadedChapters.has(chapter)) return;
    loadedChapters.add(chapter);
    for (const button of chapter.querySelectorAll("[data-copy]")) {
        const code = document.getElementById(button.dataset.copy);
        if (code.dataset.source) {
            loadExample(code, button);
        } else {
            button.hidden = false;
        }
        button.addEventListener("click", () => copyCode(button));
    }
}

progress.max = chapters.length;
document.querySelector("#progress").hidden = false;
window.addEventListener("hashchange", () => selectChapter(true));
window.addEventListener("load", () => {
    if (location.hash === "#" + current.id)
        requestAnimationFrame(() => window.scrollTo(0, 0));
});
selectChapter();
