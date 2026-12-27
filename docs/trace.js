const status = document.querySelector("#trace-status");
const body = document.querySelector("#trace-rows");
const scroll = document.querySelector(".trace-scroll");
const encoder = new TextEncoder();

// Matches VoxEngine::TraceStage and the columns in index.html.
const stages = [
    "Tokenizing text…",
    "Looking up pronunciations…",
    "Applying pronunciation rules…",
    "Searching the phone index…",
    "Checking recorded word spans…",
    "Reading PCM tracks…",
];
const pcmStage = stages.length - 1;
let rowsByByte = [];

export function setTraceStatus(message) {
    if (status.textContent !== message) status.textContent = message;
}

export function resetTrace(text) {
    setTraceStatus("Preparing synthesis…");
    const rows = document.createDocumentFragment();
    rowsByByte = [];
    let offset = 0;
    for (const character of text) {
        if (/[\p{L}\p{N}]/u.test(character)) {
            const row = document.createElement("tr");
            const letter = document.createElement("th");
            letter.scope = "row";
            letter.textContent = character;
            row.append(letter);

            const cells = stages.map(() => row.insertCell());
            rowsByByte[offset] = { cells, tracks: new Set() };
            rows.append(row);
        }
        offset += encoder.encode(character).length;
    }
    body.replaceChildren(rows);
    scroll.hidden = body.rows.length === 0;
    scroll.scrollTop = 0;
}

export function markTrace({ stage, start, end, detail }) {
    setTraceStatus(stages[stage]);
    for (let offset = start; offset < end; offset++) {
        const row = rowsByByte[offset];
        if (!row) continue;
        const cell = row.cells[stage];
        cell.classList.add("accessed");
        if (stage === pcmStage) {
            row.tracks.add(detail + 1);
            cell.textContent = [...row.tracks].join(", ");
        } else {
            cell.textContent = "✓";
        }
    }
}
