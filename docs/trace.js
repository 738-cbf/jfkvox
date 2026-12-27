const status = document.querySelector("#trace-status");
const scroll = document.querySelector(".trace-scroll");
const table = scroll.querySelector("table");
const headings = table.tHead.rows[0];
const stageRows = Array.from(table.tBodies[0].rows);
const encoder = new TextEncoder();

// Matches VoxEngine::TraceStage and the rows in index.html.
const stages = [
    "Tokenizing text…",
    "Looking up pronunciations…",
    "Applying pronunciation rules…",
    "Searching the phone index…",
    "Checking recorded word spans…",
    "Reading PCM tracks…",
];
const pcmStage = stages.length - 1;
let columnsByByte = [];

export function setTraceStatus(message) {
    if (status.textContent !== message) status.textContent = message;
}

export function resetTrace(text) {
    setTraceStatus("Preparing synthesis…");
    for (const row of [headings, ...stageRows]) {
        row.replaceChildren(row.cells[0]);
    }
    columnsByByte = [];
    let offset = 0;
    for (const character of text) {
        if (/[\p{L}\p{N}]/u.test(character)) {
            const letter = document.createElement("th");
            letter.scope = "col";
            letter.textContent = character;
            headings.append(letter);

            const cells = stageRows.map((row) => row.insertCell());
            columnsByByte[offset] = { cells, tracks: new Set() };
        }
        offset += encoder.encode(character).length;
    }
    scroll.hidden = headings.cells.length === 1;
    scroll.scrollLeft = 0;
}

export function markTrace({ stage, start, end, detail }) {
    setTraceStatus(stages[stage]);
    for (let offset = start; offset < end; offset++) {
        const column = columnsByByte[offset];
        if (!column) continue;
        const cell = column.cells[stage];
        cell.classList.add("accessed");
        if (stage === pcmStage) {
            column.tracks.add(detail + 1);
            cell.textContent = [...column.tracks].join(", ");
        } else {
            cell.textContent = "✓";
        }
    }
}
