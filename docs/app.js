import { markTrace, resetTrace, setTraceStatus } from "./trace.js";

const form = document.querySelector("form");
const input = form.querySelector("textarea");
const button = form.querySelector("button");
const alert = document.querySelector("[role=alert]");

let context;
let worker;
let playing;

function renderSpeech(text) {
    worker ??= new Worker(new URL("./vox-worker.js", import.meta.url), { type: "module" });
    return new Promise((resolve, reject) => {
        worker.onmessage = ({ data }) => {
            switch (data.type) {
                case "trace":
                    markTrace(data);
                    break;
                case "status":
                    setTraceStatus(data.status);
                    break;
                case "audio":
                    resolve(data);
                    break;
                case "error":
                    reject(new Error(data.error));
                    break;
            }
        };
        worker.onerror = () => {
            worker.terminate();
            worker = undefined;
            reject(new Error("Could not start the speech engine."));
        };
        worker.postMessage(text);
    });
}

input.addEventListener("keydown", (event) => {
    if (event.key !== "Enter" || event.shiftKey || event.isComposing) return;
    event.preventDefault();
    if (!event.repeat && !button.disabled) form.requestSubmit();
});

form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const text = input.value.trim();
    if (!text || button.disabled) return;

    alert.hidden = true;
    button.disabled = true;
    resetTrace(text);
    try {
        playing?.stop();
        playing = undefined;
        context ??= new AudioContext();
        await context.resume();

        const { samples, sampleRate } = await renderSpeech(text);
        const buffer = context.createBuffer(1, samples.length, sampleRate);
        buffer.copyToChannel(samples, 0);

        const source = context.createBufferSource();
        source.buffer = buffer;
        source.connect(context.destination);
        source.onended = () => {
            source.disconnect();
            if (playing === source) {
                playing = undefined;
                setTraceStatus("Done");
            }
        };
        source.start();
        playing = source;
        setTraceStatus("Playing");
    } catch (error) {
        setTraceStatus("Synthesis failed");
        alert.textContent = error.message;
        alert.hidden = false;
    } finally {
        button.disabled = false;
    }
});
