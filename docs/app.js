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
            if (data.error) {
                reject(new Error(data.error));
            } else {
                resolve(data);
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

form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const text = input.value.trim();
    if (!text || button.disabled) return;

    alert.hidden = true;
    button.disabled = true;
    try {
        context ??= new AudioContext();
        await context.resume();
        playing?.stop();

        const { samples, sampleRate } = await renderSpeech(text);
        const buffer = context.createBuffer(1, samples.length, sampleRate);
        buffer.copyToChannel(samples, 0);

        const source = context.createBufferSource();
        source.buffer = buffer;
        source.connect(context.destination);
        source.onended = () => {
            source.disconnect();
            if (playing === source) playing = undefined;
        };
        source.start();
        playing = source;
    } catch (error) {
        alert.textContent = error.message;
        alert.hidden = false;
    } finally {
        button.disabled = false;
    }
});
