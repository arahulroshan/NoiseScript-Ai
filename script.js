
"use strict";

// ========================================
// 1. GET HTML ELEMENTS
// ========================================

const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");

const clearBtn = document.getElementById("clearBtn");
const predictBtn = document.getElementById("predictBtn");

const result = document.getElementById("result");
const confidence = document.getElementById("confidence");

const imageUpload = document.getElementById("imageUpload");
const imagePreview = document.getElementById("imagePreview");
const cleanedPreview = document.getElementById("cleanedPreview");

const previewContainer = document.getElementById("imagePreviewContainer");
const cleanBtn = document.getElementById("cleanBtn");

const copyBtn = document.getElementById("copyBtn");
const downloadBtn = document.getElementById("downloadBtn");

const modeDescription = document.getElementById("modeDescription");


// ========================================
// 2. APPLICATION STATE
// ========================================

let drawing = false;
let currentMode = "alphabet";

let selectedFile = null;
let cleanedBlob = null;

let previewURL = null;
let cleanedURL = null;

const descriptions = {
    digit: "Draw a handwritten digit from 0 to 9.",
    alphabet: "Draw an uppercase or lowercase English letter.",
    word: "Word recognition model is under development.",
    sentence: "Sentence recognition model is under development."
};


// ========================================
// 3. CANVAS INITIALIZATION
// ========================================

function resetCanvas() {

    ctx.fillStyle = "black";

    ctx.fillRect(
        0,
        0,
        canvas.width,
        canvas.height
    );

    ctx.strokeStyle = "white";
    ctx.lineWidth = 18;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
}

resetCanvas();


// ========================================
// 4. CANVAS DRAWING
// ========================================

function getPosition(event) {

    const rect = canvas.getBoundingClientRect();

    return {
        x: (event.clientX - rect.left) *
            canvas.width / rect.width,

        y: (event.clientY - rect.top) *
            canvas.height / rect.height
    };
}

canvas.addEventListener("pointerdown", event => {

    drawing = true;

    // If user starts drawing, use canvas instead of uploaded image
    selectedFile = null;

    canvas.setPointerCapture(event.pointerId);

    const pos = getPosition(event);

    ctx.beginPath();
    ctx.moveTo(pos.x, pos.y);
    ctx.lineTo(pos.x + 0.1, pos.y + 0.1);
    ctx.stroke();
});

canvas.addEventListener("pointermove", event => {

    if (!drawing) return;

    const pos = getPosition(event);

    ctx.lineTo(pos.x, pos.y);
    ctx.stroke();
});

function stopDrawing() {

    drawing = false;
    ctx.beginPath();
}

canvas.addEventListener("pointerup", stopDrawing);
canvas.addEventListener("pointercancel", stopDrawing);
canvas.addEventListener("lostpointercapture", stopDrawing);


// ========================================
// 5. RESULT DISPLAY
// ========================================

function showResult(text, score = null) {

    result.textContent = text;

    confidence.textContent =
        score !== null
            ? `Confidence: ${Number(score).toFixed(2)}%`
            : "Confidence: --";
}

function resetResult() {

    showResult("?", null);
}


// ========================================
// 6. CHANGE RECOGNITION MODE
// ========================================

document.querySelectorAll(".mode-btn").forEach(button => {

    button.addEventListener("click", () => {

        document.querySelectorAll(".mode-btn").forEach(btn => {
            btn.classList.remove("active");
        });

        button.classList.add("active");

        currentMode = button.dataset.mode;

        if (modeDescription) {
            modeDescription.textContent =
                descriptions[currentMode];
        }

        resetResult();
    });
});


// ========================================
// 7. CLEAR CANVAS
// ========================================

clearBtn.addEventListener("click", () => {

    resetCanvas();

    selectedFile = null;
    cleanedBlob = null;

    imageUpload.value = "";

    if (previewURL) {
        URL.revokeObjectURL(previewURL);
        previewURL = null;
    }

    if (cleanedURL) {
        URL.revokeObjectURL(cleanedURL);
        cleanedURL = null;
    }

    if (previewContainer) {
        previewContainer.hidden = true;
    }

    if (imagePreview) {
        imagePreview.hidden = true;
    }

    if (cleanedPreview) {
        cleanedPreview.hidden = true;
    }

    resetResult();
});


// ========================================
// 8. API REQUEST HELPER
// ========================================

async function sendImage(url, file) {

    const formData = new FormData();

    formData.append(
        "image",
        file,
        file.name || "handwriting.png"
    );

    const response = await fetch(url, {
        method: "POST",
        body: formData
    });

    const data = await response.json();

    if (!response.ok) {

        throw new Error(
            data.error || "Image processing failed."
        );
    }

    return data;
}


// ========================================
// 9. GET IMAGE FOR PREDICTION
// ========================================

async function getCurrentImage() {

    if (selectedFile) {
        return selectedFile;
    }

    const blob = await new Promise(resolve => {

        canvas.toBlob(
            resolve,
            "image/png"
        );
    });

    if (!blob) {
        throw new Error("Unable to read canvas image.");
    }

    return new File(
        [blob],
        "drawing.png",
        { type: "image/png" }
    );
}


// ========================================
// 10. RECOGNITION
// ========================================

predictBtn.addEventListener("click", async () => {

    if (drawing) {

        confidence.textContent =
            "Finish drawing first.";

        return;
    }

    if (
        currentMode === "word" ||
        currentMode === "sentence"
    ) {

        showResult("Coming Soon", null);

        confidence.textContent =
            "Word and sentence models are not connected yet.";

        return;
    }

    predictBtn.disabled = true;
    predictBtn.textContent = "Analyzing...";

    showResult("...", null);

    try {

        const file = await getCurrentImage();

        const data = await sendImage(
            `/recognize/${currentMode}`,
            file
        );

        // Alphabet response
        if (data.character !== undefined) {

            showResult(
                data.character,
                data.confidence
            );

        }

        // Digit response
        else if (data.digit !== undefined) {

            showResult(
                data.digit,
                data.confidence
            );

        }

        // Generic text response
        else if (data.text !== undefined) {

            showResult(
                data.text,
                data.confidence
            );

        }

        else {

            throw new Error(
                "Unexpected response from server."
            );
        }

    } catch (error) {

        showResult("?", null);

        confidence.textContent =
            error.message;

    } finally {

        predictBtn.disabled = false;
        predictBtn.textContent = "Recognize ↗";
    }
});


// ========================================
// 11. IMAGE UPLOAD
// ========================================

imageUpload.addEventListener("change", () => {

    const file = imageUpload.files[0];

    if (!file) return;

    const allowedTypes = [
        "image/png",
        "image/jpeg",
        "image/webp"
    ];

    if (!allowedTypes.includes(file.type)) {

        alert("Please upload PNG, JPG or WEBP.");

        imageUpload.value = "";

        return;
    }

    if (file.size > 10 * 1024 * 1024) {

        alert("Image size must be below 10 MB.");

        imageUpload.value = "";

        return;
    }

    selectedFile = file;
    cleanedBlob = null;

    if (previewURL) {
        URL.revokeObjectURL(previewURL);
    }

    if (cleanedURL) {
        URL.revokeObjectURL(cleanedURL);
        cleanedURL = null;
    }

    previewURL = URL.createObjectURL(file);

    imagePreview.src = previewURL;
    imagePreview.hidden = false;

    cleanedPreview.hidden = true;

    if (previewContainer) {
        previewContainer.hidden = false;
    }

    resetResult();
});


// ========================================
// 12. REMOVE NOISE
// ========================================

cleanBtn.addEventListener("click", async () => {

    if (!selectedFile) {

        alert("Upload an image first.");

        return;
    }

    cleanBtn.disabled = true;
    cleanBtn.textContent = "Cleaning...";

    try {

        const data = await sendImage(
            "/remove-noise",
            selectedFile
        );

        const binary = atob(data.image);

        const bytes = Uint8Array.from(
            binary,
            character => character.charCodeAt(0)
        );

        cleanedBlob = new Blob(
            [bytes],
            { type: "image/png" }
        );

        if (cleanedURL) {
            URL.revokeObjectURL(cleanedURL);
        }

        cleanedURL = URL.createObjectURL(cleanedBlob);

        cleanedPreview.src = cleanedURL;
        cleanedPreview.hidden = false;

    } catch (error) {

        alert(error.message);

    } finally {

        cleanBtn.disabled = false;
        cleanBtn.textContent = "Remove Noise";
    }
});


// ========================================
// 13. COPY RESULT
// ========================================

copyBtn.addEventListener("click", async () => {

    const text = result.textContent;

    if (
        text === "?" ||
        text === "..." ||
        text === "Coming Soon"
    ) {

        alert("No recognized text available.");

        return;
    }

    try {

        await navigator.clipboard.writeText(text);

        alert("Text copied successfully!");

    } catch (error) {

        alert("Unable to copy text.");
    }
});


// ========================================
// 14. DOWNLOAD RESULT
// ========================================

downloadBtn.addEventListener("click", () => {

    const text = result.textContent;

    if (
        text === "?" ||
        text === "..." ||
        text === "Coming Soon"
    ) {

        alert("No recognized text available.");

        return;
    }

    const blob = new Blob(
        [text],
        { type: "text/plain;charset=utf-8" }
    );

    const url = URL.createObjectURL(blob);

    const link = document.createElement("a");

    link.href = url;

    link.download =
        "NoiseScript-Recognized-Text.txt";

    document.body.appendChild(link);

    link.click();

    link.remove();

    URL.revokeObjectURL(url);
});


// ========================================
// 15. CLEANUP
// ========================================

window.addEventListener("beforeunload", () => {

    if (previewURL) {
        URL.revokeObjectURL(previewURL);
    }

    if (cleanedURL) {
        URL.revokeObjectURL(cleanedURL);
    }
});


// ========================================
// 16. INITIALIZE APPLICATION
// ========================================

const alphabetButton = document.querySelector(
    '.mode-btn[data-mode="alphabet"]'
);

if (alphabetButton) {

    document.querySelectorAll(".mode-btn").forEach(btn => {
        btn.classList.remove("active");
    });

    alphabetButton.classList.add("active");
}

if (modeDescription) {
    modeDescription.textContent =
        descriptions.alphabet;
}

console.log("NoiseScript AI initialized successfully!");
console.log("Alphabet Recognition: Connected");
console.log("Digit Recognition: Pending");
console.log("Word Recognition: Pending");
console.log("Sentence Recognition: Pending");
