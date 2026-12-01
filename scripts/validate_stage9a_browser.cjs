// Optional integration test against a running replay server and local demo videos.
// Requires Node.js 18+, playwright and a Playwright-compatible Chrome/Chromium.
const assert = require("node:assert/strict");
const { chromium } = require("playwright");

const base = (process.env.STAGE9A_URL || "http://127.0.0.1:8765").replace(/\/$/, "");
const executablePath = process.env.STAGE9A_CHROMIUM_EXECUTABLE;
const launchOptions = executablePath ? { executablePath } : { channel: "chrome" };

async function loadSample(page, catalog, id) {
  const entry = catalog.samples.find(s => s.id === id);
  assert.ok(entry?.mediaAvailable, id + " needs its archived local video");
  const response = await page.request.get(base + "/api/replay/" + id);
  assert.ok(response.ok(), "Unable to read sample " + id);
  const sample = await response.json();
  assert.ok(sample.video, sample.videoError || "Missing playable video for " + id);
  await page.locator("#match").selectOption(entry.match);
  await page.locator("#rally").selectOption(id);
  await page.waitForFunction(path => {
    const video = document.querySelector("#video");
    return video.currentSrc === new URL(path, location.href).href && !video.seeking &&
      video.readyState >= 2 && !document.querySelector("#play").disabled;
  }, sample.video);
  return sample;
}

async function checkStrokes(page, sample) {
  const variant = sample.variants.find(v => v.id === "assisted7a");
  await page.locator("#variant").selectOption(variant.id);
  const hits = variant.events.filter(e => e.kind === "hit").slice(0, 4);
  assert.equal(hits.length, 4);
  assert.ok(hits.some(e => !sample.times.some(t => Math.abs(t - e.time) < 1e-7)),
    "Expected a fitted contact between consecutive video frames");
  for (const hit of hits) {
    const frame = sample.times.findIndex(t => t >= hit.time - 1e-8);
    await page.locator("#next-shot").click();
    await page.waitForFunction(({ frame, stroke }) =>
      !document.querySelector("#video").seeking && document.querySelector("#shot").value === String(stroke) &&
      Number(document.querySelector("#current-frame").textContent.match(/\d+/)?.[0]) === frame,
    { frame, stroke: hit.stroke });
  }
}

async function checkPauseAndSeek(page) {
  // Independently subscribe to the compositor. At 120 Hz it may present a
  // newer frame after pause() fires. currentTime is not an oracle for that frame.
  const result = await page.evaluate(async () => {
    const video = document.querySelector("#video"), seek = document.querySelector("#seek");
    const button = document.querySelector("#play"), rate = document.querySelector("#rate");
    const frame = () => Number(document.querySelector("#current-frame").textContent.match(/\d+/)?.[0]);
    const wait = ms => new Promise(resolve => setTimeout(resolve, ms));
    async function waitUntil(test, message) {
      const deadline = performance.now() + 5000;
      while (!test()) {
        if (performance.now() > deadline) throw Error(message);
        await wait(10);
      }
    }
    let latest, callback, observed = 0;
    function presented(_, meta) {
      latest = meta.mediaTime; observed++;
      callback = video.requestVideoFrameCallback(presented);
    }
    callback = video.requestVideoFrameCallback(presented);
    try {
      for (const [id, clicks] of [["next-frame", 15], ["previous-frame", 4]]) {
        for (let i = 0; i < clicks; i++) document.getElementById(id).click();
        const expected = id === "next-frame" ? 15 : 11;
        await waitUntil(() => !video.seeking && Math.round(120 * latest) === expected,
          "Stepping did not present frame " + expected);
        if (frame() !== expected || Math.round(120 * latest) !== expected) {
          return "Rapid stepping: expected " + expected + ", UI " + frame() + ", decoded " + latest;
        }
      }
      for (let i = 0; i < 18; i++) {
        rate.value = i % 2 ? "1" : "2"; rate.dispatchEvent(new Event("change"));
        seek.value = .03 + i * .005; seek.dispatchEvent(new Event("input"));
        await waitUntil(() => !video.seeking, "Seek did not settle");
        const before = observed;
        button.click();
        await waitUntil(() => !video.paused && observed > before, "Playback did not present frames");
        await wait(45 + i); button.click();
        await wait(65);
        if (!video.paused || before === observed || frame() !== Math.round(120 * latest)) {
          return "Pause cycle " + i + ": UI frame " + frame() + ", last decoded PTS " + latest;
        }
      }
      return null;
    } finally {
      video.cancelVideoFrameCallback(callback);
    }
  });
  assert.equal(result, null, result || "");
}

async function checkMissing(page, sample) {
  const v = sample.variants[0];
  assert.equal(v.segments.length, 0, "Yonex diagnostic must have zero published trajectories");
  const missing = v.intervals.find(r => r.quality === "missing");
  assert.ok(missing);
  await page.locator("#seek").evaluate((range, time) => {
    range.value = time; range.dispatchEvent(new Event("input"));
  }, (missing.start + missing.end) / 2);
  await page.waitForFunction(() => !document.querySelector("#video").seeking &&
    document.querySelector("#quality").dataset.quality === "missing");
  assert.equal(await page.locator("#xyz").textContent(), "—");
  assert.equal(await page.locator("#speed").textContent(), "—");
  assert.ok((await page.locator("#reason").textContent()).includes(missing.reason));
}

async function run() {
  const browser = await chromium.launch({ headless: true, ...launchOptions });
  try {
    const page = await browser.newPage();
    const errors = [];
    page.on("pageerror", e => errors.push(e.message));
    await page.goto(base);
    const catalog = await (await page.request.get(base + "/api/catalog")).json();
    await checkStrokes(page, await loadSample(page, catalog, "bangkok_1_02_00"));
    await loadSample(page, catalog, "nycu-002");
    await checkPauseAndSeek(page);
    await checkMissing(page, await loadSample(page, catalog, "yonex"));
    assert.deepEqual(errors, []);
    console.log("Passed: 4 stroke jumps, rapid frame seeks, 18 compositor/pause comparisons, Yonex missing output.");
  } finally {
    await browser.close();
  }
}

run().catch(error => { console.error(error); process.exitCode = 1; });
