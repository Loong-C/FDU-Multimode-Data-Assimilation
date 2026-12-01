// Exercise the dataset selector, solver variant selector and source-time seek in the running lab.
const assert = require("node:assert/strict");
const { chromium } = require("playwright");

async function main() {
  const origin = process.env.STAGE9A_URL || "http://127.0.0.1:8765";
  const executablePath = process.env.STAGE9A_CHROMIUM_EXECUTABLE;
  const browser = await chromium.launch(executablePath ? {executablePath} : {channel:"chrome"});
  try {
    const page = await browser.newPage();
    const errors = [];
    page.on("pageerror", error => errors.push(error.message));
    await page.goto(origin);
    for (const [tag, target] of [
      ["yonex","depth2-ground-pixel"],
      ["professional_match2_1_00_02","depth2-net-continued"],
      ["bangkok_1_02_00","depth2-rgb"],
      ["fuzhou_3_07_05","depth2-rgb-multi"],
      ["bangkok_1_03_02","depth2-rgb-challenge-selected"],
      ["match1_1_01_00","depth2-repair-revised-body"],
      ["professional_match3_1_01_00","depth2-passage-known_returns"],
      ["professional_match3_1_12_17","depth2-passage-known_returns"],
    ]) {
      const response = await page.request.get(origin+"/api/replay/"+tag);
      assert.equal(response.status(),200);
      const data = await response.json();
      assert.ok(data.video, data.videoError);
      await page.locator("#match").selectOption(data.match);
      await page.locator("#rally").selectOption(tag);
      await page.waitForFunction(path => {
        const video = document.querySelector("#video");
        return video.currentSrc === new URL(path,location.href).href && video.readyState >= 2;
      },data.video);
      await page.locator("#variant").selectOption(target);
      const variant = data.variants.find(v=>v.id===target);
      const points = variant.segments.find(s=>s.points.length>4).points;
      const time = target==="depth2-rgb-challenge-selected" ? data.times[330] : points[Math.floor(points.length/2)][0];
      await page.locator("#seek").evaluate((slider,t) => {
        slider.value=t;
        slider.dispatchEvent(new Event("input"));
      },time);
      await page.waitForFunction(() => !document.querySelector("#video").seeking &&
        document.querySelector("#xyz").textContent !== "—");
      assert.equal(await page.locator("#variant").inputValue(),target);
      if (target==="depth2-rgb-challenge-selected") {
        await page.waitForFunction(() => document.querySelector("#reason").textContent.includes("两解相距") &&
          document.querySelector("#current-frame").textContent.includes("源帧 330 "));
        assert.ok(["uncertain","conflict"].includes(await page.locator("#quality").getAttribute("data-quality")));
      }
      console.log(tag, target, await page.locator("#xyz").textContent());
    }
    assert.deepEqual(errors,[]);
  } finally {
    await browser.close();
  }
}

main().catch(error => {console.error(error); process.exitCode=1;});
