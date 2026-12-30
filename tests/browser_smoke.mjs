// Drives the web page in Chromium. Started by test_browser.py with the server's address.
import { createRequire } from 'node:module';
import assert from 'node:assert/strict';

const [base, shots] = process.argv.slice(2);
const { chromium } = createRequire(`${process.env.PLAYWRIGHT_ROOT || process.cwd()}/`)('playwright');
const browser = await chromium.launch();
const page = await browser.newPage();
const problems = [];
page.on('pageerror', error => problems.push(String(error)));
page.on('request', request => { if (!request.url().startsWith(base) && !request.url().startsWith('data:') && !request.url().startsWith(base.replace('http', 'ws'))) problems.push(`outside request: ${request.url()}`); });

const tick = async () => Number(await page.textContent('#tick'));
const entries = () => page.locator('.log-entry').count();
const step = async () => {
    const before = await tick();
    await page.click('#btn-step');
    await page.waitForFunction(t => Number(document.querySelector('#tick').textContent) === t, before + 1);
};
const shot = async name => { if (shots) await page.screenshot({ path: `${shots}/${name}.png` }); };

// Events the server recorded, by tick, to compare the log with.
const recorded = new Map();
const collect = async () => {
    const state = await page.evaluate(() => fetch('/api/state').then(r => r.json()));
    for (const tick of new Set(state.recent_events.map(e => e.tick)))
        recorded.set(tick, state.recent_events.filter(e => e.tick === tick).length);
    return state;
};
const total = () => [...recorded.values()].reduce((a, b) => a + b, 0);

try {
    await page.goto(base);
    await page.waitForSelector('.agent-token');

    for (const width of [1280, 1440]) {
        await page.setViewportSize({ width, height: 800 });
        for (const id of ['btn-play', 'btn-step', 'btn-reset', 'scenario', 'met-conflict']) {
            const box = await page.locator(`#${id}`).boundingBox();
            assert(box.x >= 0 && box.x + box.width <= width && box.y + box.height <= 800, `${id} is off screen at ${width}`);
        }
        assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), width);
        const board = await page.locator('#village-board').boundingBox();
        const viewport = await page.locator('.map-viewport').boundingBox();
        assert(board.width > 300 && Math.abs(board.width - board.height) < 2, 'the board is square');
        assert(board.height <= viewport.height + 1 && board.width <= viewport.width + 1, 'the whole board is visible');
        await shot(`map-${width}`);
    }

    // A single value is drawn as a dot, since it has no line yet.
    await page.click('[data-tab=charts]');
    assert(await page.evaluate(() => charts.needs.getDatasetMeta(0).data[0].options.radius) > 0);
    await page.click('[data-tab=map]');

    // Every event of every tick is logged.
    for (let i = 0; i < 6; i++) { await step(); await collect(); }
    assert(total() > 6);
    assert.equal(await entries(), total());

    // The charts have one point per tick, starting with the state at page load.
    await page.click('[data-tab=charts]');
    const points = () => page.evaluate(() => Object.fromEntries(Object.entries(history).map(([k, v]) => [k, v.length])));
    for (const [name, count] of Object.entries(await points())) assert.equal(count, 7, name);
    await shot('charts');

    // Population is filled when opened, and its filters work.
    await page.click('[data-tab=population]');
    const rows = page.locator('#population-body tr');
    const everyone = await rows.count();
    assert(everyone >= 8);
    await shot('population');
    await page.fill('#agent-search', 'zzzz');
    assert.equal(await rows.count(), 1);
    assert.match(await rows.first().textContent(), /Nobody matches/);
    await page.fill('#agent-search', '');
    const role = await page.locator('#role-filter option').nth(1).getAttribute('value');
    await page.selectOption('#role-filter', role);
    const filtered = await rows.count();
    assert(filtered >= 1 && filtered < everyone);

    await page.locator('#population-body .link').first().click();
    await page.waitForSelector('#inspector h3');
    await shot('inspector');
    await page.click('[data-tab=culture]');
    await shot('culture');
    await page.click('[data-tab=map]');

    // Reset starts log and charts over, with the chosen scenario.
    await page.selectOption('#scenario', 'C');
    await page.click('#btn-reset');
    await page.waitForFunction(() => document.querySelector('#tick').textContent === '0');
    assert.equal((await collect()).scenario_name, 'C');
    recorded.clear();
    await step(); await collect();
    await step(); await collect();
    assert.equal(await entries(), total());
    assert.equal((await points()).food, 3);

    // Run and Pause.
    await page.click('#btn-play');
    await page.waitForFunction(() => Number(document.querySelector('#tick').textContent) >= 5);
    assert.equal(await page.textContent('#btn-play'), 'Pause');
    await page.click('#btn-play');
    await page.waitForFunction(() => document.querySelector('#btn-play').textContent === 'Run');
    await page.waitForTimeout(500);
    const stopped = await tick();
    await page.waitForTimeout(700);
    assert.equal(await tick(), stopped);

    assert.deepEqual(problems, []);
    console.log('ok');
} finally {
    await browser.close();
}
