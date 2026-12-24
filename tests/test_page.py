"""Open the visualiser in a real Chrome and check what it shows, not just that it loads.

Skipped unless the model files exist and Playwright with Chrome is installed.
"""
import shutil
from pathlib import Path

import numpy as np
import pytest

sync = pytest.importorskip("playwright.sync_api")

WEB = Path(__file__).resolve().parents[1] / "web"
TABS = ["pictures", "filters", "attention", "boundaries", "numbers"]
SIZES = {"desktop": (1280, 900), "phone": (390, 844), "narrow": (320, 700)}

pytestmark = pytest.mark.skipif(not (WEB / "data" / "mnist.js").exists(),
                                reason="run tools/export_web.py first")


@pytest.fixture(scope="module")
def browser():
    with sync.sync_playwright() as p:
        chrome = shutil.which("google-chrome")
        try:
            launched = p.chromium.launch(executable_path=chrome) if chrome else p.chromium.launch()
        except sync.Error as error:
            pytest.skip(f"no browser: {error}")
        yield launched
        launched.close()


@pytest.fixture
def open_page(browser):
    problems, pages = [], []

    def start(tab, size="desktop"):
        width, height = SIZES[size]
        page = browser.new_page(viewport={"width": width, "height": height})
        page.on("console", lambda m: problems.append(m.text) if m.type in ("error", "warning")
                and "willReadFrequently" not in m.text else None)
        page.on("pageerror", lambda e: problems.append(str(e)))
        page.goto((WEB / "index.html").as_uri() + "#" + tab)
        page.wait_for_timeout(600)
        pages.append(page)
        return page

    yield start
    for page in pages:
        page.close()
    assert problems == []


def pixels(page, selector):
    """The number of different colours in every canvas matching ``selector``."""
    return page.eval_on_selector_all(selector, """canvases => canvases.map(c => {
        const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
        const seen = new Set();
        for (let i = 0; i < d.length; i += 4) seen.add(d[i] << 16 | d[i+1] << 8 | d[i+2]);
        return seen.size;
    })""")


@pytest.mark.parametrize("size", list(SIZES))
@pytest.mark.parametrize("tab", TABS)
def test_no_sideways_scrolling(open_page, tab, size):
    page = open_page(tab, size)
    assert page.evaluate("document.documentElement.scrollWidth - window.innerWidth") <= 0


@pytest.mark.parametrize("size", list(SIZES))
def test_every_tab_button_is_on_screen(open_page, size):
    page = open_page("pictures", size)
    for button in page.locator("nav button").all():
        box = button.bounding_box()
        assert box["x"] >= 0 and box["x"] + box["width"] <= SIZES[size][0]


def test_drawing_a_one_and_a_zero_is_recognised(open_page):
    page = open_page("pictures")
    box = page.locator("#pad").bounding_box()

    def path(points):
        page.click("#clear")
        page.mouse.move(box["x"] + points[0][0], box["y"] + points[0][1])
        page.mouse.down()
        for x, y in points[1:]:
            page.mouse.move(box["x"] + x, box["y"] + y, steps=4)
        page.mouse.up()
        page.wait_for_timeout(200)
        return page.inner_text(".bar.best span")

    assert path([(140, 40), (138, 240)]) == "1"
    ring = [(140 + 70 * np.sin(a), 140 - 100 * np.cos(a)) for a in np.linspace(0, 2 * np.pi, 24)]
    assert path(ring) == "0"


def test_pictures_are_drawn_and_the_slider_changes_the_filters(open_page):
    page = open_page("pictures")
    assert len(pixels(page, "#layer1 canvas")) == 16
    assert min(pixels(page, "#layer1 canvas.filter")) > 5
    assert max(pixels(page, "#matters")) > 10
    trained = page.eval_on_selector("#layer1 canvas", "c => c.toDataURL()")
    page.fill("#image-step", "0")
    page.dispatch_event("#image-step", "change")
    page.wait_for_timeout(300)
    assert page.eval_on_selector("#layer1 canvas", "c => c.toDataURL()") != trained
    assert "After 0 training steps" in page.inner_text("#image-step-label")


def test_clothing_and_filter_views(open_page):
    page = open_page("filters")
    assert len(pixels(page, "#patches canvas")) == 128
    assert min(pixels(page, "#dreams canvas")) > 20
    page.click("#filters [data-set='fashion']")
    assert "Ankle boot" in page.inner_text("#dreams")


def test_attention_answers_are_right_and_maps_are_drawn(open_page):
    page = open_page("attention")
    for task in ("addition", "reverse", "sort"):
        page.click(f"[data-task='{task}']")
        assert "✓ right" in page.inner_text("#answer")
        assert len(pixels(page, "#heads canvas")) == 8
        assert min(pixels(page, "#heads canvas")) > 8
    page.click("[data-task='addition']")
    page.fill("#left", "999")
    page.fill("#right", "1")
    page.click("#problem button[type=submit]")
    assert "999+001= written 0001 → read backwards 1000 ✓ right" in " ".join(page.inner_text("#answer").split())
    page.fill("#attention-step", "0")
    page.dispatch_event("#attention-step", "input")
    assert "✗ wrong" in page.inner_text("#answer")


def test_only_the_inputs_of_the_chosen_task_are_shown(open_page):
    page = open_page("attention")
    assert page.is_visible("#left") and not page.is_visible("#digits")
    page.click("[data-task='sort']")
    assert page.is_visible("#digits") and not page.is_visible("#left")


def test_spirals_are_drawn_and_play_advances(open_page):
    page = open_page("boundaries")
    assert max(pixels(page, "#plane")) > 20
    assert len(pixels(page, "#neurons1 canvas")) == 16
    page.click("#play")
    page.wait_for_timeout(1600)
    assert page.eval_on_selector("#spiral-step", "s => Number(s.value)") >= 1
    page.click("#play")


def test_numbers_show_the_comparison(open_page):
    page = open_page("numbers")
    assert "PyTorch" in page.inner_text("#numbers-body")


@pytest.mark.parametrize("size", ["phone", "narrow"])
def test_tables_fit_the_screen_without_splitting_numbers(open_page, size):
    page = open_page("numbers", size)
    cut_off = page.eval_on_selector_all(
        "#numbers-body .scroll", "boxes => boxes.filter(b => b.scrollWidth > b.clientWidth + 1).length")
    split = page.eval_on_selector_all("#numbers-body td:not(:first-child)", """cells => cells.filter(c => {
        const range = document.createRange(); range.selectNodeContents(c);
        return new Set([...range.getClientRects()].map(r => Math.round(r.top))).size > 1;
    }).map(c => c.textContent)""")
    assert cut_off == 0 and split == []


@pytest.mark.parametrize("size", list(SIZES))
def test_the_chart_labels_are_not_clipped(open_page, size):
    page = open_page("attention", size)
    outside = page.eval_on_selector("#curve", """root => {
        const svg = root.matches('svg') ? root : root.querySelector('svg');
        const box = svg.getBoundingClientRect();
        return [...svg.querySelectorAll('text')].filter(t => {
            const r = t.getBoundingClientRect();
            return r.left < box.left - 0.5 || r.right > box.right + 0.5;
        }).map(t => t.textContent);
    }""")
    assert outside == []
