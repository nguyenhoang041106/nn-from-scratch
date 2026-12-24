"""Open the visualiser in a real Chrome and check what it shows, not just that it loads.

Skipped unless the model files exist and Playwright with Chrome is installed.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sync = pytest.importorskip("playwright.sync_api")

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
sys.path.insert(0, str(ROOT / "tools"))
from browser import launch  # noqa: E402
TABS = ["pictures", "filters", "attention", "boundaries", "numbers"]
SIZES = {"desktop": (1280, 900), "phone": (390, 844), "narrow": (320, 700)}

pytestmark = pytest.mark.skipif(not (WEB / "data" / "mnist.js").exists(),
                                reason="run tools/export_web.py first")


@pytest.fixture(scope="module")
def browser():
    with sync.sync_playwright() as p:
        try:
            launched = launch(p)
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


def set_slider(page, selector, value):
    page.eval_on_selector(selector, """(s, v) => { s.value = v;
        s.dispatchEvent(new Event('input', {bubbles: true})); }""", value)


def test_random_keeps_the_chosen_training_step(open_page):
    page = open_page("attention")
    set_slider(page, "#attention-step", 0)
    page.click("#random")
    assert page.input_value("#attention-step") == "0"


def test_a_change_of_theme_keeps_the_drawing_and_sliders(open_page):
    page = open_page("pictures")
    page.click("#clear")
    box = page.locator("#pad").bounding_box()
    page.mouse.move(box["x"] + 140, box["y"] + 50)
    page.mouse.down()
    page.mouse.move(box["x"] + 140, box["y"] + 220, steps=8)
    page.mouse.up()
    set_slider(page, "#image-step", 3)
    before = page.eval_on_selector("#pad", "c => c.toDataURL()")
    page.emulate_media(color_scheme="dark")
    page.wait_for_timeout(300)
    assert page.eval_on_selector("#pad", "c => c.toDataURL()") == before
    assert page.input_value("#image-step") == "3"


def test_the_attention_readout_is_cleared_when_the_task_changes(open_page):
    page = open_page("attention")
    page.locator("#heads canvas").first.click(position={"x": 30, "y": 30})
    assert "Layer 1" in page.inner_text("#cell-info")
    page.click("[data-task='sort']")
    assert page.inner_text("#cell-info").strip() == ""


@pytest.mark.parametrize("task,typed", [("sort", "12"), ("sort", "abc"), ("addition", "abc")])
def test_input_the_model_cannot_take_is_explained_not_rewritten(open_page, task, typed):
    page = open_page("attention")
    page.click(f"[data-task='{task}']")
    field = "#left" if task == "addition" else "#digits"
    page.fill(field, typed)
    page.click("#problem [type='submit']")
    assert page.input_value(field) == typed
    assert "Type" in page.inner_text("#answer")
    assert "right" not in page.inner_text("#answer")


def test_digits_typed_with_spaces_are_all_used(open_page):
    page = open_page("attention")
    page.click("[data-task='sort']")
    page.fill("#digits", "")
    page.type("#digits", "8 7 6 5 4 3 2 1")
    page.click("#problem [type='submit']")
    assert "87654321= 12345678" in page.inner_text("#answer")


def test_a_second_finger_does_not_join_the_drawing(open_page):
    page = open_page("pictures", "phone")
    page.click("#clear")
    inked = page.eval_on_selector("#pad", """pad => {
        const box = pad.getBoundingClientRect();
        pad.setPointerCapture = () => {};
        const send = (type, id, fx, fy) => pad.dispatchEvent(new PointerEvent(type, {bubbles: true,
            pointerId: id, clientX: box.left + fx * box.width, clientY: box.top + fy * box.height}));
        send('pointerdown', 1, 0.2, 0.2);
        send('pointerdown', 2, 0.8, 0.8);
        send('pointermove', 2, 0.8, 0.6);
        send('pointermove', 1, 0.2, 0.4);
        send('pointerup', 2, 0.8, 0.6);
        send('pointermove', 1, 0.2, 0.6);
        send('pointerup', 1, 0.2, 0.6);
        const c = pad.getContext('2d');
        const at = (fx, fy) => c.getImageData(Math.round(fx * pad.width), Math.round(fy * pad.height), 1, 1).data[0];
        return [at(0.2, 0.5), at(0.8, 0.7), at(0.5, 0.5)];
    }""")
    assert inked[0] > 200 and inked[1] == 0 and inked[2] == 0


@pytest.mark.parametrize("task", ["addition", "reverse", "sort"])
def test_the_marker_sits_on_the_drawn_curve(open_page, task):
    page = open_page("attention")
    page.click(f"[data-task='{task}']")
    steps = int(page.get_attribute("#attention-step", "max")) + 1
    for i in range(steps):
        set_slider(page, "#attention-step", i)
        on_line = page.eval_on_selector("#curve", """svg => {
            const dot = svg.querySelector('circle');
            const p = [+dot.getAttribute('cx'), +dot.getAttribute('cy')];
            return svg.querySelector('polyline').getAttribute('points').split(' ')
                .map(s => s.split(',').map(Number))
                .some(q => Math.abs(q[0] - p[0]) < 0.01 && Math.abs(q[1] - p[1]) < 0.01);
        }""")
        assert on_line, (task, i)


def test_attention_maps_are_large_enough_to_read_on_a_phone(open_page):
    page = open_page("attention", "phone")
    assert page.locator("#heads canvas").first.bounding_box()["width"] >= 250
