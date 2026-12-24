"""Start a browser for the page tests and screenshots."""
import shutil

from playwright.sync_api import Error


def launch(playwright):
    """The installed Google Chrome (Windows, macOS or Linux), else any Chromium found."""
    try:
        return playwright.chromium.launch(channel="chrome")
    except Error:
        found = shutil.which("chromium") or shutil.which("chromium-browser")
        return playwright.chromium.launch(**({"executable_path": found} if found else {}))
