"""Conftest for Playwright E2E tests."""

import subprocess
import time
from typing import Generator

import pytest
from playwright.sync_api import Browser, BrowserContext, Page, Playwright, sync_playwright


@pytest.fixture(scope="session")
def playwright() -> Generator[Playwright, None, None]:
    """Start playwright."""
    with sync_playwright() as p:
        yield p


@pytest.fixture(scope="session")
def browser(playwright: Playwright) -> Generator[Browser, None, None]:
    """Start browser for the session."""
    browser = playwright.chromium.launch(headless=True)
    yield browser
    browser.close()


@pytest.fixture
def context(browser: Browser) -> Generator[BrowserContext, None, None]:
    """Create a new browser context for each test."""
    context = browser.new_context()
    yield context
    context.close()


@pytest.fixture
def page(context: BrowserContext) -> Generator[Page, None, None]:
    """Create a new page for each test."""
    page = context.new_page()
    yield page
    page.close()


@pytest.fixture(scope="session")
def app_server():
    """Start the FastAPI server for testing."""
    # Start the server in the background
    process = subprocess.Popen(
        ["uv", "run", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"],
        cwd="backend"
    )
    
    # Wait for server to start
    time.sleep(3)
    
    yield "http://localhost:8000"
    
    # Clean up
    process.terminate()
    process.wait()