"""E2E tests for theme toggle functionality."""

import pytest
from playwright.sync_api import Page, expect


@pytest.mark.e2e
def test_theme_toggle_functionality(page: Page, app_server: str):
    """Test that the theme toggle button switches between dark and light themes."""
    # Navigate to the application
    page.goto(app_server)
    
    # Wait for the page to load completely
    page.wait_for_selector("#themeToggle")
    
    # Get the theme toggle button
    theme_toggle = page.locator("#themeToggle")
    
    # Verify the button is visible and clickable
    expect(theme_toggle).to_be_visible()
    expect(theme_toggle).to_be_enabled()
    
    # Check initial theme (should default to dark)
    body = page.locator("body")
    initial_theme = body.get_attribute("data-theme")
    assert initial_theme == "dark", f"Expected dark theme initially, got {initial_theme}"
    
    # Check that moon icon is visible (dark theme)
    moon_icon = page.locator(".moon-icon")
    sun_icon = page.locator(".sun-icon")
    
    # In dark theme, moon should be visible, sun should be hidden
    expect(moon_icon).to_have_css("opacity", "1")
    expect(sun_icon).to_have_css("opacity", "0")
    
    # Click the theme toggle to switch to light theme
    theme_toggle.click()
    
    # Wait for theme transition
    page.wait_for_timeout(500)  # Wait for CSS transition
    
    # Verify theme has switched to light
    new_theme = body.get_attribute("data-theme")
    assert new_theme == "light", f"Expected light theme after toggle, got {new_theme}"
    
    # In light theme, sun should be visible, moon should be hidden
    expect(sun_icon).to_have_css("opacity", "1")
    expect(moon_icon).to_have_css("opacity", "0")
    
    # Click again to switch back to dark theme
    theme_toggle.click()
    
    # Wait for theme transition
    page.wait_for_timeout(500)
    
    # Verify theme has switched back to dark
    final_theme = body.get_attribute("data-theme")
    assert final_theme == "dark", f"Expected dark theme after second toggle, got {final_theme}"
    
    # Verify icons are back to original state
    expect(moon_icon).to_have_css("opacity", "1")
    expect(sun_icon).to_have_css("opacity", "0")


@pytest.mark.e2e
def test_theme_toggle_accessibility(page: Page, app_server: str):
    """Test that the theme toggle button has proper accessibility attributes."""
    # Navigate to the application
    page.goto(app_server)
    
    # Wait for the page to load completely
    page.wait_for_selector("#themeToggle")
    
    # Get the theme toggle button
    theme_toggle = page.locator("#themeToggle")
    
    # Check initial accessibility attributes (dark theme)
    expect(theme_toggle).to_have_attribute("aria-label", "Switch to light theme")
    expect(theme_toggle).to_have_attribute("title", "Switch to light theme")
    
    # Click to switch to light theme
    theme_toggle.click()
    page.wait_for_timeout(500)
    
    # Check accessibility attributes updated for light theme
    expect(theme_toggle).to_have_attribute("aria-label", "Switch to dark theme")
    expect(theme_toggle).to_have_attribute("title", "Switch to dark theme")


@pytest.mark.e2e
def test_theme_toggle_keyboard_accessibility(page: Page, app_server: str):
    """Test that the theme toggle button works with keyboard navigation."""
    # Navigate to the application
    page.goto(app_server)
    
    # Wait for the page to load completely
    page.wait_for_selector("#themeToggle")
    
    # Get the theme toggle button and body
    theme_toggle = page.locator("#themeToggle")
    body = page.locator("body")
    
    # Focus the theme toggle button
    theme_toggle.focus()
    
    # Verify initial theme
    initial_theme = body.get_attribute("data-theme")
    assert initial_theme == "dark"
    
    # Press Enter to toggle theme
    page.keyboard.press("Enter")
    page.wait_for_timeout(500)
    
    # Verify theme changed
    new_theme = body.get_attribute("data-theme")
    assert new_theme == "light", f"Expected light theme after Enter key, got {new_theme}"
    
    # Press Space to toggle back
    page.keyboard.press("Space")
    page.wait_for_timeout(500)
    
    # Verify theme changed back
    final_theme = body.get_attribute("data-theme")
    assert final_theme == "dark", f"Expected dark theme after Space key, got {final_theme}"


@pytest.mark.e2e
def test_theme_persistence_after_reload(page: Page, app_server: str):
    """Test that theme preference persists after page reload."""
    # Navigate to the application
    page.goto(app_server)
    
    # Wait for the page to load completely
    page.wait_for_selector("#themeToggle")
    
    # Get elements
    theme_toggle = page.locator("#themeToggle")
    body = page.locator("body")
    
    # Switch to light theme
    theme_toggle.click()
    page.wait_for_timeout(500)
    
    # Verify light theme is active
    theme = body.get_attribute("data-theme")
    assert theme == "light"
    
    # Reload the page
    page.reload()
    page.wait_for_selector("#themeToggle")
    
    # Verify theme persisted
    persisted_theme = body.get_attribute("data-theme")
    assert persisted_theme == "light", f"Expected light theme to persist after reload, got {persisted_theme}"
    
    # Verify icon state is correct
    sun_icon = page.locator(".sun-icon")
    moon_icon = page.locator(".moon-icon")
    expect(sun_icon).to_have_css("opacity", "1")
    expect(moon_icon).to_have_css("opacity", "0")