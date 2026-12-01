from test_l2_onboarding import browser_page as browser_page


def test_settings_tests_and_saves_a_codex_program_path(browser_page, locale, tmp_path, artifacts):
    page, _, expect = browser_page
    executable = tmp_path / "home" / "codex-test"
    executable.write_text("#!/bin/sh\nprintf 'codex 1.2.3\\n'\n", encoding="utf-8")
    executable.chmod(0o700)
    page.goto("/#settings")
    picker = page.locator("[data-set-codex-path]")
    path = picker.get_by_label("Codex program path" if locale == "en" else "Codex 程序路径")
    save = picker.get_by_role("button", name="Save" if locale == "en" else "保存")
    source = picker.locator('output[name="source"]')
    expect(source).to_have_text("Default" if locale == "en" else "默认")
    expect(save).to_be_disabled()
    path.fill("~/codex-test")
    picker.get_by_role("button", name="Test" if locale == "en" else "测试", exact=True).click()
    expect(picker.locator('output[name="result"]')).to_contain_text("1.2.3")
    picker.screenshot(path=artifacts / f"codex-program-path-{locale}.png", animations="disabled")
    save.click()
    saved_source = "This setting" if locale == "en" else "此设置"
    expect(source).to_have_text(saved_source)
    page.reload()
    expect(source).to_have_text(saved_source)
    expect(path).to_have_value(str(executable))
