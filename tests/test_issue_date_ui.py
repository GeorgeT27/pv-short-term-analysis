"""One page = one issue date. Missing types say 缺失 and never jump to another date."""
import os
import pytest


def test_issue_date_page(mock_root):
    executable = os.environ.get('PV_BROWSER_EXECUTABLE')
    if not executable:
        pytest.skip('Set PV_BROWSER_EXECUTABLE for browser validation')
    from playwright.sync_api import sync_playwright
    from demo.generate_mock_report import build_page
    # mock 的 today 是 11-13：11-07 三类齐全；11-10 只跑了 D+1；11-11 的 D+4 是 11-15，还没到。
    cases = {'2026-11-07': {'short', 'medium', 'ultra'}, '2026-11-10': {'short'}, '2026-11-11': {'short', 'ultra'}}
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=executable, headless=True)
        page = browser.new_page(offline=True, viewport={'width': 1440, 'height': 1000})
        errors = []
        page.on('pageerror', lambda e: errors.append(str(e)))
        for day, present in cases.items():
            page.goto(build_page(mock_root, day, template='classic').as_uri())
            assert page.locator('#date').inner_text() == day
            assert page.locator('#mode').input_value() == 'short'
            cards = page.locator('#tasks button')
            for i, mode in enumerate(['short', 'medium', 'ultra']):
                text = cards.nth(i).inner_text()
                assert ('缺失' in text) == (mode not in present), (day, mode, text)
                assert ('生成于' in text) == (mode in present), (day, mode, text)
            for mode in ['short', 'medium', 'ultra']:
                page.locator('#mode').select_option(mode)
                for tab in ['station', 'models', 'errors', 'trend', 'health', 'overview']:
                    page.locator(f'a[href="#{tab}"]').click()
                    page.locator(f'#tab-{tab}').wait_for(state='visible')
                    assert page.locator('#date').inner_text() == day
                    assert page.locator('#snapshot-empty').is_visible() == (mode not in present)
                assert page.locator('#tbl tbody tr[data-id]').count() == (7 if mode in present else 0)
        # 没到的 D+4 说明原因，而不是只说没有
        page.locator('#mode').select_option('medium')
        assert '11-15' in page.locator('#snapshot-empty').inner_text()
        # 趋势仍能看到之前的起报日
        page.locator('#mode').select_option('short')
        page.locator('a[href="#trend"]').click()
        xs = page.locator('#tr-line').evaluate('(el)=>echarts.getInstanceByDom(el).getOption().xAxis[0].data')
        assert len(xs) > 5 and xs[-1] == '11-11'
        assert not errors, errors
        browser.close()
