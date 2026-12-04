"""Issue date must survive type/card switches, including missing snapshots."""
import os
from pathlib import Path
import pytest


def test_issue_date_navigation(tmp_path):
    executable = os.environ.get('PV_BROWSER_EXECUTABLE')
    if not executable:
        pytest.skip('Set PV_BROWSER_EXECUTABLE for browser validation')
    from playwright.sync_api import sync_playwright
    from demo.generate_mock_report import generate
    html = generate(tmp_path)
    with sync_playwright() as p:
        browser=p.chromium.launch(executable_path=executable,headless=True)
        page=browser.new_page(offline=True,viewport={'width':1440,'height':1000})
        errors=[]
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto(html.as_uri())
        day='1794268800000' # 2026-11-10
        page.locator('#date').select_option(day)
        assert '起报日' in page.locator('#date').locator('..').inner_text()
        for mode in ['short','medium','ultra','short']:
            page.locator('#mode').select_option(mode)
            assert page.locator('#date').input_value()==day
            assert page.locator('#snapshot-empty').is_visible()==(mode!='short')
            if mode!='short':
                assert '暂无数据' in page.locator('#snapshot-empty').inner_text()
            else:
                assert page.locator('#tbl tbody tr[data-id]').count()>0
        page.locator('#tasks button').nth(1).click()
        assert page.locator('#date').input_value()==day
        assert page.locator('#snapshot-empty').is_visible()
        for tab in ['station','models','errors','trend','health','overview']:
            page.locator(f'a[href="#{tab}"]').click()
            page.locator(f'#tab-{tab}').wait_for(state='visible')
            assert page.locator('#date').input_value()==day
            assert page.locator('#snapshot-empty').is_visible()
        day7='1794009600000' # 2026-11-07
        page.locator('#date').select_option(day7)
        for mode,win in [('short',1),('medium',4),('ultra',1)]:
            page.locator('#mode').select_option(mode)
            assert page.locator('#date').input_value()==day7
            assert not page.locator('#snapshot-empty').is_visible()
            assert page.locator('#tbl tbody tr[data-id]').count()==7
        assert not errors,errors
        browser.close()
