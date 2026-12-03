from pathlib import Path
import os
from playwright.sync_api import sync_playwright
ROOT=Path(__file__).parent
with sync_playwright() as p:
    browser=p.chromium.launch(executable_path=os.environ.get('CHROMIUM_PATH','/usr/bin/chromium'),headless=True,args=['--no-sandbox'])
    for folder in sorted(ROOT.glob('0*')):
        page=browser.new_page(viewport={'width':1360,'height':1000},device_scale_factor=1)
        errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
        page.set_content((folder/'index.html').read_text())
        page.locator('#solution svg').wait_for();page.locator('#diag svg').wait_for()
        if folder.name.startswith('01'):
            page.locator('#mode').select_option('loss');assert 'loss' in page.locator('#diag svg').get_attribute('aria-label')
            page.locator('#pos').evaluate('(e)=>{e.value=100;e.dispatchEvent(new Event("input"))}');assert '0.200' in page.locator('#poslabel').inner_text()
            page.locator('#mode').select_option('error')
        else:
            page.locator('#case').select_option(index=2);page.locator('#model').select_option('ridge');page.locator('#time').evaluate('(e)=>{e.value=10;e.dispatchEvent(new Event("input"))}');assert '0.33' in page.locator('#tlabel').inner_text()
            page.locator('#play').click();page.wait_for_timeout(360);page.locator('#play').click();assert page.locator('#tlabel').inner_text()!='0.33';page.locator('#model').select_option('extra_trees')
        assert not errors,errors
        page.screenshot(path=str(folder/'preview.png'),full_page=True)
        page.set_viewport_size({'width':390,'height':844});assert page.evaluate('document.documentElement.scrollWidth <= innerWidth+1');page.close();print('PASS',folder.name)
    browser.close()
