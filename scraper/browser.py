"""
Browser Manager
Handles Selenium WebDriver setup and common browser operations
"""
import os
import time
import logging
from typing import Optional, List, Dict, Any
from datetime import datetime

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.common.action_chains import ActionChains
from selenium.webdriver.chrome.service import Service
from selenium.common.exceptions import (
    TimeoutException, NoSuchElementException, 
    StaleElementReferenceException, ElementNotInteractableException
)

try:
    from webdriver_manager.chrome import ChromeDriverManager
    WEBDRIVER_MANAGER_AVAILABLE = True
except ImportError:
    WEBDRIVER_MANAGER_AVAILABLE = False

logger = logging.getLogger(__name__)


class BrowserManager:
    """
    Manages the Selenium WebDriver and provides utility methods
    for common browser operations.
    
    Features:
    - Automatic driver setup and teardown
    - Screenshot capture
    - Cookie handling
    - Safe element interactions
    - Page state monitoring
    """
    
    def __init__(self, 
                 headless: bool = False, 
                 timeout: int = 20,
                 screenshots_dir: str = "screenshots"):
        """
        Initialize the browser manager.
        
        Args:
            headless: Run browser in headless mode
            timeout: Default wait timeout in seconds
            screenshots_dir: Directory for saving screenshots
        """
        self.headless = headless
        self.timeout = timeout
        self.screenshots_dir = screenshots_dir
        
        self.driver: Optional[webdriver.Chrome] = None
        self.wait: Optional[WebDriverWait] = None
        
        # Ensure screenshots directory exists
        os.makedirs(screenshots_dir, exist_ok=True)
    
    def start(self) -> webdriver.Chrome:
        """Start the browser and return the driver"""
        if self.driver:
            logger.warning("Browser already running, returning existing driver")
            return self.driver
        
        logger.info("Starting browser...")
        
        options = webdriver.ChromeOptions()
        
        if self.headless:
            options.add_argument('--headless')
        
        # Standard options for stability
        options.add_argument('--no-sandbox')
        options.add_argument('--disable-dev-shm-usage')
        options.add_argument('--disable-blink-features=AutomationControlled')
        options.add_argument('--disable-extensions')
        options.add_argument('--disable-gpu')
        options.add_argument('--window-size=1920,1080')
        
        # Avoid detection
        options.add_experimental_option("excludeSwitches", ["enable-automation"])
        options.add_experimental_option('useAutomationExtension', False)
        
        # Create driver
        if WEBDRIVER_MANAGER_AVAILABLE:
            service = Service(ChromeDriverManager().install())
            self.driver = webdriver.Chrome(service=service, options=options)
        else:
            self.driver = webdriver.Chrome(options=options)
        
        # Set timeouts
        self.driver.implicitly_wait(5)
        self.driver.set_page_load_timeout(30)
        
        # Create wait object
        self.wait = WebDriverWait(self.driver, self.timeout)
        
        logger.info("✓ Browser started successfully")
        return self.driver
    
    def stop(self):
        """Stop the browser"""
        if self.driver:
            logger.info("Stopping browser...")
            self.driver.quit()
            self.driver = None
            self.wait = None
    
    def navigate(self, url: str) -> bool:
        """
        Navigate to a URL.
        
        Args:
            url: URL to navigate to
            
        Returns:
            True if navigation succeeded
        """
        try:
            logger.info(f"Navigating to: {url}")
            self.driver.get(url)
            time.sleep(2)  # Allow page to settle
            return True
        except Exception as e:
            logger.error(f"Navigation failed: {e}")
            return False
    
    def get_current_url(self) -> str:
        """Get current page URL"""
        return self.driver.current_url if self.driver else ""
    
    def get_page_source(self) -> str:
        """Get current page HTML source"""
        return self.driver.page_source if self.driver else ""
    
    def screenshot(self, name: Optional[str] = None) -> str:
        """
        Capture a screenshot.
        
        Args:
            name: Optional name for the screenshot
            
        Returns:
            Path to the saved screenshot
        """
        if not self.driver:
            return ""
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{name}_{timestamp}.png" if name else f"screenshot_{timestamp}.png"
        filepath = os.path.join(self.screenshots_dir, filename)
        
        self.driver.save_screenshot(filepath)
        logger.info(f"Screenshot saved: {filepath}")
        return filepath
    
    def accept_cookies(self) -> bool:
        """Try to accept cookie consent banners"""
        cookie_selectors = [
            "//button[contains(., 'Accept all')]",
            "//button[contains(., 'Accept cookies')]",
            "//button[contains(., 'Accept')]",
            "//button[contains(., 'I agree')]",
            "//a[contains(., 'Accept')]",
            ".cookie-accept",
            "#accept-cookies"
        ]
        
        for selector in cookie_selectors:
            try:
                if selector.startswith("//"):
                    btn = self.driver.find_element(By.XPATH, selector)
                else:
                    btn = self.driver.find_element(By.CSS_SELECTOR, selector)
                
                if btn.is_displayed():
                    btn.click()
                    logger.info("✓ Accepted cookies")
                    time.sleep(1)
                    return True
            except:
                continue
        
        return False
    
    def find_element_safe(self, by: By, value: str, timeout: int = None) -> Optional[Any]:
        """
        Safely find an element with retry logic.
        
        Args:
            by: Locator type (By.ID, By.XPATH, etc.)
            value: Locator value
            timeout: Custom timeout (uses default if None)
            
        Returns:
            WebElement or None
        """
        timeout = timeout or self.timeout
        
        try:
            element = WebDriverWait(self.driver, timeout).until(
                EC.presence_of_element_located((by, value))
            )
            return element
        except (TimeoutException, NoSuchElementException):
            return None
    
    def find_elements_safe(self, by: By, value: str) -> List[Any]:
        """Safely find multiple elements"""
        try:
            return self.driver.find_elements(by, value)
        except:
            return []
    
    def click_safe(self, element, use_js: bool = False) -> bool:
        """
        Safely click an element with retry and fallback.
        
        Args:
            element: WebElement to click
            use_js: Force JavaScript click
            
        Returns:
            True if click succeeded
        """
        try:
            # Check if element is enabled first
            if not element.is_enabled():
                logger.debug("Element is disabled, skipping click")
                return False
            
            # Scroll into view
            self.driver.execute_script(
                "arguments[0].scrollIntoView({block: 'center', behavior: 'smooth'});", 
                element
            )
            time.sleep(0.3)
            
            if use_js:
                self.driver.execute_script("arguments[0].click();", element)
            else:
                try:
                    element.click()
                except ElementNotInteractableException:
                    # Fallback to JS click
                    self.driver.execute_script("arguments[0].click();", element)
            
            return True
            
        except StaleElementReferenceException:
            logger.debug("Element became stale during click")
            return False
        except Exception as e:
            # Use debug level to reduce noise
            logger.debug(f"Click failed: {str(e)[:100]}")
            return False
    
    def type_safe(self, element, text: str, clear_first: bool = True) -> bool:
        """
        Safely type text into an element.
        
        Args:
            element: WebElement to type into
            text: Text to type
            clear_first: Whether to clear the field first
            
        Returns:
            True if typing succeeded
        """
        try:
            # Scroll and click
            self.driver.execute_script(
                "arguments[0].scrollIntoView({block: 'center'});", 
                element
            )
            time.sleep(0.2)
            element.click()
            
            if clear_first:
                element.clear()
                # Also try Ctrl+A, Delete for stubborn fields
                element.send_keys(Keys.CONTROL + "a")
                element.send_keys(Keys.DELETE)
            
            element.send_keys(str(text))
            return True
            
        except Exception as e:
            logger.error(f"Typing failed: {e}")
            return False
    
    def wait_for_element(self, by: By, value: str, 
                        condition: str = "presence",
                        timeout: int = None) -> Optional[Any]:
        """
        Wait for an element with specified condition.
        
        Args:
            by: Locator type
            value: Locator value
            condition: One of "presence", "visible", "clickable"
            timeout: Custom timeout
            
        Returns:
            WebElement or None
        """
        timeout = timeout or self.timeout
        
        conditions_map = {
            "presence": EC.presence_of_element_located,
            "visible": EC.visibility_of_element_located,
            "clickable": EC.element_to_be_clickable
        }
        
        ec = conditions_map.get(condition, EC.presence_of_element_located)
        
        try:
            return WebDriverWait(self.driver, timeout).until(ec((by, value)))
        except TimeoutException:
            return None
    
    def wait_for_page_load(self, timeout: int = 10) -> bool:
        """Wait for page to finish loading"""
        try:
            WebDriverWait(self.driver, timeout).until(
                lambda d: d.execute_script("return document.readyState") == "complete"
            )
            return True
        except TimeoutException:
            return False
    
    def execute_script(self, script: str, *args) -> Any:
        """Execute JavaScript in the browser"""
        return self.driver.execute_script(script, *args)
    
    def get_element_info(self, element) -> Dict[str, Any]:
        """
        Extract comprehensive information about an element.
        
        Args:
            element: WebElement to analyze
            
        Returns:
            Dictionary with element information
        """
        try:
            return {
                "tag_name": element.tag_name,
                "id": element.get_attribute("id") or "",
                "name": element.get_attribute("name") or "",
                "type": element.get_attribute("type") or "",
                "classes": element.get_attribute("class") or "",
                "value": element.get_attribute("value") or "",
                "placeholder": element.get_attribute("placeholder") or "",
                "required": element.get_attribute("required") is not None,
                "disabled": not element.is_enabled(),
                "visible": element.is_displayed(),
                "text": element.text,
                "location": element.location,
                "size": element.size
            }
        except StaleElementReferenceException:
            return {"error": "stale_element"}
        except Exception as e:
            return {"error": str(e)}
    
    def get_parent_html(self, element, levels: int = 2) -> str:
        """Get HTML of parent elements"""
        try:
            script = f"""
                var el = arguments[0];
                for (var i = 0; i < {levels}; i++) {{
                    if (el.parentElement) el = el.parentElement;
                }}
                return el.outerHTML;
            """
            return self.driver.execute_script(script, element) or ""
        except:
            return ""
    
    def get_container_text(self, element) -> str:
        """Get text from the element's container"""
        try:
            script = """
                var el = arguments[0];
                var container = el.closest('.field, .form-group, tr, td, .segment');
                return container ? container.innerText : el.parentElement.innerText;
            """
            return self.driver.execute_script(script, element) or ""
        except:
            return ""
    
    def is_element_in_viewport(self, element) -> bool:
        """Check if element is visible in viewport"""
        try:
            script = """
                var rect = arguments[0].getBoundingClientRect();
                return (
                    rect.top >= 0 &&
                    rect.left >= 0 &&
                    rect.bottom <= (window.innerHeight || document.documentElement.clientHeight) &&
                    rect.right <= (window.innerWidth || document.documentElement.clientWidth)
                );
            """
            return self.driver.execute_script(script, element)
        except:
            return False

