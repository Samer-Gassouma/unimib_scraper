"""
Form Handler
Handles form interactions with intelligent filling strategies
"""
import logging
import time
import re
from typing import Dict, Any, Optional, List, Tuple
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.common.action_chains import ActionChains
from selenium.webdriver.support.ui import Select
from selenium.common.exceptions import (
    StaleElementReferenceException, 
    ElementNotInteractableException,
    NoSuchElementException
)

logger = logging.getLogger(__name__)


class FormHandler:
    """
    Handles form interactions with support for various field types
    including Semantic UI components.
    
    Features:
    - Smart field filling based on field type
    - Semantic UI dropdown handling
    - Date picker navigation
    - Checkbox/radio handling
    - Error detection and recovery
    """
    
    def __init__(self, browser):
        """
        Initialize the form handler.
        
        Args:
            browser: BrowserManager instance
        """
        self.browser = browser
        self.driver = browser.driver
    
    def fill_text_field(self, element, value: str, clear_first: bool = True) -> bool:
        """
        Fill a text input field.
        
        Args:
            element: WebElement to fill
            value: Value to enter
            clear_first: Whether to clear the field first
            
        Returns:
            True if successful
        """
        try:
            self.browser.click_safe(element)
            time.sleep(0.1)
            
            if clear_first:
                element.clear()
                # Extra clear for stubborn fields
                element.send_keys(Keys.CONTROL + "a")
                element.send_keys(Keys.DELETE)
                time.sleep(0.1)
            
            element.send_keys(str(value))
            
            # Trigger change event
            self.driver.execute_script(
                "arguments[0].dispatchEvent(new Event('change', { bubbles: true }));",
                element
            )
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to fill text field: {e}")
            return False
    
    def fill_semantic_dropdown(self, container, value: str) -> bool:
        """
        Fill a Semantic UI dropdown.
        
        Args:
            container: The dropdown container element
            value: Value to select
            
        Returns:
            True if successful
        """
        try:
            value_lower = str(value).lower()
            
            # Find the dropdown element
            dropdown = None
            if 'dropdown' in (container.get_attribute('class') or ''):
                dropdown = container
            else:
                dropdowns = container.find_elements(By.CSS_SELECTOR, ".ui.dropdown")
                dropdown = dropdowns[0] if dropdowns else None
            
            if not dropdown:
                logger.warning("Could not find dropdown element")
                return False
            
            # Click to open
            self.browser.click_safe(dropdown, use_js=True)
            time.sleep(0.5)
            
            # Find search input if exists
            search_inputs = dropdown.find_elements(By.CSS_SELECTOR, "input.search")
            if search_inputs:
                search_input = search_inputs[0]
                search_input.clear()
                search_input.send_keys(value)
                time.sleep(0.7)
            
            # Find and click matching option
            time.sleep(0.3)
            menu = dropdown.find_elements(By.CSS_SELECTOR, ".menu.visible, .menu")
            
            if menu:
                options = menu[0].find_elements(
                    By.CSS_SELECTOR, 
                    ".item:not(.filtered):not(.disabled)"
                )
                
                # Strategy 1: Exact match
                for opt in options:
                    if opt.text.strip().lower() == value_lower:
                        self.browser.click_safe(opt, use_js=True)
                        time.sleep(0.3)
                        return True
                
                # Strategy 2: Value contained in option
                for opt in options:
                    if value_lower in opt.text.strip().lower():
                        self.browser.click_safe(opt, use_js=True)
                        time.sleep(0.3)
                        return True
                
                # Strategy 3: Option text contained in value
                for opt in options:
                    opt_text = opt.text.strip().lower()
                    if opt_text and opt_text in value_lower:
                        self.browser.click_safe(opt, use_js=True)
                        time.sleep(0.3)
                        return True
                
                # Strategy 4: First word match
                value_first = value_lower.split()[0] if value_lower.split() else value_lower
                for opt in options:
                    if value_first in opt.text.strip().lower():
                        self.browser.click_safe(opt, use_js=True)
                        time.sleep(0.3)
                        return True
                
                # Strategy 5: Take first available option after search
                if options and search_inputs:
                    self.browser.click_safe(options[0], use_js=True)
                    time.sleep(0.3)
                    return True
            
            # Close dropdown if nothing selected
            ActionChains(self.driver).send_keys(Keys.ESCAPE).perform()
            return False
            
        except Exception as e:
            logger.error(f"Failed to fill semantic dropdown: {e}")
            try:
                ActionChains(self.driver).send_keys(Keys.ESCAPE).perform()
            except:
                pass
            return False
    
    def fill_native_select(self, element, value: str) -> bool:
        """
        Fill a native HTML select element.
        
        Args:
            element: Select WebElement
            value: Value to select
            
        Returns:
            True if successful
        """
        try:
            select = Select(element)
            
            # Try select by visible text
            try:
                select.select_by_visible_text(str(value))
                return True
            except:
                pass
            
            # Try select by value
            try:
                select.select_by_value(str(value))
                return True
            except:
                pass
            
            # Try partial match
            value_lower = str(value).lower()
            for option in select.options:
                if value_lower in option.text.lower():
                    select.select_by_visible_text(option.text)
                    return True
            
            return False
            
        except Exception as e:
            logger.error(f"Failed to fill native select: {e}")
            return False
    
    def fill_date_picker(self, element, date_value: str) -> bool:
        """
        Fill a date picker field (supports multi-step pickers).
        
        Args:
            element: Input element for the date
            date_value: Date in YYYY-MM-DD format
            
        Returns:
            True if successful
        """
        try:
            # Parse date
            date_str = str(date_value).strip()
            year, month, day = None, None, None
            
            # Parse YYYY-MM-DD
            match = re.match(r'^(\d{4})-(\d{1,2})-(\d{1,2})$', date_str)
            if match:
                year, month, day = match.groups()
                month = int(month)
                day = int(day)
            else:
                # Try YYYY-MM
                match = re.match(r'^(\d{4})-(\d{1,2})$', date_str)
                if match:
                    year, month = match.groups()
                    month = int(month)
                    day = 15
                else:
                    # Just year
                    match = re.match(r'^(\d{4})$', date_str)
                    if match:
                        year = match.group(1)
                        # For year-only, just type it
                        return self.fill_text_field(element, year)
            
            if not year:
                return self.fill_text_field(element, date_str)
            
            # Format the date
            formatted_date = f"{year}-{str(month).zfill(2)}-{str(day).zfill(2)}"
            
            # STRATEGY 1: Try direct input first (most reliable)
            try:
                self.browser.click_safe(element)
                time.sleep(0.2)
                element.clear()
                element.send_keys(formatted_date)
                element.send_keys(Keys.TAB)  # Trigger validation
                time.sleep(0.3)
                
                # Check if value was accepted
                new_value = element.get_attribute('value')
                if new_value and len(new_value) >= 4:
                    return True
            except:
                pass
            
            # STRATEGY 2: Try clicking to open picker
            try:
                self.browser.click_safe(element)
                time.sleep(0.5)
                
                # Check if a picker appeared
                pickers = self.driver.find_elements(
                    By.CSS_SELECTOR, 
                    ".picker:not(.a-picker-container), .datepicker, .calendar, .ui.calendar"
                )
                
                visible_pickers = [p for p in pickers if p.is_displayed()]
                
                if visible_pickers:
                    # Multi-step picker flow
                    if self._navigate_date_picker(year, month, day):
                        return True
            except:
                pass
            
            # STRATEGY 3: Final fallback - just type the date
            return self.fill_text_field(element, formatted_date)
                
        except Exception as e:
            logger.debug(f"Date picker fill: {e}")
            # Fallback: try direct input
            try:
                return self.fill_text_field(element, str(date_value))
            except:
                return False
    
    def _navigate_date_picker(self, year: str, month: int, day: int) -> bool:
        """Navigate a multi-step date picker (year → month → day)"""
        month_names = ['', 'Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                      'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
        
        try:
            # Step 1: Select Year
            year_selected = False
            for _ in range(5):  # Reduced iterations
                year_opts = self.driver.find_elements(
                    By.CSS_SELECTOR,
                    ".picker td, .datepicker td, .calendar td, [class*='picker'] td"
                )
                
                for opt in year_opts:
                    try:
                        if opt.text.strip() == str(year) and opt.is_displayed():
                            self.browser.click_safe(opt, use_js=True)
                            year_selected = True
                            time.sleep(0.4)
                            break
                    except:
                        continue
                
                if year_selected:
                    break
                
                # Navigate backwards - only if button is enabled
                prev_btns = self.driver.find_elements(
                    By.CSS_SELECTOR,
                    ".prev:not([disabled]), [class*='prev']:not([disabled]), button[aria-label*='Previous']:not([disabled])"
                )
                clickable_btn = None
                for btn in prev_btns:
                    try:
                        if btn.is_displayed() and btn.is_enabled() and 'disabled' not in (btn.get_attribute('class') or ''):
                            clickable_btn = btn
                            break
                    except:
                        continue
                
                if clickable_btn:
                    try:
                        self.browser.click_safe(clickable_btn, use_js=True)
                        time.sleep(0.3)
                    except:
                        break  # Stop if we can't navigate
                else:
                    break  # No more navigation possible
            
            if not year_selected:
                logger.debug(f"Could not select year {year} via picker")
                return False
            
            # Step 2: Select Month
            time.sleep(0.3)
            month_opts = self.driver.find_elements(
                By.CSS_SELECTOR,
                ".picker td, .datepicker td, .calendar td"
            )
            
            target_month = month_names[month]
            for opt in month_opts:
                try:
                    if opt.text.strip().lower() == target_month.lower() and opt.is_displayed():
                        self.browser.click_safe(opt, use_js=True)
                        time.sleep(0.4)
                        break
                except:
                    continue
            
            # Step 3: Select Day
            time.sleep(0.3)
            day_opts = self.driver.find_elements(
                By.CSS_SELECTOR,
                ".picker td:not(.disabled), .datepicker td:not(.disabled)"
            )
            
            for opt in day_opts:
                try:
                    if opt.text.strip() == str(day) and opt.is_displayed():
                        self.browser.click_safe(opt, use_js=True)
                        time.sleep(0.3)
                        break
                except:
                    continue
            
            # Close picker
            ActionChains(self.driver).send_keys(Keys.ESCAPE).perform()
            return True
            
        except Exception as e:
            logger.debug(f"Date picker navigation: {e}")
            try:
                ActionChains(self.driver).send_keys(Keys.ESCAPE).perform()
            except:
                pass
            return False
    
    def fill_checkbox(self, element, should_check: bool) -> bool:
        """
        Set checkbox state.
        
        Args:
            element: Checkbox WebElement
            should_check: Whether it should be checked
            
        Returns:
            True if successful
        """
        try:
            is_checked = element.is_selected()
            
            if should_check != is_checked:
                self.browser.click_safe(element, use_js=True)
                time.sleep(0.2)
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to set checkbox: {e}")
            return False
    
    def fill_radio(self, name: str, value: str) -> bool:
        """
        Select a radio button by name and value.
        
        Args:
            name: Radio button group name
            value: Value to select
            
        Returns:
            True if successful
        """
        try:
            radios = self.driver.find_elements(
                By.CSS_SELECTOR, 
                f"input[type='radio'][name='{name}']"
            )
            
            value_lower = str(value).lower()
            
            for radio in radios:
                radio_value = radio.get_attribute('value') or ''
                
                # Check by value
                if radio_value.lower() == value_lower:
                    self.browser.click_safe(radio, use_js=True)
                    return True
                
                # Check by label
                radio_id = radio.get_attribute('id')
                if radio_id:
                    labels = self.driver.find_elements(
                        By.CSS_SELECTOR, 
                        f"label[for='{radio_id}']"
                    )
                    for label in labels:
                        if value_lower in label.text.lower():
                            self.browser.click_safe(radio, use_js=True)
                            return True
            
            return False
            
        except Exception as e:
            logger.error(f"Failed to select radio: {e}")
            return False
    
    def fill_field_smart(self, field_info: Dict[str, Any], value: Any) -> Tuple[bool, Optional[str]]:
        """
        Smart field filling based on detected field type.
        
        Args:
            field_info: Field information dictionary from ElementDetector
            value: Value to fill
            
        Returns:
            (success, error_message) tuple
        """
        element = field_info.get('element')
        container = field_info.get('container')
        tag_name = field_info.get('tag_name', '')
        input_type = field_info.get('type', '')
        classes = field_info.get('classes', '')
        parent_html = field_info.get('parent_html', '')
        label = field_info.get('label', '')
        
        try:
            # Format value based on label context
            formatted_value = self._format_value_for_field(value, label, input_type)
            
            # Determine field type and fill
            
            # Check for Semantic UI dropdown
            if 'search' in classes.lower() and 'dropdown' in parent_html.lower():
                if container:
                    success = self.fill_semantic_dropdown(container, formatted_value)
                else:
                    # Try to find dropdown ancestor
                    try:
                        dropdown = element.find_element(By.XPATH, "./ancestor::div[contains(@class, 'dropdown')]")
                        success = self.fill_semantic_dropdown(dropdown, formatted_value)
                    except:
                        success = self.fill_text_field(element, formatted_value)
                return success, None if success else "Dropdown fill failed"
            
            # Native select
            if tag_name == 'select':
                success = self.fill_native_select(element, formatted_value)
                return success, None if success else "Select fill failed"
            
            # Date picker
            if 'date' in classes.lower() or 'calendar' in parent_html.lower() or input_type == 'date':
                success = self.fill_date_picker(element, formatted_value)
                return success, None if success else "Date fill failed"
            
            # Checkbox
            if input_type == 'checkbox':
                should_check = str(value).lower() in ['true', 'yes', '1', 'checked']
                success = self.fill_checkbox(element, should_check)
                return success, None if success else "Checkbox fill failed"
            
            # Radio
            if input_type == 'radio':
                name = field_info.get('name', '')
                if name:
                    success = self.fill_radio(name, formatted_value)
                    return success, None if success else "Radio fill failed"
            
            # Textarea
            if tag_name == 'textarea':
                success = self.fill_text_field(element, formatted_value)
                return success, None if success else "Textarea fill failed"
            
            # Regular text input (default)
            success = self.fill_text_field(element, formatted_value)
            return success, None if success else "Text fill failed"
            
        except StaleElementReferenceException:
            return False, "Element became stale"
        except ElementNotInteractableException:
            return False, "Element not interactable"
        except Exception as e:
            return False, str(e)
    
    def _format_value_for_field(self, value: Any, label: str, input_type: str) -> str:
        """Format a value based on field context"""
        value_str = str(value).strip()
        label_lower = label.lower()
        
        # Date fields
        date_keywords = ['date', 'birth', 'expiry', 'issue', 'graduation']
        if any(kw in label_lower for kw in date_keywords) or input_type == 'date':
            # Ensure YYYY-MM-DD format
            if re.match(r'^\d{4}-\d{2}-\d{2}$', value_str):
                return value_str
            
            # Convert other formats
            for pattern, converter in [
                (r'^(\d{1,2})/(\d{1,2})/(\d{4})$', 
                 lambda m: f"{m.group(3)}-{m.group(1).zfill(2)}-{m.group(2).zfill(2)}"),
                (r'^(\d{4})-(\d{1,2})$', 
                 lambda m: f"{m.group(1)}-{m.group(2).zfill(2)}-15"),
            ]:
                match = re.match(pattern, value_str)
                if match:
                    return converter(match)
        
        # Year-only fields
        if 'year' in label_lower:
            match = re.match(r'(\d{4})', value_str)
            if match:
                return match.group(1)
        
        return value_str
    
    def click_save_button(self) -> bool:
        """Find and click the save button"""
        selectors = [
            "//button[contains(text(), 'Save')]",
            "//button[contains(text(), 'save')]",
            "//button[@type='submit']",
            "//input[@type='submit']",
            "//button[contains(@class, 'primary')]",
            "//button[contains(@class, 'positive')]",
            "//button[contains(text(), 'Submit')]",
            "//button[contains(text(), 'Next')]"
        ]
        
        for selector in selectors:
            try:
                buttons = self.driver.find_elements(By.XPATH, selector)
                for btn in buttons:
                    if btn.is_displayed() and btn.is_enabled():
                        self.browser.click_safe(btn)
                        logger.info(f"Clicked save button: {btn.text or 'Save'}")
                        time.sleep(2)
                        return True
            except:
                continue
        
        logger.warning("No save button found")
        return False
    
    def check_for_errors(self) -> List[Dict[str, str]]:
        """Check for validation errors on the page"""
        errors = []
        
        # Find error containers
        error_containers = self.driver.find_elements(
            By.CSS_SELECTOR,
            ".field.error, .form-group.has-error, .ui.error.message"
        )
        
        for container in error_containers:
            try:
                if not container.is_displayed():
                    continue
                
                # Get field label
                label = ""
                labels = container.find_elements(By.CSS_SELECTOR, "label")
                if labels:
                    label = labels[0].text.strip()
                
                # Get error message
                msg = ""
                for sel in ['.error-message', '.help-block', '.pointing.label']:
                    msgs = container.find_elements(By.CSS_SELECTOR, sel)
                    if msgs:
                        msg = msgs[0].text.strip()
                        break
                
                if not msg:
                    msg = "Validation error"
                
                errors.append({
                    'field': label,
                    'message': msg,
                    'container': container
                })
                
            except:
                continue
        
        return errors

