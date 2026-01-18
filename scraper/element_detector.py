"""
Element Detector
Dynamically discovers and analyzes form elements on the page
"""
import logging
import re
from typing import List, Dict, Any, Optional, Tuple
from selenium.webdriver.common.by import By
from selenium.common.exceptions import StaleElementReferenceException

logger = logging.getLogger(__name__)


class ElementDetector:
    """
    Detects and analyzes form elements on web pages.
    
    Features:
    - Tab/section discovery
    - Form field detection with metadata
    - Required field identification
    - Error field detection
    - Dropdown option extraction
    """
    
    def __init__(self, browser):
        """
        Initialize the element detector.
        
        Args:
            browser: BrowserManager instance
        """
        self.browser = browser
        self.driver = browser.driver
    
    def discover_tabs(self) -> List[Dict[str, Any]]:
        """
        Discover all navigation tabs on the page.
        
        Returns:
            List of tab information dictionaries
        """
        tabs = []
        seen_texts = set()
        
        # Tab selectors to try
        selectors = [
            "a.item[href*='/section/']",
            "button.item[data-tab]",
            ".menu a.item",
            "a[href*='/application/edit/']",
            ".tabular.menu .item",
            "nav .nav-item a"
        ]
        
        for selector in selectors:
            try:
                elements = self.driver.find_elements(By.CSS_SELECTOR, selector)
                
                for elem in elements:
                    try:
                        if not elem.is_displayed():
                            continue
                        
                        text = elem.text.strip()
                        if not text or len(text) < 2 or text in seen_texts:
                            continue
                        
                        seen_texts.add(text)
                        
                        # Check for required indicator
                        parent = elem.find_element(By.XPATH, "./..")
                        has_required = bool(
                            parent.find_elements(By.CSS_SELECTOR, "i.asterisk, .required") or
                            '*' in parent.get_attribute('innerHTML')
                        )
                        
                        tabs.append({
                            'element': elem,
                            'text': text,
                            'href': elem.get_attribute('href') or '',
                            'required': has_required,
                            'active': 'active' in (elem.get_attribute('class') or '')
                        })
                        
                    except StaleElementReferenceException:
                        continue
                    except Exception as e:
                        logger.debug(f"Error processing tab element: {e}")
                        continue
                        
            except Exception as e:
                logger.debug(f"Error with selector {selector}: {e}")
                continue
        
        logger.info(f"Discovered {len(tabs)} tabs")
        return tabs
    
    def discover_form_fields(self, container=None) -> List[Dict[str, Any]]:
        """
        Discover all form fields in a container or page.
        
        Args:
            container: Optional WebElement to search within
            
        Returns:
            List of field information dictionaries
        """
        fields = []
        search_root = container or self.driver
        
        # Find all field containers
        field_containers = search_root.find_elements(
            By.CSS_SELECTOR, 
            ".field, .form-group, tr, .form-field"
        )
        
        for container in field_containers:
            try:
                field_info = self._analyze_field_container(container)
                if field_info:
                    fields.append(field_info)
            except StaleElementReferenceException:
                continue
            except Exception as e:
                logger.debug(f"Error analyzing field container: {e}")
                continue
        
        # Also find orphan inputs not in containers
        orphan_inputs = search_root.find_elements(
            By.CSS_SELECTOR,
            "input:not(.field input):not(.form-group input), select:not(.field select), textarea:not(.field textarea)"
        )
        
        for inp in orphan_inputs:
            try:
                if not inp.is_displayed():
                    continue
                
                inp_type = inp.get_attribute('type')
                if inp_type in ['hidden', 'submit', 'button']:
                    continue
                
                field_info = self._analyze_standalone_input(inp)
                if field_info:
                    fields.append(field_info)
                    
            except Exception:
                continue
        
        logger.info(f"Discovered {len(fields)} form fields")
        return fields
    
    def _analyze_field_container(self, container) -> Optional[Dict[str, Any]]:
        """Analyze a field container and extract field information"""
        # Check if required
        is_required = self._check_required(container)
        
        # Get label
        label_text = self._get_label_text(container)
        
        # Find the main input element
        inputs = container.find_elements(
            By.CSS_SELECTOR, 
            "input:not([type='hidden']), select, textarea"
        )
        
        for inp in inputs:
            try:
                if not inp.is_displayed():
                    continue
                
                inp_type = inp.get_attribute('type') or inp.tag_name
                if inp_type in ['hidden', 'submit', 'button']:
                    continue
                
                # Build field info
                field_info = self.browser.get_element_info(inp)
                field_info.update({
                    'element': inp,
                    'container': container,
                    'label': label_text or field_info.get('placeholder') or field_info.get('name', ''),
                    'required': is_required,
                    'parent_html': self.browser.get_parent_html(inp),
                    'container_text': self.browser.get_container_text(inp),
                    'has_error': 'error' in (container.get_attribute('class') or '').lower()
                })
                
                # Get options for dropdowns
                if inp.tag_name == 'select':
                    field_info['options'] = self._get_select_options(inp)
                elif 'dropdown' in (container.get_attribute('class') or '').lower():
                    field_info['options'] = self._get_semantic_dropdown_options(container)
                
                return field_info
                
            except StaleElementReferenceException:
                continue
        
        return None
    
    def _analyze_standalone_input(self, inp) -> Optional[Dict[str, Any]]:
        """Analyze an input element not in a standard container"""
        try:
            field_info = self.browser.get_element_info(inp)
            
            # Try to find associated label
            inp_id = field_info.get('id')
            label_text = ""
            
            if inp_id:
                labels = self.driver.find_elements(By.CSS_SELECTOR, f"label[for='{inp_id}']")
                if labels:
                    label_text = labels[0].text.strip()
            
            if not label_text:
                label_text = field_info.get('placeholder') or field_info.get('name', '')
            
            field_info.update({
                'element': inp,
                'container': None,
                'label': label_text,
                'required': inp.get_attribute('required') is not None,
                'parent_html': self.browser.get_parent_html(inp),
                'container_text': '',
                'has_error': False
            })
            
            if inp.tag_name == 'select':
                field_info['options'] = self._get_select_options(inp)
            
            return field_info
            
        except Exception as e:
            logger.debug(f"Error analyzing standalone input: {e}")
            return None
    
    def _check_required(self, container) -> bool:
        """Check if a field container is marked as required"""
        # Check for required class
        classes = container.get_attribute('class') or ''
        if 'required' in classes.lower():
            return True
        
        # Check for asterisk
        inner_html = container.get_attribute('innerHTML') or ''
        if '*' in inner_html:
            return True
        
        # Check for required attribute on inputs
        inputs = container.find_elements(By.CSS_SELECTOR, "input, select, textarea")
        for inp in inputs:
            if inp.get_attribute('required'):
                return True
        
        # Check for required icon (Semantic UI)
        if container.find_elements(By.CSS_SELECTOR, "i.asterisk.icon"):
            return True
        
        return False
    
    def _get_label_text(self, container) -> str:
        """Extract label text from a field container"""
        # Try direct label
        labels = container.find_elements(By.CSS_SELECTOR, "label")
        for label in labels:
            text = label.text.strip()
            # Remove asterisk and clean
            text = re.sub(r'\s*\*\s*', '', text).strip()
            if text:
                return text
        
        # Try header elements
        for selector in ['h4', 'h5', '.header', '.label']:
            elems = container.find_elements(By.CSS_SELECTOR, selector)
            for elem in elems:
                text = elem.text.strip()
                if text:
                    return text
        
        # Get first line of container text
        container_text = container.text.strip()
        if container_text:
            first_line = container_text.split('\n')[0].strip()
            # Remove asterisk
            first_line = re.sub(r'\s*\*\s*', '', first_line).strip()
            return first_line
        
        return ""
    
    def _get_select_options(self, select_element) -> List[str]:
        """Get options from a select element"""
        options = []
        try:
            option_elements = select_element.find_elements(By.TAG_NAME, "option")
            for opt in option_elements:
                text = opt.text.strip()
                if text and text.lower() not in ['select', 'choose', '--', '']:
                    options.append(text)
        except Exception:
            pass
        return options
    
    def _get_semantic_dropdown_options(self, container) -> List[str]:
        """Get options from a Semantic UI dropdown"""
        options = []
        try:
            menu = container.find_elements(By.CSS_SELECTOR, ".menu .item")
            for item in menu:
                text = item.text.strip()
                if text:
                    options.append(text)
        except Exception:
            pass
        return options
    
    def find_error_fields(self, container=None) -> List[Dict[str, Any]]:
        """
        Find all fields with validation errors.
        
        Args:
            container: Optional container to search within
            
        Returns:
            List of field info dictionaries for error fields
        """
        search_root = container or self.driver
        error_fields = []
        
        # Find fields with error class
        error_containers = search_root.find_elements(
            By.CSS_SELECTOR, 
            ".field.error, .form-group.has-error, .has-error"
        )
        
        for container in error_containers:
            try:
                if not container.is_displayed():
                    continue
                
                field_info = self._analyze_field_container(container)
                if field_info:
                    # Try to get error message
                    error_msg = ""
                    for selector in ['.error-message', '.help-block', '.ui.pointing.label']:
                        msgs = container.find_elements(By.CSS_SELECTOR, selector)
                        if msgs:
                            error_msg = msgs[0].text.strip()
                            break
                    
                    field_info['error_message'] = error_msg
                    error_fields.append(field_info)
                    
            except Exception as e:
                logger.debug(f"Error analyzing error field: {e}")
                continue
        
        logger.info(f"Found {len(error_fields)} fields with errors")
        return error_fields
    
    def find_save_button(self) -> Optional[Any]:
        """Find the save/submit button on the current form"""
        selectors = [
            "button[type='submit']",
            "input[type='submit']",
            "button:contains('Save')",
            "button.primary",
            "button.positive",
            "button.success",
            ".btn-primary",
            "//button[contains(text(), 'Save')]",
            "//button[contains(text(), 'Submit')]",
            "//button[contains(text(), 'Next')]"
        ]
        
        for selector in selectors:
            try:
                if selector.startswith("//"):
                    elements = self.driver.find_elements(By.XPATH, selector)
                else:
                    elements = self.driver.find_elements(By.CSS_SELECTOR, selector)
                
                for elem in elements:
                    if elem.is_displayed() and elem.is_enabled():
                        return elem
                        
            except Exception:
                continue
        
        return None
    
    def get_active_tab_content(self) -> Optional[Any]:
        """Get the active tab content container"""
        selectors = [
            ".ui.tab.segment.active",
            ".ui.basic.tab.segment.active",
            ".tab-content.active",
            ".tab-pane.active",
            "section.active"
        ]
        
        for selector in selectors:
            try:
                elements = self.driver.find_elements(By.CSS_SELECTOR, selector)
                for elem in elements:
                    if elem.is_displayed():
                        return elem
            except Exception:
                continue
        
        return None
    
    def wait_for_tab_load(self, timeout: int = 5) -> bool:
        """Wait for tab content to finish loading"""
        import time
        start = time.time()
        
        while time.time() - start < timeout:
            # Check for loading indicators
            loaders = self.driver.find_elements(
                By.CSS_SELECTOR, 
                ".loading, .loader, .spinner"
            )
            
            visible_loaders = [l for l in loaders if l.is_displayed()]
            if not visible_loaders:
                return True
            
            time.sleep(0.5)
        
        return False

