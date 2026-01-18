#!/usr/bin/env python3
"""
Form Data Scraper for Neural Network Training

Scrapes all form fields from the UNIMIB application website
to create training data for the neural network.

Full flow: Register account → Select program → Scrape all form fields

Usage:
    python scrape_training_data.py              # Full flow (register + scrape)
    python scrape_training_data.py --login EMAIL PASSWORD  # Use existing account
"""

import sys
import os
import json
import time
import re
import argparse
import random
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime
from dataclasses import dataclass, asdict
from collections import defaultdict

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from selenium.common.exceptions import TimeoutException, NoSuchElementException
from selenium.webdriver.common.keys import Keys

try:
    from webdriver_manager.chrome import ChromeDriverManager
    WEBDRIVER_MANAGER_AVAILABLE = True
except ImportError:
    WEBDRIVER_MANAGER_AVAILABLE = False

from config import config
from utils import CatchmailService
from data import MockProfileGenerator


@dataclass
class ScrapedField:
    """A scraped form field with all context"""
    # Core identifiers
    label: str
    name: str
    id: str
    placeholder: str
    
    # Field metadata
    field_type: str  # text, select, date, checkbox, radio, textarea
    input_tag: str   # input, select, textarea
    required: bool
    
    # Context
    tab_name: str
    section_title: str
    surrounding_text: str
    parent_labels: List[str]
    
    # DOM info
    css_classes: str
    xpath: str
    html_snippet: str
    
    # Current value (if pre-filled)
    current_value: str
    options: List[str]  # For dropdowns
    
    # For labeling
    suggested_label: str = ""
    final_label: str = ""
    
    def to_dict(self) -> Dict:
        return asdict(self)
    
    def get_context_string(self) -> str:
        """Build the context string for NN input"""
        parts = [
            self.label,
            self.name,
            self.placeholder,
            self.section_title,
        ]
        return ' | '.join(filter(None, parts))


class FormDataScraper:
    """
    Scrapes form fields from the UNIMIB application for NN training.
    
    Full flow:
    1. Register new account (or login to existing)
    2. Select a program
    3. Navigate through all tabs
    4. Scrape every field's context
    5. Save for labeling and training
    """
    
    def __init__(self, headless: bool = False):
        self.headless = headless
        self.driver: Optional[webdriver.Chrome] = None
        self.wait: Optional[WebDriverWait] = None
        
        # Email service for registration
        self.email_service = CatchmailService(api_base_url=config.email.api_base_url)
        
        # Account info
        self.email: Optional[str] = None
        self.password: Optional[str] = None
        self.applicant_name: Optional[str] = None
        
        # Collected data
        self.scraped_fields: List[ScrapedField] = []
        self.tab_data: Dict[str, List[ScrapedField]] = defaultdict(list)
        
        # Output directory
        self.output_dir = Path(__file__).parent / "training_data"
        self.output_dir.mkdir(exist_ok=True)
        
        # Base URL
        self.base_url = config.scraper.base_url
    
    def start_browser(self):
        """Start Chrome browser"""
        options = Options()
        
        if self.headless:
            options.add_argument("--headless=new")
        
        options.add_argument("--no-sandbox")
        options.add_argument("--disable-dev-shm-usage")
        options.add_argument("--disable-gpu")
        options.add_argument("--window-size=1920,1080")
        options.add_argument("--disable-blink-features=AutomationControlled")
        options.add_argument("--disable-extensions")
        options.add_experimental_option("excludeSwitches", ["enable-automation"])
        options.add_experimental_option('useAutomationExtension', False)
        
        # Use webdriver-manager for automatic driver management
        if WEBDRIVER_MANAGER_AVAILABLE:
            service = Service(ChromeDriverManager().install())
            self.driver = webdriver.Chrome(service=service, options=options)
        else:
            self.driver = webdriver.Chrome(options=options)
        
        self.driver.implicitly_wait(5)
        self.driver.set_page_load_timeout(30)
        self.wait = WebDriverWait(self.driver, 20)
        print("✓ Browser started")
    
    def stop_browser(self):
        """Stop browser"""
        if self.driver:
            try:
                self.driver.quit()
            except:
                pass
            print("✓ Browser closed")
    
    def accept_cookies(self):
        """Accept cookie consent"""
        try:
            cookie_btn = self.wait.until(EC.element_to_be_clickable((
                By.XPATH, "//button[contains(., 'Accept') or contains(., 'Accetta') or contains(@class, 'accept')]"
            )))
            cookie_btn.click()
            time.sleep(1)
            print("✓ Cookies accepted")
        except:
            pass
    
    # ==================== REGISTRATION FLOW ====================
    
    def select_citizenship(self) -> bool:
        """Select NON-EU citizenship"""
        print("Selecting citizenship...")
        
        try:
            # Click NON EU card
            card = self.wait.until(EC.element_to_be_clickable((
                By.XPATH, "//div[@class='card'][@data-id='4']"
            )))
            self.driver.execute_script("arguments[0].click();", card)
            print("✓ Selected NON EU")
            time.sleep(2)
            
            # Confirm
            yes_btn = self.wait.until(EC.element_to_be_clickable((
                By.XPATH, "//button[contains(., 'Yes')]"
            )))
            self.driver.execute_script("arguments[0].click();", yes_btn)
            print("✓ Confirmed")
            time.sleep(2)
            
            return True
        except Exception as e:
            print(f"❌ Citizenship selection failed: {e}")
            return False
    
    def scrape_programs(self) -> List[Dict]:
        """Scrape available programs"""
        print("Scraping programs...")
        
        programs = []
        time.sleep(2)
        
        try:
            segments = self.driver.find_elements(
                By.XPATH, "//div[contains(@class, 'ui raised result segment')]"
            )
            
            for segment in segments:
                try:
                    # Check for active apply button
                    active_btns = segment.find_elements(
                        By.XPATH, 
                        ".//a[contains(@class, 'apply button') and not(contains(@class, 'disabled'))]"
                    )
                    if not active_btns:
                        continue
                    
                    # Get program name
                    name_elem = segment.find_element(
                        By.XPATH, 
                        ".//div[@class='seven wide column']//a[contains(@href, '/courses/course/')]"
                    )
                    
                    programs.append({
                        'name': name_elem.text.strip(),
                        'url': name_elem.get_attribute('href')
                    })
                except:
                    continue
            
            print(f"✓ Found {len(programs)} available programs")
            return programs
            
        except Exception as e:
            print(f"❌ Failed to scrape programs: {e}")
            return []
    
    def apply_to_program(self, program: Dict) -> bool:
        """Navigate to program and click Apply"""
        print(f"Applying to: {program['name']}")
        
        try:
            self.driver.get(program['url'])
            time.sleep(3)
            
            apply_btn = self.wait.until(EC.element_to_be_clickable((
                By.XPATH,
                "//a[contains(@class, 'apply button') and not(contains(@class, 'disabled'))]"
            )))
            
            self.driver.execute_script("arguments[0].click();", apply_btn)
            print("✓ Clicked Apply")
            time.sleep(3)
            
            return True
        except Exception as e:
            print(f"❌ Apply failed: {e}")
            return False
    
    def register_account(self) -> bool:
        """Register a new account"""
        print("\n" + "="*50)
        print("REGISTERING NEW ACCOUNT")
        print("="*50)
        
        # Generate email
        self.email = self.email_service.generate_email()
        self.password = MockProfileGenerator.generate_password()
        self.applicant_name = f"{random.choice(['Ali', 'Mohamed', 'Ahmed', 'Youssef'])} {random.choice(['Ben', 'El', 'Al'])}{random.choice(['hassan', 'karim', 'salem'])}"
        
        print(f"📧 Email: {self.email}")
        print(f"🔒 Password: {self.password}")
        print(f"👤 Name: {self.applicant_name}")
        
        try:
            # Click "I am a new applicant"
            new_app = self.wait.until(EC.element_to_be_clickable((
                By.XPATH, "//div[@class='ui header'][.//span[contains(text(), 'I am a new applicant')]]"
            )))
            self.driver.execute_script("arguments[0].click();", new_app)
            time.sleep(2)
            
            # Enter email
            email_input = self.wait.until(EC.presence_of_element_located((By.ID, "email2")))
            email_input.clear()
            email_input.send_keys(self.email)
            
            # Click register
            register_btn = self.wait.until(EC.element_to_be_clickable((
                By.XPATH, "//button[@type='submit'][contains(., 'Register')]"
            )))
            self.driver.execute_script("arguments[0].click();", register_btn)
            print("✓ Registration submitted")
            time.sleep(3)
            
            # Get PIN
            page_text = self.driver.find_element(By.TAG_NAME, "body").text
            pin_match = re.search(r'\b(\d{4})\b', page_text)
            if pin_match:
                print(f"🔢 PIN: {pin_match.group(1)}")
            
            # Wait for verification email
            print("Waiting for verification email...")
            reg_link = self.email_service.wait_for_verification_email(timeout=120)
            
            if not reg_link:
                print("❌ Verification email not received")
                return False
            
            # Open verification link
            print("Opening verification link...")
            self.driver.get(reg_link)
            time.sleep(5)
            
            # Complete registration form
            name_input = self.wait.until(EC.presence_of_element_located((By.ID, "input-register-name")))
            name_input.clear()
            name_input.send_keys(self.applicant_name)
            
            pwd_input = self.driver.find_element(By.ID, "input-register-password")
            pwd_input.clear()
            pwd_input.send_keys(self.password)
            
            time.sleep(1)
            
            submit_btn = self.wait.until(EC.element_to_be_clickable((By.ID, "form-register-submit")))
            self.driver.execute_script("arguments[0].click();", submit_btn)
            print("✓ Registration form submitted")
            time.sleep(3)
            
            # Complete initial profile
            return self.complete_initial_profile()
            
        except Exception as e:
            print(f"❌ Registration failed: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def complete_initial_profile(self) -> bool:
        """Complete the initial profile setup"""
        print("Completing initial profile...")
        
        try:
            # Select phone country
            phone_dropdown = self.driver.find_element(
                By.XPATH, "//div[@class='ui basic label' and contains(text(), 'select')]"
            )
            self.driver.execute_script("arguments[0].click();", phone_dropdown)
            time.sleep(1)
            
            # Select Tunisia
            tunisia = self.wait.until(EC.element_to_be_clickable((
                By.XPATH, "//a[@class='item' and contains(., '+216')]"
            )))
            self.driver.execute_script("arguments[0].click();", tunisia)
            print("✓ Country: Tunisia (+216)")
            
            # Enter phone (Tunisia: starts with 2, 5, or 9, length 8)
            phone_input = self.driver.find_element(By.XPATH, "//input[@class='da-phone']")
            phone_input.clear()
            first_digit = random.choice(['2', '5', '9'])
            phone_number = first_digit + ''.join([str(random.randint(0, 9)) for _ in range(7)])
            phone_input.send_keys(phone_number)
            print(f"✓ Phone: {phone_number}")
            
            # Accept terms
            checkbox = self.driver.find_element(By.ID, "adc-consent-accept-1")
            if not checkbox.is_selected():
                self.driver.execute_script("arguments[0].click();", checkbox)
            print("✓ Terms accepted")
            
            # Continue
            continue_btn = self.wait.until(EC.element_to_be_clickable((
                By.XPATH, "//button[contains(., 'Continue')]"
            )))
            self.driver.execute_script("arguments[0].click();", continue_btn)
            print("✓ Initial profile completed")
            time.sleep(3)
            
            return True
            
        except Exception as e:
            print(f"❌ Initial profile failed: {e}")
            return False
    
    def run_full_registration(self) -> bool:
        """Run the complete registration flow"""
        print("\n" + "🚀"*30)
        print("STARTING FULL REGISTRATION FLOW")
        print("🚀"*30 + "\n")
        
        # Navigate to base URL
        self.driver.get(self.base_url)
        time.sleep(3)
        
        self.accept_cookies()
        
        # Select citizenship
        if not self.select_citizenship():
            return False
        
        # Scrape and select program
        programs = self.scrape_programs()
        if not programs:
            print("❌ No programs found!")
            return False
        
        selected = random.choice(programs)
        print(f"🎯 Selected: {selected['name']}")
        
        if not self.apply_to_program(selected):
            return False
        
        # Register account
        if not self.register_account():
            return False
        
        print("\n" + "="*50)
        print("✅ REGISTRATION COMPLETED!")
        print("="*50)
        print(f"📧 Email: {self.email}")
        print(f"🔒 Password: {self.password}")
        print(f"👤 Name: {self.applicant_name}")
        
        # Navigate to the application form
        return self.enter_application_form()
    
    def enter_application_form(self) -> bool:
        """Navigate into the application form to access form tabs"""
        print("\n" + "="*50)
        print("ENTERING APPLICATION FORM")
        print("="*50)
        
        time.sleep(3)
        
        # Check if already on application edit page
        current_url = self.driver.current_url
        if '/application/edit/' in current_url:
            print(f"✓ Already on application form: {current_url}")
            time.sleep(5)
            return True
        
        # Method 1: Look for application edit link (most reliable)
        try:
            print("Looking for application edit link...")
            
            # Look for /application/edit/ links
            edit_links = self.driver.find_elements(
                By.CSS_SELECTOR, "a[href*='/application/edit/']"
            )
            if edit_links:
                print(f"Found {len(edit_links)} edit links")
                href = edit_links[0].get_attribute('href')
                print(f"Navigating to: {href}")
                self.driver.get(href)
                time.sleep(5)
                if '/application/edit/' in self.driver.current_url:
                    print("✓ Successfully entered application form")
                    return True
        except Exception as e:
            print(f"   Method 1 failed: {e}")
        
        # Method 2: Find application ID in page and construct URL
        try:
            print("Searching for application ID in page...")
            page_source = self.driver.page_source
            
            # Look for application edit ID
            match = re.search(r'/application/edit/id/(\d+)', page_source)
            if match:
                app_id = match.group(1)
                app_url = f"{self.base_url}/application/edit/id/{app_id}"
                print(f"Found app ID {app_id}, navigating to {app_url}")
                self.driver.get(app_url)
                time.sleep(5)
                return True
        except Exception as e:
            print(f"   Method 2 failed: {e}")
        
        # Method 3: Look for any link containing the application
        try:
            print("Looking for any application link...")
            links = self.driver.find_elements(By.TAG_NAME, "a")
            for link in links:
                href = link.get_attribute('href') or ''
                if '/application/edit/' in href:
                    print(f"Found: {href}")
                    self.driver.get(href)
                    time.sleep(5)
                    return True
        except Exception as e:
            print(f"   Method 3 failed: {e}")
        
        # Method 4: Check current URL - if we're already on application/edit, we're good
        try:
            current_url = self.driver.current_url
            print(f"Current URL: {current_url}")
            
            if '/application/edit/' in current_url:
                print("✓ Already on application edit page!")
                # Wait for form to fully load
                print("Waiting for form to fully load...")
                time.sleep(8)  # Give extra time for AJAX
                
                # Try to scroll to trigger lazy loading
                self.driver.execute_script("window.scrollTo(0, 500);")
                time.sleep(2)
                self.driver.execute_script("window.scrollTo(0, 0);")
                time.sleep(2)
                
                return True
            
            # If we're on dashboard, try to find application ID in page
            page_source = self.driver.page_source
            app_id_match = re.search(r'/application/edit/id/(\d+)', page_source)
            if not app_id_match:
                app_id_match = re.search(r'/applications/application/(\d+)', page_source)
            
            if app_id_match:
                app_url = f"{self.base_url}/application/edit/id/{app_id_match.group(1)}"
                print(f"Found application URL: {app_url}")
                self.driver.get(app_url)
                time.sleep(6)
                return True
                
        except Exception as e:
            print(f"   Method 4 failed: {e}")
        
        print("⚠️ Could not navigate to application form")
        print("Current page elements:")
        self._debug_page_elements()
        
        # Still return True to attempt scraping
        return True
    
    def _verify_in_application_form(self) -> bool:
        """Check if we're in the application form (not dashboard)"""
        try:
            # Check URL first
            current_url = self.driver.current_url
            if '/application/edit/' in current_url or '/application/' in current_url:
                print(f"✓ URL indicates application form: {current_url}")
                
                # Wait for form to load
                print("Waiting for form tabs to load...")
                time.sleep(5)
                
                return True
            
            # Look for form-specific elements
            form_indicators = [
                "//a[contains(@href, '/section/')]",
                "//div[contains(@class, 'vertical') and contains(@class, 'menu')]//a[contains(text(), 'Education')]",
                "//div[contains(@class, 'vertical') and contains(@class, 'menu')]//a[contains(text(), 'Profile')]",
            ]
            
            for xpath in form_indicators:
                elements = self.driver.find_elements(By.XPATH, xpath)
                if elements:
                    print("✓ Verified: In application form")
                    return True
            
            return False
        except:
            return False
    
    def _debug_page_elements(self):
        """Debug helper to see what's on the page"""
        try:
            # Find all menu items
            items = self.driver.find_elements(By.XPATH, "//a[contains(@class, 'item')]")
            print(f"Found {len(items)} menu items:")
            for item in items[:15]:
                text = item.text.strip().replace('\n', ' ')[:40]
                print(f"   - {text}")
        except:
            pass
    
    def login(self, email: str, password: str) -> bool:
        """Login to existing account"""
        print(f"Logging in as {email}...")
        
        self.driver.get(config.scraper.base_url)
        time.sleep(3)
        
        # Accept cookies
        try:
            cookie_btn = self.driver.find_element(
                By.XPATH, "//button[contains(., 'Accept') or contains(., 'Accetta')]"
            )
            cookie_btn.click()
            time.sleep(1)
        except:
            pass
        
        # Click login card
        try:
            login_card = self.wait.until(EC.element_to_be_clickable((
                By.XPATH, "//div[@class='card'][@data-id='4']"
            )))
            login_card.click()
            time.sleep(2)
            
            # Confirm
            yes_btn = self.wait.until(EC.element_to_be_clickable((
                By.XPATH, "//button[contains(., 'Yes')]"
            )))
            yes_btn.click()
            time.sleep(2)
        except:
            pass
        
        # Go to login page if needed
        try:
            login_header = self.driver.find_element(
                By.XPATH, "//div[contains(@class, 'header') and contains(., 'already registered')]"
            )
            login_header.click()
            time.sleep(2)
        except:
            pass
        
        # Fill login form
        try:
            email_input = self.wait.until(EC.presence_of_element_located((By.ID, "email1")))
            email_input.clear()
            email_input.send_keys(email)
            
            pwd_input = self.driver.find_element(By.ID, "password1")
            pwd_input.clear()
            pwd_input.send_keys(password)
            
            login_btn = self.driver.find_element(
                By.XPATH, "//button[@type='submit'][contains(., 'Login')]"
            )
            login_btn.click()
            time.sleep(5)
            
            print("✓ Logged in successfully")
            return True
            
        except Exception as e:
            print(f"❌ Login failed: {e}")
            return False
    
    def navigate_to_application(self, url: str = None) -> bool:
        """Navigate to application form"""
        if url:
            self.driver.get(url)
        time.sleep(3)
        return True
    
    def discover_tabs(self) -> List[Dict[str, Any]]:
        """Discover all form tabs using CSS selectors (same as ElementDetector)"""
        print("\nDiscovering form tabs...")
        
        tabs = []
        seen_texts = set()
        
        # Wait for dynamic content to load
        time.sleep(3)
        
        # Try scrolling to trigger lazy loading
        try:
            self.driver.execute_script("window.scrollTo(0, 0);")
            time.sleep(1)
        except:
            pass
        
        # CSS selectors - same as ElementDetector which works
        css_selectors = [
            "a.item[href*='/section/']",      # Section tabs (main form tabs!) - KEY SELECTOR
            ".menu a.item[href*='/section/']",
            "a[href*='/section/']",           # Any link to section
            ".vertical.menu a.item",
            ".pointing.menu a.item",
            ".tabular.menu .item",
            "a.item[data-tab]",
        ]
        
        # Also try XPath for more flexibility
        xpath_selectors = [
            "//a[contains(@href, '/section/')]",
            "//div[contains(@class, 'menu')]//a[contains(@class, 'item')]",
        ]
        
        # Try CSS selectors
        for selector in css_selectors:
            try:
                elements = self.driver.find_elements(By.CSS_SELECTOR, selector)
                if elements:
                    print(f"   CSS '{selector[:40]}...': {len(elements)} elements")
                
                for elem in elements:
                    try:
                        if not elem.is_displayed():
                            continue
                        
                        text = elem.text.strip()
                        text_clean = re.sub(r'\s*\d+\s*$', '', text).strip()
                        
                        if not text_clean or len(text_clean) < 2 or text_clean in seen_texts:
                            continue
                        
                        # Skip obvious navigation items
                        skip_items = ['find programme', 'about us', 'my application', 'messages', 
                                     'tasks', 'finances', 'cookie', 'privacy', 'dreamapply']
                        if any(skip in text_clean.lower() for skip in skip_items):
                            continue
                        
                        seen_texts.add(text_clean)
                        href = elem.get_attribute('href') or ''
                        
                        tabs.append({
                            'element': elem,
                            'text': text_clean,
                            'href': href,
                            'active': 'active' in (elem.get_attribute('class') or '')
                        })
                    except:
                        continue
            except Exception as e:
                pass
        
        # Try XPath selectors if CSS didn't work well
        if len(tabs) < 5:
            for selector in xpath_selectors:
                try:
                    elements = self.driver.find_elements(By.XPATH, selector)
                    if elements:
                        print(f"   XPath found {len(elements)} elements")
                    
                    for elem in elements:
                        try:
                            if not elem.is_displayed():
                                continue
                            
                            text = elem.text.strip()
                            text_clean = re.sub(r'\s*\d+\s*$', '', text).strip()
                            
                            if not text_clean or len(text_clean) < 2 or text_clean in seen_texts:
                                continue
                            
                            skip_items = ['find programme', 'about us', 'my application', 'messages',
                                         'tasks', 'finances', 'cookie', 'privacy', 'dreamapply', 
                                         'high contrast', 'accessibility']
                            if any(skip in text_clean.lower() for skip in skip_items):
                                continue
                            
                            seen_texts.add(text_clean)
                            href = elem.get_attribute('href') or ''
                            
                            tabs.append({
                                'element': elem,
                                'text': text_clean,
                                'href': href,
                                'active': 'active' in (elem.get_attribute('class') or '')
                            })
                        except:
                            continue
                except:
                    pass
        
        print(f"✓ Found {len(tabs)} form tabs")
        
        # Print tab names
        for i, tab in enumerate(tabs[:25]):
            active = "→" if tab.get('active') else " "
            print(f"   {active} {i+1}. {tab['text']}")
        if len(tabs) > 25:
            print(f"   ... and {len(tabs) - 25} more")
        
        return tabs
    
    def get_active_container(self):
        """Get the active tab content container"""
        selectors = [
            "//div[contains(@class, 'ui') and contains(@class, 'tab') and contains(@class, 'active')]",
            "//div[contains(@class, 'tab-content') and contains(@class, 'active')]",
            "//div[contains(@class, 'segment') and contains(@class, 'active')]",
            "//form[contains(@class, 'ui')]",
            "//div[@class='ui form']",
        ]
        
        for selector in selectors:
            try:
                container = self.driver.find_element(By.XPATH, selector)
                if container.is_displayed():
                    return container
            except:
                continue
        
        return self.driver.find_element(By.TAG_NAME, "body")
    
    def scrape_tab_fields(self, tab_name: str) -> List[ScrapedField]:
        """Scrape all fields from current tab"""
        print(f"\n📑 Scraping: {tab_name}")
        
        time.sleep(2)  # Wait for tab to load
        
        container = self.get_active_container()
        fields = []
        
        # Find all field containers
        field_containers = self._find_field_containers(container)
        
        for i, fc in enumerate(field_containers):
            try:
                field = self._extract_field_data(fc, tab_name)
                if field and field.label:  # Only save fields with labels
                    fields.append(field)
                    self.scraped_fields.append(field)
                    self.tab_data[tab_name].append(field)
            except Exception as e:
                continue
        
        print(f"   Found {len(fields)} fields")
        return fields
    
    def _find_field_containers(self, container) -> List:
        """Find all field container elements"""
        containers = []
        
        # Semantic UI field containers
        selectors = [
            ".//div[contains(@class, 'field')]",
            ".//div[contains(@class, 'form-group')]",
            ".//div[contains(@class, 'input-group')]",
        ]
        
        for selector in selectors:
            try:
                elements = container.find_elements(By.XPATH, selector)
                containers.extend(elements)
            except:
                continue
        
        # Also find standalone inputs
        standalone_selectors = [
            ".//input[not(ancestor::div[contains(@class, 'field')])]",
            ".//select[not(ancestor::div[contains(@class, 'field')])]",
            ".//textarea[not(ancestor::div[contains(@class, 'field')])]",
        ]
        
        for selector in standalone_selectors:
            try:
                elements = container.find_elements(By.XPATH, selector)
                for elem in elements:
                    # Create a pseudo-container
                    containers.append(elem)
            except:
                continue
        
        return containers
    
    def _extract_field_data(self, container, tab_name: str) -> Optional[ScrapedField]:
        """Extract all data from a field container"""
        
        # Find the input element
        input_elem = None
        input_tag = None
        
        for tag in ['input', 'select', 'textarea']:
            try:
                if container.tag_name == tag:
                    input_elem = container
                    input_tag = tag
                else:
                    input_elem = container.find_element(By.XPATH, f".//{tag}")
                    input_tag = tag
                break
            except:
                continue
        
        # Also check for Semantic UI dropdowns
        if not input_elem:
            try:
                dropdown = container.find_element(By.XPATH, ".//div[contains(@class, 'ui dropdown')]")
                input_elem = dropdown
                input_tag = 'dropdown'
            except:
                pass
        
        if not input_elem:
            return None
        
        # Extract label
        label = self._extract_label(container, input_elem)
        
        # Extract attributes
        name = input_elem.get_attribute('name') or ''
        elem_id = input_elem.get_attribute('id') or ''
        placeholder = input_elem.get_attribute('placeholder') or ''
        
        # Determine field type
        field_type = self._determine_field_type(input_elem, input_tag)
        
        # Check if required
        required = self._is_required(container, input_elem)
        
        # Get section title
        section_title = self._get_section_title(container)
        
        # Get surrounding text
        surrounding = self._get_surrounding_text(container)
        
        # Get parent labels
        parent_labels = self._get_parent_labels(container)
        
        # Get CSS classes
        css_classes = input_elem.get_attribute('class') or ''
        
        # Get XPath (simplified)
        xpath = self._get_simplified_xpath(input_elem)
        
        # Get HTML snippet
        html_snippet = self._get_html_snippet(container)
        
        # Get current value
        current_value = self._get_current_value(input_elem, input_tag)
        
        # Get dropdown options
        options = self._get_dropdown_options(input_elem, input_tag, container)
        
        # Generate suggested label
        suggested = self._suggest_label(label, name, placeholder, field_type, options)
        
        return ScrapedField(
            label=label,
            name=name,
            id=elem_id,
            placeholder=placeholder,
            field_type=field_type,
            input_tag=input_tag,
            required=required,
            tab_name=tab_name,
            section_title=section_title,
            surrounding_text=surrounding,
            parent_labels=parent_labels,
            css_classes=css_classes,
            xpath=xpath,
            html_snippet=html_snippet,
            current_value=current_value,
            options=options,
            suggested_label=suggested
        )
    
    def _extract_label(self, container, input_elem) -> str:
        """Extract the field label"""
        label = ""
        
        # Method 1: <label> element
        try:
            label_elem = container.find_element(By.XPATH, ".//label")
            label = label_elem.text.strip()
        except:
            pass
        
        if not label:
            # Method 2: aria-label
            label = input_elem.get_attribute('aria-label') or ''
        
        if not label:
            # Method 3: Associated label by for attribute
            elem_id = input_elem.get_attribute('id')
            if elem_id:
                try:
                    label_elem = self.driver.find_element(
                        By.XPATH, f"//label[@for='{elem_id}']"
                    )
                    label = label_elem.text.strip()
                except:
                    pass
        
        if not label:
            # Method 4: Previous sibling text
            try:
                prev = container.find_element(By.XPATH, "./preceding-sibling::*[1]")
                if prev.tag_name in ['label', 'span', 'div']:
                    label = prev.text.strip()
            except:
                pass
        
        if not label:
            # Method 5: Text content before input
            try:
                text = container.text.split('\n')[0].strip()
                if text and len(text) < 100:
                    label = text
            except:
                pass
        
        # Clean up
        label = re.sub(r'\*$', '', label).strip()  # Remove trailing *
        label = re.sub(r'\s+', ' ', label)  # Normalize whitespace
        
        return label
    
    def _determine_field_type(self, elem, input_tag: str) -> str:
        """Determine the field type"""
        if input_tag == 'select' or input_tag == 'dropdown':
            return 'dropdown'
        
        if input_tag == 'textarea':
            return 'textarea'
        
        input_type = elem.get_attribute('type') or 'text'
        
        type_map = {
            'text': 'text',
            'email': 'email',
            'tel': 'phone',
            'number': 'number',
            'date': 'date',
            'password': 'password',
            'checkbox': 'checkbox',
            'radio': 'radio',
            'hidden': 'hidden',
            'file': 'file',
        }
        
        return type_map.get(input_type, 'text')
    
    def _is_required(self, container, input_elem) -> bool:
        """Check if field is required"""
        # Check required attribute
        if input_elem.get_attribute('required'):
            return True
        
        # Check for * in container
        if '*' in container.text:
            return True
        
        # Check for 'required' class
        classes = container.get_attribute('class') or ''
        if 'required' in classes:
            return True
        
        return False
    
    def _get_section_title(self, container) -> str:
        """Get the section/header this field belongs to"""
        try:
            # Look for preceding headers
            headers = self.driver.find_elements(
                By.XPATH, 
                f"./preceding::h1|./preceding::h2|./preceding::h3|./preceding::h4|./preceding::div[contains(@class, 'header')]"
            )
            if headers:
                return headers[-1].text.strip()[:100]
        except:
            pass
        return ""
    
    def _get_surrounding_text(self, container) -> str:
        """Get text around the field for context"""
        try:
            # Get parent's text
            parent = container.find_element(By.XPATH, "./..")
            text = parent.text[:500]
            return re.sub(r'\s+', ' ', text).strip()
        except:
            return ""
    
    def _get_parent_labels(self, container) -> List[str]:
        """Get labels from parent containers"""
        labels = []
        try:
            # Look for fieldset legend
            fieldset = container.find_element(By.XPATH, "./ancestor::fieldset")
            legend = fieldset.find_element(By.XPATH, ".//legend")
            labels.append(legend.text.strip())
        except:
            pass
        
        try:
            # Look for section headers
            section = container.find_element(By.XPATH, "./ancestor::div[contains(@class, 'section')]")
            header = section.find_element(By.XPATH, ".//h3|.//h4|.//*[contains(@class, 'header')]")
            labels.append(header.text.strip())
        except:
            pass
        
        return labels
    
    def _get_simplified_xpath(self, elem) -> str:
        """Get a simplified XPath for the element"""
        try:
            elem_id = elem.get_attribute('id')
            if elem_id:
                return f"//*[@id='{elem_id}']"
            
            name = elem.get_attribute('name')
            if name:
                return f"//{elem.tag_name}[@name='{name}']"
            
            return elem.tag_name
        except:
            return ""
    
    def _get_html_snippet(self, container) -> str:
        """Get HTML snippet of the container"""
        try:
            html = container.get_attribute('outerHTML')
            return html[:500] if html else ""
        except:
            return ""
    
    def _get_current_value(self, elem, input_tag: str) -> str:
        """Get current value of the field"""
        try:
            if input_tag == 'select':
                selected = elem.find_element(By.XPATH, ".//option[@selected]")
                return selected.text.strip()
            elif input_tag == 'dropdown':
                text_elem = elem.find_element(By.XPATH, ".//*[contains(@class, 'text')]")
                return text_elem.text.strip()
            else:
                return elem.get_attribute('value') or ''
        except:
            return ""
    
    def _get_dropdown_options(self, elem, input_tag: str, container) -> List[str]:
        """Get dropdown options"""
        options = []
        
        if input_tag == 'select':
            try:
                option_elems = elem.find_elements(By.XPATH, ".//option")
                for opt in option_elems:
                    text = opt.text.strip()
                    if text:
                        options.append(text)
            except:
                pass
        
        elif input_tag == 'dropdown':
            try:
                # Semantic UI dropdown
                menu = container.find_element(By.XPATH, ".//div[contains(@class, 'menu')]")
                items = menu.find_elements(By.XPATH, ".//div[contains(@class, 'item')]")
                for item in items[:20]:  # Limit to 20
                    text = item.text.strip()
                    if text:
                        options.append(text)
            except:
                pass
        
        return options[:20]  # Limit
    
    def _suggest_label(self, label: str, name: str, placeholder: str, 
                       field_type: str, options: List[str]) -> str:
        """Suggest a profile key based on field characteristics"""
        # Build search text
        text = f"{label} {name} {placeholder}".lower()
        
        # Simple keyword matching for suggestions
        suggestions = {
            # Personal
            r'\b(first.?name|given.?name|nome)\b': 'personal.first_name',
            r'\b(last.?name|family.?name|surname|cognome)\b': 'personal.last_name',
            r'\b(full.?name|complete.?name)\b': 'personal.full_name',
            r'\b(gender|sex|sesso)\b': 'personal.gender',
            r'\b(birth.?date|date.?of.?birth|dob|data.?nascita)\b': 'personal.date_of_birth',
            r'\b(birth.?place|place.?of.?birth|birthplace)\b': 'personal.place_of_birth',
            r'\b(birth.?country|country.?of.?birth)\b': 'personal.country_of_birth',
            r'\b(nationality|citizenship|nazionalità)\b': 'personal.nationality',
            
            # Passport
            r'\b(passport.?number|passport.?no|travel.?document)\b': 'passport.passport_number',
            r'\b(issue.?date|issued.?on|rilascio)\b': 'passport.passport_issue_date',
            r'\b(expiry|expiration|valid.?until|scadenza)\b': 'passport.passport_expiry_date',
            r'\b(issuing.?country|country.?issue)\b': 'passport.passport_issuing_country',
            
            # Contact
            r'\b(email|e-mail|mail)\b': 'contact.email',
            r'\b(phone|telephone|mobile|tel|telefono)\b': 'contact.phone_number',
            r'\b(street|address|via|indirizzo)\b': 'contact.current_address_street',
            r'\b(city|città|town)\b': 'contact.current_address_city',
            r'\b(postal|zip|cap|postcode)\b': 'contact.current_address_postal_code',
            r'\b(country|paese|nation)\b': 'contact.current_address_country',
            
            # Education
            r'\b(high.?school|secondary.?school|liceo)\b': 'education.high_school_name',
            r'\b(university|college|università)\b': 'education.university_name',
            r'\b(degree|qualification|laurea)\b': 'education.university_degree',
            r'\b(field.?of.?study|major|discipline)\b': 'education.university_field_of_study',
            r'\b(gpa|grade|voto)\b': 'education.university_gpa',
            r'\b(graduation.?year|anno.?laurea)\b': 'education.university_graduation_year',
            
            # Languages
            r'\b(native|mother.?tongue|prima.?lingua)\b': 'languages.native_language',
            r'\b(english.?level|english.?proficiency)\b': 'languages.english_level',
            r'\b(italian.?level|italian.?proficiency)\b': 'languages.italian_level',
            r'\b(ielts|toefl|certificate)\b': 'languages.english_certificate_type',
        }
        
        for pattern, key in suggestions.items():
            if re.search(pattern, text):
                return key
        
        return ""
    
    def scrape_all_tabs(self) -> Dict[str, List[ScrapedField]]:
        """Scrape all tabs - re-discovers tabs after each click to avoid stale elements"""
        
        # Get initial tab list (just names)
        initial_tabs = self.discover_tabs()
        tab_names = [t['text'] for t in initial_tabs]
        
        if not tab_names:
            print("❌ No form tabs found!")
            return self.tab_data
        
        scraped_tabs = set()
        
        for i, tab_name in enumerate(tab_names):
            if tab_name in scraped_tabs:
                continue
            
            try:
                print(f"\n[{i+1}/{len(tab_names)}] Processing: {tab_name}")
                
                # Re-discover tabs to get fresh elements
                current_tabs = self.discover_tabs()
                
                # Find the tab by name
                tab_elem = None
                for t in current_tabs:
                    if t['text'] == tab_name:
                        tab_elem = t['element']
                        break
                
                if not tab_elem:
                    print(f"   ⚠️ Tab not found: {tab_name}")
                    continue
                
                # Click tab
                try:
                    self.driver.execute_script("arguments[0].click();", tab_elem)
                except:
                    try:
                        tab_elem.click()
                    except:
                        print(f"   ⚠️ Could not click tab: {tab_name}")
                        continue
                
                time.sleep(2)
                
                # Scrape fields
                fields = self.scrape_tab_fields(tab_name)
                scraped_tabs.add(tab_name)
                
                print(f"   ✓ Scraped {len(fields)} fields")
                
            except Exception as e:
                print(f"   Error on tab '{tab_name}': {str(e)[:100]}")
                continue
        
        return self.tab_data
    
    def save_raw_data(self) -> str:
        """Save raw scraped data"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filepath = self.output_dir / f"raw_scraped_{timestamp}.json"
        
        data = {
            'timestamp': timestamp,
            'total_fields': len(self.scraped_fields),
            'tabs': list(self.tab_data.keys()),
            'fields': [f.to_dict() for f in self.scraped_fields]
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        print(f"\n✓ Saved {len(self.scraped_fields)} fields to {filepath}")
        return str(filepath)
    
    def save_for_labeling(self) -> str:
        """Save data in format for easy labeling"""
        filepath = self.output_dir / "to_label.json"
        
        # Group by unique contexts
        unique_contexts = {}
        for field in self.scraped_fields:
            context = field.get_context_string()
            if context and context not in unique_contexts:
                unique_contexts[context] = {
                    'context': context,
                    'label': field.label,
                    'name': field.name,
                    'placeholder': field.placeholder,
                    'field_type': field.field_type,
                    'tab': field.tab_name,
                    'options': field.options[:5],  # First 5 options
                    'suggested_key': field.suggested_label,
                    'final_key': '',  # To be filled manually
                    'examples': [field.current_value] if field.current_value else []
                }
        
        data = {
            'total': len(unique_contexts),
            'fields': list(unique_contexts.values())
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        print(f"✓ Saved {len(unique_contexts)} unique fields for labeling to {filepath}")
        return str(filepath)
    
    def save_training_data(self) -> str:
        """Save cleaned training data"""
        filepath = self.output_dir / "training_samples.json"
        
        samples = []
        for field in self.scraped_fields:
            context = field.get_context_string()
            label = field.final_label or field.suggested_label
            
            if context and label:
                samples.append({
                    'context': context,
                    'label': label,
                    'tab': field.tab_name,
                    'field_type': field.field_type,
                    'source': 'scraped'
                })
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(samples, f, indent=2, ensure_ascii=False)
        
        print(f"✓ Saved {len(samples)} training samples to {filepath}")
        return str(filepath)


def run_scraper(
    email: str = None,
    password: str = None,
    url: str = None,
    headless: bool = False,
    full_flow: bool = True
):
    """Main scraping function"""
    print("\n" + "=" * 60)
    print("FORM DATA SCRAPER FOR NN TRAINING")
    print("=" * 60)
    
    scraper = FormDataScraper(headless=headless)
    
    try:
        scraper.start_browser()
        
        if email and password:
            # Login with existing account
            if not scraper.login(email, password):
                return None
        elif full_flow:
            # Full flow: register + scrape
            if not scraper.run_full_registration():
                return None
        elif url:
            scraper.navigate_to_application(url)
        else:
            # Default: run full flow
            if not scraper.run_full_registration():
                return None
        
        # Scrape all tabs
        print("\n" + "📊"*30)
        print("SCRAPING FORM FIELDS")
        print("📊"*30 + "\n")
        
        time.sleep(3)
        scraper.scrape_all_tabs()
        
        # Save data
        raw_path = scraper.save_raw_data()
        label_path = scraper.save_for_labeling()
        training_path = scraper.save_training_data()
        
        print("\n" + "=" * 60)
        print("✅ SCRAPING COMPLETE")
        print("=" * 60)
        print(f"Total fields scraped: {len(scraper.scraped_fields)}")
        print(f"Unique tabs: {len(scraper.tab_data)}")
        
        if scraper.email:
            print(f"\n📧 Account: {scraper.email}")
            print(f"🔒 Password: {scraper.password}")
        
        print("\n📁 Output files:")
        print(f"   - {raw_path}")
        print(f"   - {label_path}")
        print(f"   - {training_path}")
        
        print("\n🔜 Next steps:")
        print("   1. Run: python main.py --label-data")
        print("   2. Review and correct labels")
        print("   3. Run: python main.py --train-scraped")
        
        return {
            'fields': len(scraper.scraped_fields),
            'tabs': len(scraper.tab_data),
            'email': scraper.email,
            'password': scraper.password
        }
        
    except KeyboardInterrupt:
        print("\n\n⚠️ Interrupted by user")
        # Still save what we have
        if scraper.scraped_fields:
            print("Saving collected data...")
            scraper.save_raw_data()
            scraper.save_for_labeling()
        return None
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        # Save screenshot
        try:
            scraper.driver.save_screenshot(str(scraper.output_dir / "error_screenshot.png"))
            print(f"Screenshot saved to {scraper.output_dir / 'error_screenshot.png'}")
        except:
            pass
        return None
    finally:
        try:
            input("\nPress Enter to close browser...")
        except EOFError:
            pass
        scraper.stop_browser()


def main():
    parser = argparse.ArgumentParser(
        description="Scrape form fields for NN training",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scrape_training_data.py                      # Full flow: register + scrape
  python scrape_training_data.py -e EMAIL -p PASS     # Use existing account
  python scrape_training_data.py --headless           # Run headless
        """
    )
    
    parser.add_argument("--email", "-e", type=str, help="Login email (optional)")
    parser.add_argument("--password", "-p", type=str, help="Login password (optional)")
    parser.add_argument("--url", "-u", type=str, help="Direct URL to application form")
    parser.add_argument("--headless", action="store_true", help="Run headless")
    parser.add_argument("--no-register", action="store_true", help="Don't register, just login")
    
    args = parser.parse_args()
    
    run_scraper(
        email=args.email,
        password=args.password,
        url=args.url,
        headless=args.headless,
        full_flow=not args.no_register and not (args.email and args.password)
    )


if __name__ == "__main__":
    main()

