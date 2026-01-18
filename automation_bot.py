#!/usr/bin/env python3
"""
UNIMIB Automated Registration Bot

Complete automation system that uses the trained neural network
to intelligently fill university application forms.
"""

from __future__ import annotations

import os
import re
import json
import time
import random
import string
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass

import requests
from bs4 import BeautifulSoup

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.support.ui import WebDriverWait, Select
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import (
    TimeoutException,
    ElementClickInterceptedException,
    ElementNotInteractableException,
    StaleElementReferenceException,
    NoSuchElementException,
)
from selenium.webdriver.chrome.service import Service
from webdriver_manager.chrome import ChromeDriverManager

from data.applicant_profile import ApplicantProfile, MockProfileGenerator
from neural_network.predictor import load_predictor, FieldPredictor


# ============================================================================
# Configuration
# ============================================================================

@dataclass
class BotConfig:
    """Configuration for the automation bot"""
    base_url: str = "https://apply.unimib.it/courses/search/id/323240-r0qnqj"
    headless: bool = False
    timeout: int = 30
    retry_attempts: int = 3
    screenshot_on_error: bool = True
    output_dir: str = "automation_runs"
    fill_delay: float = 0.3  # Delay between fills to appear human-like


# ============================================================================
# Email Service (Catchmail)
# ============================================================================

class CatchmailService:
    """Temporary email service for registration"""
    
    def __init__(self):
        self.base_url = "https://api.catchmail.io/api/v1/"
        self.email: Optional[str] = None
    
    def generate_email(self) -> str:
        """Generate a new temporary email"""
        username = ''.join(random.choices(string.ascii_lowercase + string.digits, k=10))
        self.email = f"{username}@catchmail.io"
        return self.email
    
    def get_inbox(self) -> List[Dict]:
        """Get inbox messages"""
        try:
            r = requests.get(
                f"{self.base_url}mailbox",
                params={"address": self.email},
                timeout=10
            )
            return r.json().get("messages", [])
        except Exception:
            return []
    
    def read_message(self, message_id: str) -> Dict:
        """Read a specific message"""
        try:
            r = requests.get(
                f"{self.base_url}message/{message_id}",
                params={"mailbox": self.email},
                timeout=10
            )
            return r.json()
        except Exception:
            return {}
    
    def extract_verification_link(self, content: Dict) -> Optional[str]:
        """Extract registration link from email"""
        try:
            body_html = content.get("body", {}).get("html", "") or ""
            body_text = content.get("body", {}).get("text", "") or ""
            
            if body_html:
                soup = BeautifulSoup(body_html, "html.parser")
                for a in soup.find_all("a", href=True):
                    href = a["href"]
                    if any(k in href.lower() for k in ["register", "verify", "token", "dreamapply"]):
                        return href.replace("&amp;", "&")
            
            # Fallback: regex search
            all_text = body_html + " " + body_text
            patterns = [
                r"https://[^\s<>\"']+dreamapply\.com/[^\s<>\"']+",
                r"https://[^\s<>\"']+(?:register|verify|token)[^\s<>\"']*",
            ]
            for p in patterns:
                matches = re.findall(p, all_text, re.IGNORECASE)
                if matches:
                    return matches[0].replace("&amp;", "&")
            return None
        except Exception:
            return None
    
    def wait_for_verification(self, timeout: int = 120) -> str:
        """Wait for verification email and return the link"""
        start = time.time()
        while time.time() - start < timeout:
            messages = self.get_inbox()
            for msg in messages:
                subject = (msg.get("subject") or "").lower()
                if any(k in subject for k in ["dream id", "register", "bicocca", "verify"]):
                    mid = msg.get("id")
                    if not mid:
                        continue
                    content = self.read_message(mid)
                    link = self.extract_verification_link(content)
                    if link:
                        return link
            time.sleep(5)
        raise TimeoutException("Verification email not received within timeout")


# ============================================================================
# Smart Form Filler
# ============================================================================

class SmartFormFiller:
    """
    Intelligent form filler that uses the neural network
    to match form fields to profile data.
    """
    
    def __init__(self, predictor: FieldPredictor, profile: ApplicantProfile):
        self.predictor = predictor
        self.profile = profile
        self.profile_data = self._build_profile_lookup()
        self.fill_history: List[Dict] = []
    
    def _build_profile_lookup(self) -> Dict[str, str]:
        """Build a lookup dictionary from profile key to value"""
        lookup = {}
        flat = self.profile.to_flat_dict()
        for key, data in flat.items():
            lookup[key] = data.get("value", "")
        return lookup
    
    def get_value_for_field(self, field_context: str) -> Tuple[str, str, float]:
        """
        Get the value to fill for a given field context.
        
        Returns: (value, profile_key, confidence)
        """
        prediction = self.predictor.predict(field_context)
        profile_key = prediction.predicted_key
        confidence = prediction.confidence
        
        # Get value from profile
        value = self.profile_data.get(profile_key, "")
        
        # Handle special cases
        if profile_key == "UNKNOWN" or profile_key == "SKIP":
            return "", profile_key, confidence
        
        return value, profile_key, confidence
    
    def fill_text_field(self, driver: webdriver.Chrome, element, value: str) -> bool:
        """Fill a text input field"""
        try:
            # Scroll into view
            driver.execute_script(
                "arguments[0].scrollIntoView({block:'center'});",
                element
            )
            time.sleep(0.1)
            
            # Click and clear
            try:
                element.click()
                time.sleep(0.05)
            except ElementClickInterceptedException:
                driver.execute_script("arguments[0].click();", element)
            
            try:
                element.clear()
            except ElementNotInteractableException:
                pass
            
            # Type the value
            element.send_keys(value)
            return True
            
        except Exception as e:
            # JavaScript fallback
            try:
                driver.execute_script("""
                    const el = arguments[0];
                    const val = arguments[1];
                    el.focus();
                    el.value = val;
                    el.dispatchEvent(new Event('input', {bubbles:true}));
                    el.dispatchEvent(new Event('change', {bubbles:true}));
                """, element, value)
                return True
            except Exception:
                return False
    
    def fill_select_field(self, driver: webdriver.Chrome, element, value: str) -> bool:
        """Fill a select dropdown field"""
        try:
            select = Select(element)
            options = [o.text.strip().lower() for o in select.options]
            value_lower = value.lower()
            
            # Try exact match
            for i, opt in enumerate(options):
                if opt == value_lower:
                    select.select_by_index(i)
                    return True
            
            # Try partial match
            for i, opt in enumerate(options):
                if value_lower in opt or opt in value_lower:
                    select.select_by_index(i)
                    return True
            
            # Try fuzzy match
            from difflib import SequenceMatcher
            best_match = -1
            best_ratio = 0
            for i, opt in enumerate(options):
                ratio = SequenceMatcher(None, value_lower, opt).ratio()
                if ratio > best_ratio and ratio > 0.5:
                    best_ratio = ratio
                    best_match = i
            
            if best_match >= 0:
                select.select_by_index(best_match)
                return True
            
            return False
            
        except Exception:
            return False
    
    def fill_semantic_dropdown(self, driver: webdriver.Chrome, element, value: str) -> bool:
        """Fill a Semantic UI dropdown"""
        try:
            # Find the dropdown container
            dropdown = element
            try:
                dropdown = element.find_element(By.XPATH, "./ancestor::div[contains(@class,'dropdown')]")
            except NoSuchElementException:
                pass
            
            # Click to open
            driver.execute_script("arguments[0].click();", dropdown)
            time.sleep(0.3)
            
            # Look for matching item
            items = dropdown.find_elements(By.CSS_SELECTOR, ".item")
            value_lower = value.lower()
            
            for item in items:
                text = item.text.strip().lower()
                if value_lower in text or text in value_lower:
                    driver.execute_script("arguments[0].click();", item)
                    return True
            
            # Try searching
            try:
                search_input = dropdown.find_element(By.CSS_SELECTOR, "input.search")
                search_input.send_keys(value[:20])
                time.sleep(0.3)
                
                items = dropdown.find_elements(By.CSS_SELECTOR, ".item.selected, .item:first-child")
                if items:
                    driver.execute_script("arguments[0].click();", items[0])
                    return True
            except NoSuchElementException:
                pass
            
            return False
            
        except Exception:
            return False
    
    def fill_date_field(self, driver: webdriver.Chrome, element, value: str) -> bool:
        """Fill a date input field"""
        try:
            # Handle various date formats
            date_str = value
            
            # Try to parse and reformat
            for fmt in ["%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y", "%Y-%m"]:
                try:
                    dt = datetime.strptime(value, fmt)
                    # Format for HTML date input
                    date_str = dt.strftime("%Y-%m-%d")
                    break
                except ValueError:
                    continue
            
            # Fill via JavaScript for date inputs
            driver.execute_script("""
                const el = arguments[0];
                const val = arguments[1];
                el.value = val;
                el.dispatchEvent(new Event('input', {bubbles:true}));
                el.dispatchEvent(new Event('change', {bubbles:true}));
            """, element, date_str)
            
            return True
            
        except Exception:
            return False
    
    def fill_checkbox(self, driver: webdriver.Chrome, element, value: str) -> bool:
        """Fill a checkbox field"""
        try:
            should_check = value.lower() in ["yes", "true", "1", "checked"]
            is_checked = element.is_selected()
            
            if should_check != is_checked:
                driver.execute_script("arguments[0].click();", element)
            
            return True
        except Exception:
            return False
    
    def fill_field(
        self,
        driver: webdriver.Chrome,
        element,
        field_context: str,
        field_type: str
    ) -> Dict[str, Any]:
        """
        Fill a single field using NN prediction.
        
        Returns: Fill result dictionary
        """
        value, profile_key, confidence = self.get_value_for_field(field_context)
        
        result = {
            "context": field_context,
            "field_type": field_type,
            "profile_key": profile_key,
            "value": value,
            "confidence": confidence,
            "filled": False,
            "error": None
        }
        
        # Skip if no value or low confidence
        if not value:
            result["error"] = "No value in profile"
            return result
        
        if confidence < 0.3:
            result["error"] = f"Low confidence: {confidence:.0%}"
            return result
        
        # Fill based on field type
        try:
            if field_type in ["text", "textarea"]:
                result["filled"] = self.fill_text_field(driver, element, value)
            elif field_type == "select":
                result["filled"] = self.fill_select_field(driver, element, value)
            elif field_type == "semantic_dropdown":
                result["filled"] = self.fill_semantic_dropdown(driver, element, value)
            elif field_type == "date":
                result["filled"] = self.fill_date_field(driver, element, value)
            elif field_type in ["checkbox", "radio"]:
                result["filled"] = self.fill_checkbox(driver, element, value)
            else:
                result["filled"] = self.fill_text_field(driver, element, value)
                
        except Exception as e:
            result["error"] = str(e)
        
        self.fill_history.append(result)
        return result


# ============================================================================
# Main Automation Bot
# ============================================================================

class UnimibAutomationBot:
    """
    Main automation bot that orchestrates the entire registration process.
    """
    
    def __init__(
        self,
        profile: Optional[ApplicantProfile] = None,
        config: Optional[BotConfig] = None
    ):
        self.config = config or BotConfig()
        self.profile = profile or MockProfileGenerator.generate()
        
        # Initialize components
        self.driver: Optional[webdriver.Chrome] = None
        self.wait: Optional[WebDriverWait] = None
        self.predictor: Optional[FieldPredictor] = None
        self.form_filler: Optional[SmartFormFiller] = None
        self.email_service = CatchmailService()
        
        # Run tracking
        self.run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_dir = Path(self.config.output_dir) / self.run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        
        # Stats
        self.stats = {
            "fields_found": 0,
            "fields_filled": 0,
            "fields_skipped": 0,
            "errors": []
        }
    
    def start(self):
        """Initialize browser and components"""
        print("🚀 Starting UNIMIB Automation Bot...")
        
        # Browser setup
        options = webdriver.ChromeOptions()
        if self.config.headless:
            options.add_argument("--headless=new")
        options.add_argument("--no-sandbox")
        options.add_argument("--disable-dev-shm-usage")
        options.add_argument("--disable-blink-features=AutomationControlled")
        options.add_experimental_option("excludeSwitches", ["enable-automation"])
        
        service = Service(ChromeDriverManager().install())
        self.driver = webdriver.Chrome(service=service, options=options)
        self.wait = WebDriverWait(self.driver, self.config.timeout)
        
        # Load NN predictor
        print("🧠 Loading neural network...")
        self.predictor = load_predictor()
        self.form_filler = SmartFormFiller(self.predictor, self.profile)
        
        print(f"✓ Bot initialized. Run ID: {self.run_id}")
    
    def stop(self):
        """Clean up resources"""
        if self.driver:
            try:
                self.driver.quit()
            except Exception:
                pass
        
        # Save run summary
        self._save_summary()
    
    def screenshot(self, name: str):
        """Save a screenshot"""
        path = self.run_dir / f"{name}.png"
        try:
            self.driver.save_screenshot(str(path))
        except Exception:
            pass
    
    def log_error(self, error: str, screenshot_name: Optional[str] = None):
        """Log an error"""
        self.stats["errors"].append({
            "time": datetime.now().isoformat(),
            "error": error,
            "url": self.driver.current_url if self.driver else ""
        })
        if screenshot_name and self.config.screenshot_on_error:
            self.screenshot(screenshot_name)
    
    def _save_summary(self):
        """Save run summary to JSON"""
        summary = {
            "run_id": self.run_id,
            "completed_at": datetime.now().isoformat(),
            "profile_name": f"{self.profile.personal.first_name} {self.profile.personal.last_name}",
            "registration_email": self.profile.registration_email,
            "stats": self.stats,
            "fill_history": self.form_filler.fill_history if self.form_filler else []
        }
        
        with open(self.run_dir / "summary.json", "w") as f:
            json.dump(summary, f, indent=2)
        
        print(f"\n📊 Run Summary:")
        print(f"   Fields found: {self.stats['fields_found']}")
        print(f"   Fields filled: {self.stats['fields_filled']}")
        print(f"   Errors: {len(self.stats['errors'])}")
        print(f"   Output: {self.run_dir}")
    
    # ========================================================================
    # Navigation Helpers
    # ========================================================================
    
    def _wait_page_ready(self, timeout: int = 10):
        """Wait for page to be fully loaded"""
        end_time = time.time() + timeout
        while time.time() < end_time:
            state = self.driver.execute_script("return document.readyState")
            if state == "complete":
                return True
            time.sleep(0.2)
        return False
    
    def _dismiss_overlays(self):
        """Dismiss cookie banners and modals"""
        xpaths = [
            "//button[contains(., 'Accept')]",
            "//button[contains(., 'I agree')]",
            "//button[contains(., 'Close')]",
        ]
        for xp in xpaths:
            try:
                elements = self.driver.find_elements(By.XPATH, xp)
                for el in elements[:2]:
                    if el.is_displayed():
                        self.driver.execute_script("arguments[0].click();", el)
                        time.sleep(0.3)
                        return
            except Exception:
                continue
    
    def _safe_click(self, element):
        """Safely click an element"""
        try:
            self.driver.execute_script(
                "arguments[0].scrollIntoView({block:'center'});",
                element
            )
            time.sleep(0.2)
            element.click()
        except ElementClickInterceptedException:
            self.driver.execute_script("arguments[0].click();", element)
    
    # ========================================================================
    # Registration Flow
    # ========================================================================
    
    def navigate_to_application(self):
        """Navigate to the application page"""
        print(f"🌐 Navigating to {self.config.base_url}")
        self.driver.get(self.config.base_url)
        self._wait_page_ready()
        self._dismiss_overlays()
        self.screenshot("01_start")
        
        # Select citizenship
        print("📋 Selecting citizenship...")
        try:
            card = self.wait.until(EC.element_to_be_clickable(
                (By.XPATH, "//div[@class='card'][@data-id='4']")
            ))
            self._safe_click(card)
            time.sleep(1)
            
            yes_btn = self.wait.until(EC.element_to_be_clickable(
                (By.XPATH, "//button[contains(., 'Yes')]")
            ))
            self._safe_click(yes_btn)
            time.sleep(1.5)
            self.screenshot("02_citizenship")
        except Exception as e:
            self.log_error(f"Citizenship selection failed: {e}", "error_citizenship")
            raise
    
    def select_program(self) -> Dict[str, str]:
        """Select a program from the list"""
        print("📚 Selecting program...")
        
        try:
            time.sleep(2)
            
            # Scroll down to see program results
            self.driver.execute_script("window.scrollTo(0, document.body.scrollHeight * 0.5);")
            time.sleep(1)
            self.driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
            time.sleep(1)
            self.driver.execute_script("window.scrollTo(0, 0);")
            time.sleep(0.5)
            
            # Wait for program segments to load
            self.wait.until(EC.presence_of_element_located(
                (By.CSS_SELECTOR, ".ui.raised.result.segment, .result.segment")
            ))
            time.sleep(1)
            
            segments = self.driver.find_elements(
                By.CSS_SELECTOR,
                ".ui.raised.result.segment, .result.segment, div[class*='result'][class*='segment']"
            )
            
            # Find programs with Apply button
            available = []
            for seg in segments:
                try:
                    apply_btns = seg.find_elements(
                        By.XPATH,
                        ".//a[contains(@class, 'apply button') and not(contains(@class, 'disabled'))]"
                    )
                    if apply_btns:
                        name_el = seg.find_element(
                            By.XPATH,
                            ".//div[@class='seven wide column']//a[contains(@href, '/courses/course/')]"
                        )
                        available.append({
                            "name": name_el.text.strip(),
                            "url": name_el.get_attribute("href"),
                            "apply_btn": apply_btns[0]
                        })
                except Exception:
                    continue
            
            if not available:
                # Fallback: Try to find any Apply button on the page
                print("   ⚠️ No program cards found, trying fallback...")
                apply_btns = self.driver.find_elements(
                    By.XPATH,
                    "//a[contains(@class, 'apply') and contains(@class, 'button')]"
                )
                apply_btns = [b for b in apply_btns if b.is_displayed()]
                
                if apply_btns:
                    self._safe_click(apply_btns[0])
                    time.sleep(2)
                    self.screenshot("03_program_fallback")
                    return {"name": "Unknown Program", "url": self.driver.current_url}
                
                raise RuntimeError("No available programs found")
            
            # Select first available program
            program = available[0]
            print(f"   Selected: {program['name']}")
            
            # Click Apply
            self._safe_click(program["apply_btn"])
            time.sleep(2)
            self.screenshot("03_program_selected")
            
            return {"name": program["name"], "url": program["url"]}
            
        except Exception as e:
            self.log_error(f"Program selection failed: {e}", "error_program")
            raise
    
    def register_account(self) -> Dict[str, str]:
        """Create a new account"""
        print("📝 Registering new account...")
        
        # Generate email
        email = self.email_service.generate_email()
        password = MockProfileGenerator.generate_password()
        
        try:
            self._wait_page_ready()
            self._dismiss_overlays()
            time.sleep(1)
            self.screenshot("04_register_page")
            
            # Click "I am a new applicant"
            try:
                new_app = self.driver.find_element(
                    By.XPATH,
                    "//div[@class='ui header'][.//span[contains(text(), 'I am a new applicant')]]"
                )
                self._safe_click(new_app)
                time.sleep(1)
            except NoSuchElementException:
                pass
            
            # Fill email
            email_input = None
            for selector in ["#email2", "input[type='email']", "input[name='email']"]:
                try:
                    elements = self.driver.find_elements(By.CSS_SELECTOR, selector)
                    for el in elements:
                        if el.is_displayed():
                            email_input = el
                            break
                    if email_input:
                        break
                except Exception:
                    continue
            
            if not email_input:
                raise RuntimeError("Email input not found")
            
            self.form_filler.fill_text_field(self.driver, email_input, email)
            time.sleep(0.3)
            self.screenshot("05_email_filled")
            
            # Click Register
            submit = self.driver.find_element(By.XPATH, "//button[contains(., 'Register')]")
            self._safe_click(submit)
            time.sleep(3)
            
            # Wait for verification email
            print("📧 Waiting for verification email...")
            link = self.email_service.wait_for_verification(timeout=120)
            print("   ✓ Verification link received")
            
            # Open verification link
            self.driver.get(link)
            self._wait_page_ready()
            time.sleep(2)
            self.screenshot("06_verification_page")
            
            # Fill verification form (name + password)
            name_input = None
            for selector in ["#input-register-name", "input[name='name']"]:
                try:
                    elements = self.driver.find_elements(By.CSS_SELECTOR, selector)
                    for el in elements:
                        if el.is_displayed():
                            name_input = el
                            break
                    if name_input:
                        break
                except Exception:
                    continue
            
            if name_input:
                full_name = f"{self.profile.personal.first_name} {self.profile.personal.last_name}"
                self.form_filler.fill_text_field(self.driver, name_input, full_name)
            
            pass_input = None
            for selector in ["#input-register-password", "input[type='password']"]:
                try:
                    elements = self.driver.find_elements(By.CSS_SELECTOR, selector)
                    for el in elements:
                        if el.is_displayed():
                            pass_input = el
                            break
                    if pass_input:
                        break
                except Exception:
                    continue
            
            if pass_input:
                self.form_filler.fill_text_field(self.driver, pass_input, password)
            
            # Submit
            submit_btn = self.driver.find_element(
                By.CSS_SELECTOR,
                "#form-register-submit, button[type='submit']"
            )
            self._safe_click(submit_btn)
            time.sleep(3)
            self.screenshot("07_registered")
            
            # Save credentials
            self.profile.registration_email = email
            self.profile.registration_password = password
            
            # Complete initial profile (phone, terms)
            self._complete_initial_profile()
            
            print(f"   ✓ Registered as: {email}")
            return {"email": email, "password": password}
            
        except Exception as e:
            self.log_error(f"Registration failed: {e}", "error_registration")
            raise
    
    def _complete_initial_profile(self):
        """Complete initial profile setup"""
        try:
            time.sleep(2)
            
            # Phone country (Tunisia)
            try:
                phone_dropdown = self.driver.find_element(
                    By.XPATH,
                    "//div[@class='ui basic label' and contains(text(), 'select')]"
                )
                self._safe_click(phone_dropdown)
                time.sleep(0.5)
                
                tunisia = self.wait.until(EC.element_to_be_clickable(
                    (By.XPATH, "//a[@class='item' and contains(., '+216')]")
                ))
                self._safe_click(tunisia)
                time.sleep(0.3)
            except Exception:
                pass
            
            # Phone number
            try:
                phone_input = self.driver.find_element(By.CSS_SELECTOR, "input.da-phone")
                self.form_filler.fill_text_field(
                    self.driver,
                    phone_input,
                    self.profile.contact.phone_number
                )
            except Exception:
                pass
            
            # Accept terms
            try:
                checkbox = self.driver.find_element(By.ID, "adc-consent-accept-1")
                if not checkbox.is_selected():
                    self._safe_click(checkbox)
            except Exception:
                pass
            
            # Continue
            try:
                continue_btn = self.driver.find_element(
                    By.XPATH,
                    "//button[contains(., 'Continue')]"
                )
                self._safe_click(continue_btn)
                time.sleep(3)
                self.screenshot("08_initial_profile")
            except Exception:
                pass
                
        except Exception as e:
            self.log_error(f"Initial profile setup: {e}")
    
    # ========================================================================
    # Form Filling
    # ========================================================================
    
    def discover_tabs(self) -> List[Tuple[str, Any]]:
        """Discover form tabs"""
        tabs = []
        selectors = [
            "button.item[data-tab]",
            "a.item[data-tab]",
            ".ui.tabular.menu .item"
        ]
        
        for selector in selectors:
            try:
                elements = self.driver.find_elements(By.CSS_SELECTOR, selector)
                for el in elements:
                    if not el.is_displayed():
                        continue
                    text = el.text.strip()
                    if not text:
                        text = el.get_attribute("data-tab") or "tab"
                    tabs.append((text, el))
            except Exception:
                continue
        
        # Deduplicate
        seen = set()
        unique = []
        for text, el in tabs:
            if text not in seen:
                seen.add(text)
                unique.append((text, el))
        
        return unique
    
    def click_tab(self, tab_element) -> bool:
        """Click a tab element"""
        try:
            self._safe_click(tab_element)
            time.sleep(1.5)
            return True
        except Exception:
            return False
    
    def discover_fields(self) -> List[Dict[str, Any]]:
        """Discover fillable fields in the current view"""
        fields = []
        
        # Find the active tab container
        container = self.driver
        try:
            active_tab = self.driver.find_element(
                By.CSS_SELECTOR,
                ".ui.basic.tab.segment.active"
            )
            container = active_tab
        except NoSuchElementException:
            pass
        
        # Find all inputs
        elements = container.find_elements(
            By.CSS_SELECTOR,
            "input, select, textarea"
        )
        
        for el in elements:
            try:
                if not el.is_displayed():
                    continue
                
                # Get field info
                field_info = self._extract_field_info(el)
                if field_info:
                    fields.append(field_info)
                    
            except StaleElementReferenceException:
                continue
        
        return fields
    
    def _extract_field_info(self, element) -> Optional[Dict[str, Any]]:
        """Extract information about a field"""
        try:
            tag = element.tag_name.lower()
            input_type = element.get_attribute("type") or "text"
            
            # Determine field type
            if tag == "textarea":
                field_type = "textarea"
            elif tag == "select":
                field_type = "select"
            elif tag == "input":
                if input_type in ["checkbox", "radio"]:
                    field_type = input_type
                elif input_type == "date":
                    field_type = "date"
                elif input_type == "file":
                    return None  # Skip file uploads for now
                else:
                    field_type = "text"
            else:
                field_type = "text"
            
            # Check for Semantic UI dropdown
            try:
                is_semantic = bool(element.find_element(
                    By.XPATH,
                    "./ancestor::div[contains(@class,'dropdown')]"
                ))
                if is_semantic and field_type == "text":
                    field_type = "semantic_dropdown"
            except NoSuchElementException:
                pass
            
            # Get label/context
            label = self._get_field_label(element)
            name = element.get_attribute("name") or ""
            placeholder = element.get_attribute("placeholder") or ""
            
            context = label
            if placeholder and placeholder != label:
                context = f"{label} | {placeholder}"
            if not context:
                context = name
            
            if not context or len(context) < 2:
                return None
            
            return {
                "element": element,
                "context": context,
                "field_type": field_type,
                "name": name,
                "label": label
            }
            
        except Exception:
            return None
    
    def _get_field_label(self, element) -> str:
        """Get the label for a field"""
        # Try various methods
        methods = [
            lambda: self._label_from_for(element),
            lambda: self._label_from_parent(element),
            lambda: element.get_attribute("aria-label"),
            lambda: element.get_attribute("placeholder"),
            lambda: element.get_attribute("name"),
        ]
        
        for method in methods:
            try:
                label = method()
                if label and len(label.strip()) > 1:
                    return label.strip()
            except Exception:
                continue
        
        return ""
    
    def _label_from_for(self, element) -> Optional[str]:
        """Get label using for attribute"""
        el_id = element.get_attribute("id")
        if el_id:
            try:
                label = self.driver.find_element(
                    By.CSS_SELECTOR,
                    f"label[for='{el_id}']"
                )
                return label.text.strip()
            except NoSuchElementException:
                pass
        return None
    
    def _label_from_parent(self, element) -> Optional[str]:
        """Get label from parent .field container"""
        try:
            result = self.driver.execute_script("""
                const e = arguments[0];
                const field = e.closest('.field');
                if (!field) return '';
                const label = field.querySelector('label');
                return label ? label.textContent.trim() : '';
            """, element)
            return result
        except Exception:
            return None
    
    def fill_current_tab(self) -> int:
        """Fill all fields in the current tab"""
        fields = self.discover_fields()
        self.stats["fields_found"] += len(fields)
        
        filled_count = 0
        for field in fields:
            result = self.form_filler.fill_field(
                self.driver,
                field["element"],
                field["context"],
                field["field_type"]
            )
            
            if result["filled"]:
                filled_count += 1
                self.stats["fields_filled"] += 1
                print(f"   ✓ {field['label'][:30]:30} -> {result['profile_key']}")
            elif result["error"]:
                self.stats["fields_skipped"] += 1
            
            time.sleep(self.config.fill_delay)
        
        return filled_count
    
    # ========================================================================
    # Main Run
    # ========================================================================
    
    def run(self):
        """Run the complete automation flow"""
        try:
            self.start()
            
            # Step 1: Navigate and select program
            self.navigate_to_application()
            program = self.select_program()
            
            # Step 2: Register account
            credentials = self.register_account()
            
            # Step 3: Fill application forms
            print("\n📋 Filling application forms...")
            time.sleep(3)
            self.screenshot("10_application_start")
            
            tabs = self.discover_tabs()
            print(f"   Found {len(tabs)} tabs")
            
            for i, (tab_name, tab_el) in enumerate(tabs):
                print(f"\n📑 Tab {i+1}/{len(tabs)}: {tab_name}")
                
                if self.click_tab(tab_el):
                    self.screenshot(f"tab_{i+1:02d}_{tab_name[:20]}")
                    filled = self.fill_current_tab()
                    print(f"   Filled {filled} fields")
                else:
                    print(f"   ⚠️ Could not open tab")
            
            print("\n✅ Application form filling complete!")
            
        except Exception as e:
            self.log_error(f"Run failed: {e}", "error_fatal")
            print(f"\n❌ Error: {e}")
            raise
            
        finally:
            self.stop()


# ============================================================================
# CLI Entry Point
# ============================================================================

def main():
    """Main entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(description="UNIMIB Automation Bot")
    parser.add_argument("--headless", action="store_true", help="Run in headless mode")
    parser.add_argument("--profile", type=str, help="Path to profile JSON file")
    parser.add_argument("--output", type=str, default="automation_runs", help="Output directory")
    
    args = parser.parse_args()
    
    # Load or generate profile
    if args.profile:
        profile = ApplicantProfile.load(args.profile)
        print(f"📄 Loaded profile: {profile.personal.full_name}")
    else:
        profile = MockProfileGenerator.generate()
        print(f"🎲 Generated mock profile: {profile.personal.full_name}")
    
    # Configure and run bot
    config = BotConfig(
        headless=args.headless,
        output_dir=args.output
    )
    
    bot = UnimibAutomationBot(profile=profile, config=config)
    bot.run()


if __name__ == "__main__":
    main()

