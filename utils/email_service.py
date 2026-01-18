"""
Email Service
Temporary email generation and verification link extraction
"""
import re
import time
import random
import string
import logging
import requests
from typing import Optional, List, Dict, Any
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)


class CatchmailService:
    """
    Catchmail.io temporary email service integration.
    
    Features:
    - Generate temporary email addresses
    - Check inbox for messages
    - Extract verification/registration links
    - Wait for specific emails with timeout
    """
    
    def __init__(self, api_base_url: str = "https://api.catchmail.io/api/v1/"):
        """
        Initialize the email service.
        
        Args:
            api_base_url: Base URL for the Catchmail API
        """
        self.api_base_url = api_base_url
        self.email: Optional[str] = None
        self.domain = "catchmail.io"
    
    def generate_email(self, prefix: Optional[str] = None) -> str:
        """
        Generate a new temporary email address.
        
        Args:
            prefix: Optional prefix for the email username
            
        Returns:
            Generated email address
        """
        if prefix:
            username = f"{prefix}_{self._random_string(6)}"
        else:
            username = self._random_string(10)
        
        self.email = f"{username}@{self.domain}"
        logger.info(f"Generated email: {self.email}")
        return self.email
    
    def _random_string(self, length: int) -> str:
        """Generate a random alphanumeric string"""
        return ''.join(random.choices(string.ascii_lowercase + string.digits, k=length))
    
    def get_inbox(self) -> List[Dict[str, Any]]:
        """
        Get all messages in the inbox.
        
        Returns:
            List of message dictionaries
        """
        if not self.email:
            logger.warning("No email address set")
            return []
        
        try:
            response = requests.get(
                f"{self.api_base_url}mailbox",
                params={"address": self.email},
                timeout=10
            )
            response.raise_for_status()
            data = response.json()
            return data.get("messages", [])
        except Exception as e:
            logger.error(f"Failed to get inbox: {e}")
            return []
    
    def read_message(self, message_id: str) -> Dict[str, Any]:
        """
        Read a specific message.
        
        Args:
            message_id: ID of the message to read
            
        Returns:
            Message content dictionary
        """
        if not self.email:
            return {}
        
        try:
            response = requests.get(
                f"{self.api_base_url}message/{message_id}",
                params={"mailbox": self.email},
                timeout=10
            )
            response.raise_for_status()
            return response.json()
        except Exception as e:
            logger.error(f"Failed to read message: {e}")
            return {}
    
    def extract_registration_link(self, message_content: Dict[str, Any]) -> Optional[str]:
        """
        Extract registration/verification link from an email.
        
        Args:
            message_content: Message content dictionary
            
        Returns:
            Extracted link or None
        """
        try:
            body_html = message_content.get('body', {}).get('html', '')
            body_text = message_content.get('body', {}).get('text', '')
            
            # Try to find link in HTML
            if body_html:
                soup = BeautifulSoup(body_html, 'html.parser')
                
                # Look for links with relevant keywords
                for link in soup.find_all('a', href=True):
                    href = link['href']
                    keywords = ['register', 'verify', 'token', 'dreamapply', 'confirm', 'activate']
                    if any(kw in href.lower() for kw in keywords):
                        return href.replace('&amp;', '&')
            
            # Fallback: regex search in combined text
            all_text = body_html + ' ' + body_text
            patterns = [
                r'https://[^\s<>"]+dreamapply\.com/[^\s<>"]+',
                r'https://[^\s<>"]+(?:register|verify|token|confirm)[^\s<>"]*',
                r'https://[^\s<>"]+/application/[^\s<>"]*'
            ]
            
            for pattern in patterns:
                matches = re.findall(pattern, all_text, re.IGNORECASE)
                if matches:
                    return matches[0].replace('&amp;', '&')
            
            return None
            
        except Exception as e:
            logger.error(f"Failed to extract link: {e}")
            return None
    
    def wait_for_verification_email(self, 
                                   timeout: int = 120,
                                   check_interval: int = 5,
                                   subject_keywords: List[str] = None) -> Optional[str]:
        """
        Wait for a verification email and extract the link.
        
        Args:
            timeout: Maximum time to wait in seconds
            check_interval: Time between inbox checks
            subject_keywords: Keywords to look for in email subject
            
        Returns:
            Verification link or None if timeout
        """
        if subject_keywords is None:
            subject_keywords = ['dream id', 'register', 'bicocca', 'verify', 'confirm']
        
        logger.info(f"Waiting for verification email (timeout: {timeout}s)...")
        start_time = time.time()
        
        while time.time() - start_time < timeout:
            messages = self.get_inbox()
            
            if messages:
                logger.info(f"Found {len(messages)} message(s)")
                
                for msg in messages:
                    subject = msg.get('subject', '').lower()
                    logger.info(f"  📧 Subject: {msg.get('subject', 'No subject')}")
                    
                    # Check if subject matches keywords
                    if any(kw in subject for kw in subject_keywords):
                        message_id = msg.get('id')
                        if message_id:
                            content = self.read_message(message_id)
                            link = self.extract_registration_link(content)
                            
                            if link:
                                logger.info("✓ Found registration link!")
                                return link
            
            elapsed = int(time.time() - start_time)
            logger.info(f"  Checking... ({elapsed}s)")
            time.sleep(check_interval)
        
        logger.error("Verification email not received within timeout")
        return None
    
    def wait_for_pin_email(self, timeout: int = 60) -> Optional[str]:
        """
        Wait for an email containing a PIN code.
        
        Args:
            timeout: Maximum time to wait
            
        Returns:
            PIN code or None
        """
        logger.info(f"Waiting for PIN email (timeout: {timeout}s)...")
        start_time = time.time()
        
        while time.time() - start_time < timeout:
            messages = self.get_inbox()
            
            for msg in messages:
                message_id = msg.get('id')
                if message_id:
                    content = self.read_message(message_id)
                    
                    # Look for PIN in body
                    body = content.get('body', {})
                    all_text = body.get('html', '') + body.get('text', '')
                    
                    # Look for 4-digit PIN
                    pin_match = re.search(r'\b(\d{4})\b', all_text)
                    if pin_match:
                        pin = pin_match.group(1)
                        logger.info(f"✓ Found PIN: {pin}")
                        return pin
            
            time.sleep(5)
        
        return None

