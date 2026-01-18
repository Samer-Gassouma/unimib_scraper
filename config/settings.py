"""
Configuration settings for the UNIMIB AI Bot
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional
import os

@dataclass
class AIConfig:
    """AI-related configuration"""
    model_name: str = "all-MiniLM-L6-v2"  # Sentence transformer model
    similarity_threshold: float = 0.45  # Minimum confidence for field matching
    context_boost: float = 0.15  # Boost for same-section matches
    use_llm_fallback: bool = True  # Use LLM for complex reasoning
    llm_model: str = "gpt-4"  # LLM model (if using OpenAI)
    max_retries: int = 3  # Max retries for error recovery


@dataclass 
class ScraperConfig:
    """Scraper-related configuration"""
    headless: bool = False
    timeout: int = 20
    implicit_wait: int = 10
    page_load_timeout: int = 30
    screenshot_on_error: bool = True
    base_url: str = "https://apply.unimib.it/courses/search/id/323240-r0qnqj"


@dataclass
class EmailConfig:
    """Email service configuration"""
    service: str = "catchmail"  # catchmail or other temp email services
    api_base_url: str = "https://api.catchmail.io/api/v1/"
    email_wait_timeout: int = 120
    check_interval: int = 5


@dataclass
class FeedbackConfig:
    """Feedback loop configuration"""
    max_error_retries: int = 3
    validation_timeout: float = 2.0
    screenshot_errors: bool = True
    log_all_actions: bool = True
    error_recovery_strategies: List[str] = field(default_factory=lambda: [
        "retry_with_alternative_value",
        "clear_and_refill", 
        "use_default_value",
        "skip_optional_field",
        "escalate_to_llm"
    ])


@dataclass
class Config:
    """Main configuration container"""
    ai: AIConfig = field(default_factory=AIConfig)
    scraper: ScraperConfig = field(default_factory=ScraperConfig)
    email: EmailConfig = field(default_factory=EmailConfig)
    feedback: FeedbackConfig = field(default_factory=FeedbackConfig)
    
    # Paths
    data_dir: str = "data"
    logs_dir: str = "logs"
    screenshots_dir: str = "screenshots"
    
    def __post_init__(self):
        """Create directories if they don't exist"""
        for dir_path in [self.data_dir, self.logs_dir, self.screenshots_dir]:
            os.makedirs(dir_path, exist_ok=True)


# Global config instance
config = Config()

