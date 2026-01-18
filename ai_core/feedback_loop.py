"""
Feedback Loop System
Intelligent error detection, analysis, and recovery for form filling
"""
import logging
import time
from typing import Dict, List, Optional, Any, Callable, Tuple
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime

logger = logging.getLogger(__name__)


class ErrorType(Enum):
    """Types of errors that can occur during form filling"""
    FIELD_NOT_FOUND = "field_not_found"
    VALUE_REJECTED = "value_rejected"
    VALIDATION_ERROR = "validation_error"
    DROPDOWN_NO_MATCH = "dropdown_no_match"
    DATE_FORMAT_ERROR = "date_format_error"
    ELEMENT_NOT_INTERACTABLE = "element_not_interactable"
    TIMEOUT = "timeout"
    STALE_ELEMENT = "stale_element"
    REQUIRED_FIELD_EMPTY = "required_field_empty"
    PAGE_CHANGED = "page_changed"
    UNKNOWN = "unknown"


class ActionStatus(Enum):
    """Status of an action"""
    SUCCESS = "success"
    FAILED = "failed"
    PARTIAL = "partial"
    SKIPPED = "skipped"
    RETRY = "retry"


@dataclass
class ActionResult:
    """Result of a form filling action"""
    field_label: str
    action: str
    status: ActionStatus
    value_used: Any
    error_type: Optional[ErrorType] = None
    error_message: Optional[str] = None
    retry_count: int = 0
    timestamp: datetime = field(default_factory=datetime.now)
    recovery_attempted: bool = False
    recovery_strategy: Optional[str] = None
    
    def to_dict(self) -> Dict:
        return {
            "field_label": self.field_label,
            "action": self.action,
            "status": self.status.value,
            "value_used": str(self.value_used),
            "error_type": self.error_type.value if self.error_type else None,
            "error_message": self.error_message,
            "retry_count": self.retry_count,
            "timestamp": self.timestamp.isoformat(),
            "recovery_attempted": self.recovery_attempted,
            "recovery_strategy": self.recovery_strategy
        }


@dataclass
class SessionStats:
    """Statistics for the current session"""
    total_fields: int = 0
    successful_fills: int = 0
    failed_fills: int = 0
    skipped_fields: int = 0
    recovered_errors: int = 0
    unrecoverable_errors: int = 0
    
    def get_success_rate(self) -> float:
        if self.total_fields == 0:
            return 0.0
        return self.successful_fills / self.total_fields


class FeedbackLoop:
    """
    Intelligent feedback loop system that:
    - Monitors form filling actions
    - Detects and classifies errors
    - Applies recovery strategies
    - Learns from successful recoveries
    - Provides actionable insights
    
    The feedback loop creates a closed-loop system where:
    1. Action is attempted → 2. Result is analyzed → 
    3. Error detected → 4. Recovery attempted → 5. Result logged → (repeat)
    """
    
    # Error detection patterns
    ERROR_PATTERNS = {
        ErrorType.VALIDATION_ERROR: [
            r'invalid', r'required', r'must be', r'please enter',
            r'error', r'incorrect', r'not valid'
        ],
        ErrorType.DATE_FORMAT_ERROR: [
            r'date format', r'invalid date', r'mm/dd/yyyy', r'yyyy-mm-dd'
        ],
        ErrorType.REQUIRED_FIELD_EMPTY: [
            r'required', r'cannot be empty', r'must fill', r'mandatory'
        ]
    }
    
    # Recovery strategies with their success likelihood
    RECOVERY_STRATEGIES = {
        ErrorType.VALUE_REJECTED: [
            ("use_alternative_value", 0.6),
            ("clear_and_refill", 0.5),
            ("use_default_value", 0.4),
        ],
        ErrorType.DATE_FORMAT_ERROR: [
            ("try_alternative_date_format", 0.8),
            ("use_date_picker_ui", 0.7),
            ("type_date_parts_separately", 0.5),
        ],
        ErrorType.DROPDOWN_NO_MATCH: [
            ("fuzzy_match_option", 0.7),
            ("select_first_valid", 0.5),
            ("type_in_search", 0.6),
        ],
        ErrorType.ELEMENT_NOT_INTERACTABLE: [
            ("scroll_into_view", 0.8),
            ("wait_and_retry", 0.7),
            ("js_click", 0.6),
        ],
        ErrorType.REQUIRED_FIELD_EMPTY: [
            ("retry_with_match", 0.6),
            ("use_default_value", 0.5),
            ("manual_intervention", 0.9),
        ]
    }
    
    def __init__(self, max_retries: int = 3, screenshot_on_error: bool = True):
        """
        Initialize the feedback loop.
        
        Args:
            max_retries: Maximum retries per field
            screenshot_on_error: Whether to capture screenshots on errors
        """
        self.max_retries = max_retries
        self.screenshot_on_error = screenshot_on_error
        
        # Action history
        self.action_history: List[ActionResult] = []
        self.error_history: Dict[str, List[ActionResult]] = {}
        
        # Session stats
        self.stats = SessionStats()
        
        # Recovery success tracking for learning
        self.recovery_success: Dict[str, Dict[str, int]] = {}
        
        # Callbacks
        self.on_error_callback: Optional[Callable] = None
        self.on_success_callback: Optional[Callable] = None
        self.screenshot_callback: Optional[Callable] = None
    
    def set_callbacks(self, 
                     on_error: Optional[Callable] = None,
                     on_success: Optional[Callable] = None,
                     screenshot: Optional[Callable] = None):
        """Set callback functions for events"""
        self.on_error_callback = on_error
        self.on_success_callback = on_success
        self.screenshot_callback = screenshot
    
    def record_action(self, 
                     field_label: str,
                     action: str,
                     value: Any,
                     success: bool,
                     error_message: Optional[str] = None) -> ActionResult:
        """
        Record the result of a form filling action.
        
        Args:
            field_label: Label of the field
            action: Type of action (fill, select, check, etc.)
            value: Value that was used
            success: Whether the action succeeded
            error_message: Error message if failed
            
        Returns:
            ActionResult object
        """
        self.stats.total_fields += 1
        
        if success:
            result = ActionResult(
                field_label=field_label,
                action=action,
                status=ActionStatus.SUCCESS,
                value_used=value
            )
            self.stats.successful_fills += 1
            
            if self.on_success_callback:
                self.on_success_callback(result)
        else:
            error_type = self._classify_error(error_message)
            result = ActionResult(
                field_label=field_label,
                action=action,
                status=ActionStatus.FAILED,
                value_used=value,
                error_type=error_type,
                error_message=error_message
            )
            self.stats.failed_fills += 1
            
            # Track errors by field
            if field_label not in self.error_history:
                self.error_history[field_label] = []
            self.error_history[field_label].append(result)
            
            if self.on_error_callback:
                self.on_error_callback(result)
        
        self.action_history.append(result)
        return result
    
    def _classify_error(self, error_message: Optional[str]) -> ErrorType:
        """Classify an error based on its message"""
        if not error_message:
            return ErrorType.UNKNOWN
        
        error_lower = error_message.lower()
        
        # Check specific patterns
        if 'not found' in error_lower or 'no such element' in error_lower:
            return ErrorType.FIELD_NOT_FOUND
        
        if 'stale' in error_lower:
            return ErrorType.STALE_ELEMENT
        
        if 'timeout' in error_lower:
            return ErrorType.TIMEOUT
        
        if 'not interactable' in error_lower or 'cannot interact' in error_lower:
            return ErrorType.ELEMENT_NOT_INTERACTABLE
        
        # Check regex patterns
        import re
        for error_type, patterns in self.ERROR_PATTERNS.items():
            for pattern in patterns:
                if re.search(pattern, error_lower):
                    return error_type
        
        return ErrorType.UNKNOWN
    
    def get_recovery_strategies(self, error_type: ErrorType, 
                               field_context: Optional[Dict] = None) -> List[Tuple[str, float]]:
        """
        Get recommended recovery strategies for an error type.
        
        Args:
            error_type: Type of error
            field_context: Optional field context for personalized strategies
            
        Returns:
            List of (strategy_name, likelihood) tuples sorted by likelihood
        """
        strategies = self.RECOVERY_STRATEGIES.get(error_type, [])
        
        # Adjust based on historical success
        adjusted = []
        for strategy, base_likelihood in strategies:
            # Check if we have historical data
            key = f"{error_type.value}:{strategy}"
            if key in self.recovery_success:
                history = self.recovery_success[key]
                total = history.get('total', 0)
                success = history.get('success', 0)
                if total > 0:
                    # Weighted average of base and historical
                    historical_rate = success / total
                    adjusted_likelihood = (base_likelihood + historical_rate) / 2
                    adjusted.append((strategy, adjusted_likelihood))
                    continue
            
            adjusted.append((strategy, base_likelihood))
        
        # Sort by likelihood
        return sorted(adjusted, key=lambda x: x[1], reverse=True)
    
    def attempt_recovery(self, 
                        result: ActionResult,
                        recovery_func: Callable[[str, Any], bool],
                        alternative_values: List[Any] = None) -> ActionResult:
        """
        Attempt to recover from a failed action.
        
        Args:
            result: The failed ActionResult
            recovery_func: Function to call for recovery (takes strategy name and optional value)
            alternative_values: Optional list of alternative values to try
            
        Returns:
            Updated ActionResult
        """
        if result.retry_count >= self.max_retries:
            logger.warning(f"Max retries reached for {result.field_label}")
            self.stats.unrecoverable_errors += 1
            return result
        
        result.retry_count += 1
        result.recovery_attempted = True
        
        # Get recovery strategies
        strategies = self.get_recovery_strategies(result.error_type or ErrorType.UNKNOWN)
        
        for strategy_name, likelihood in strategies:
            logger.info(f"Attempting recovery: {strategy_name} ({likelihood:.0%} likely)")
            result.recovery_strategy = strategy_name
            
            try:
                # Try the strategy
                if strategy_name == "use_alternative_value" and alternative_values:
                    for alt_value in alternative_values:
                        if recovery_func(strategy_name, alt_value):
                            self._record_recovery_success(result.error_type, strategy_name, True)
                            result.status = ActionStatus.SUCCESS
                            result.value_used = alt_value
                            self.stats.recovered_errors += 1
                            return result
                else:
                    if recovery_func(strategy_name, result.value_used):
                        self._record_recovery_success(result.error_type, strategy_name, True)
                        result.status = ActionStatus.SUCCESS
                        self.stats.recovered_errors += 1
                        return result
                
                self._record_recovery_success(result.error_type, strategy_name, False)
                
            except Exception as e:
                logger.error(f"Recovery strategy {strategy_name} failed: {e}")
                self._record_recovery_success(result.error_type, strategy_name, False)
        
        # All strategies failed
        self.stats.unrecoverable_errors += 1
        return result
    
    def _record_recovery_success(self, error_type: Optional[ErrorType], 
                                strategy: str, success: bool):
        """Record the success/failure of a recovery strategy for learning"""
        if not error_type:
            return
        
        key = f"{error_type.value}:{strategy}"
        if key not in self.recovery_success:
            self.recovery_success[key] = {'total': 0, 'success': 0}
        
        self.recovery_success[key]['total'] += 1
        if success:
            self.recovery_success[key]['success'] += 1
    
    def analyze_validation_errors(self, page_html: str) -> List[Dict[str, str]]:
        """
        Analyze the page for validation errors.
        
        Args:
            page_html: HTML content of the page
            
        Returns:
            List of {field, error_message} dictionaries
        """
        import re
        from bs4 import BeautifulSoup
        
        errors = []
        
        try:
            soup = BeautifulSoup(page_html, 'html.parser')
            
            # Find fields with error class
            error_containers = soup.select('.field.error, .form-group.has-error, .error')
            
            for container in error_containers:
                # Get field label
                label = container.select_one('label')
                label_text = label.get_text(strip=True) if label else ''
                
                # Get error message
                error_msg = container.select_one('.error-message, .help-block, .ui.error.message')
                error_text = error_msg.get_text(strip=True) if error_msg else 'Validation error'
                
                if label_text or error_text:
                    errors.append({
                        'field': label_text,
                        'error_message': error_text
                    })
            
            # Also look for general error messages
            general_errors = soup.select('.ui.error.message, .alert-danger, .validation-summary-errors')
            for error in general_errors:
                error_text = error.get_text(strip=True)
                if error_text and not any(e['error_message'] == error_text for e in errors):
                    errors.append({
                        'field': 'general',
                        'error_message': error_text
                    })
            
        except Exception as e:
            logger.error(f"Error analyzing validation errors: {e}")
        
        return errors
    
    def should_continue(self) -> Tuple[bool, str]:
        """
        Determine if the form filling should continue based on current state.
        
        Returns:
            (should_continue, reason) tuple
        """
        # Check error rate
        if self.stats.total_fields > 5:
            error_rate = self.stats.failed_fills / self.stats.total_fields
            if error_rate > 0.7:
                return False, f"High error rate: {error_rate:.0%}"
        
        # Check unrecoverable errors
        if self.stats.unrecoverable_errors > 5:
            return False, f"Too many unrecoverable errors: {self.stats.unrecoverable_errors}"
        
        return True, "OK"
    
    def get_session_report(self) -> Dict[str, Any]:
        """Generate a detailed session report"""
        report = {
            "summary": {
                "total_fields": self.stats.total_fields,
                "successful": self.stats.successful_fills,
                "failed": self.stats.failed_fills,
                "skipped": self.stats.skipped_fields,
                "recovered": self.stats.recovered_errors,
                "unrecoverable": self.stats.unrecoverable_errors,
                "success_rate": f"{self.stats.get_success_rate():.1%}"
            },
            "errors_by_type": {},
            "problematic_fields": [],
            "recovery_stats": self.recovery_success,
            "action_history": [a.to_dict() for a in self.action_history[-50:]]  # Last 50 actions
        }
        
        # Group errors by type
        for result in self.action_history:
            if result.error_type:
                error_type = result.error_type.value
                if error_type not in report["errors_by_type"]:
                    report["errors_by_type"][error_type] = 0
                report["errors_by_type"][error_type] += 1
        
        # Find most problematic fields
        for field, errors in self.error_history.items():
            if len(errors) > 1:
                report["problematic_fields"].append({
                    "field": field,
                    "error_count": len(errors),
                    "error_types": list(set(e.error_type.value for e in errors if e.error_type))
                })
        
        return report
    
    def get_recommendations(self) -> List[str]:
        """Generate actionable recommendations based on the session"""
        recommendations = []
        
        # Check for common patterns
        if self.stats.failed_fills > 0:
            error_types = {}
            for result in self.action_history:
                if result.error_type:
                    et = result.error_type.value
                    error_types[et] = error_types.get(et, 0) + 1
            
            # Most common error
            if error_types:
                most_common = max(error_types.items(), key=lambda x: x[1])
                if most_common[1] >= 3:
                    recommendations.append(
                        f"⚠️ Frequent error: {most_common[0]} ({most_common[1]} occurrences). "
                        f"Consider updating the {most_common[0].replace('_', ' ')} handling logic."
                    )
        
        # Check for field-specific issues
        for field, errors in self.error_history.items():
            if len(errors) >= self.max_retries:
                recommendations.append(
                    f"🔴 Field '{field}' failed all {self.max_retries} attempts. "
                    f"Manual review required."
                )
        
        # Check recovery effectiveness
        for key, stats in self.recovery_success.items():
            if stats['total'] >= 3:
                rate = stats['success'] / stats['total']
                error_type, strategy = key.split(':')
                if rate < 0.3:
                    recommendations.append(
                        f"📉 Strategy '{strategy}' for {error_type} has low success rate "
                        f"({rate:.0%}). Consider alternative approaches."
                    )
                elif rate > 0.8:
                    recommendations.append(
                        f"📈 Strategy '{strategy}' for {error_type} works well ({rate:.0%}). "
                        f"Prioritize this in recovery attempts."
                    )
        
        if not recommendations:
            recommendations.append("✅ Session completed with no significant issues detected.")
        
        return recommendations
    
    def reset(self):
        """Reset the feedback loop for a new session"""
        self.action_history = []
        self.error_history = {}
        self.stats = SessionStats()
        # Keep recovery_success for learning across sessions

