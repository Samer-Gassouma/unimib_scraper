# UNIMIB AI Registration Bot

An intelligent automated university registration bot for the University of Milano-Bicocca (UNIMIB). The bot uses a neural network to understand form fields and automatically fill them with applicant data.

## Features

- 🧠 **Neural Network Form Understanding**: Uses SentenceTransformers + PyTorch to semantically match form fields to profile data
- 📝 **Smart Form Filling**: Handles text inputs, dropdowns, date pickers, and Semantic UI components
- 📧 **Automatic Email Verification**: Integrates with Catchmail.io for temporary email generation
- 🔄 **Error Recovery**: Built-in retry logic and error handling for Selenium operations
- 📊 **Progress Tracking**: Logs all actions and saves screenshots for debugging

## Project Structure

```
unimib_ai_bot/
├── automation_bot.py      # Main bot - runs the complete registration flow
├── main.py                # CLI entry point
├── requirements.txt       # Python dependencies
│
├── ai_core/               # AI components
│   ├── field_analyzer.py  # Semantic field matching
│   ├── context_engine.py  # Form context understanding
│   └── feedback_loop.py   # Error learning & recovery
│
├── neural_network/        # Neural network for field classification
│   ├── model.py           # FieldClassifierNN architecture
│   ├── predictor.py       # Inference & value lookup
│   ├── trainer.py         # Training loop
│   ├── dataset.py         # PyTorch dataset
│   ├── labels.py          # Profile key definitions (119 classes)
│   └── data_collector.py  # Synthetic data generation
│
├── scraper/               # Selenium automation
│   ├── browser.py         # Browser management
│   ├── element_detector.py# Dynamic element discovery
│   └── form_handler.py    # Form filling logic
│
├── data/                  # Data models
│   └── applicant_profile.py  # ApplicantProfile dataclass
│
├── utils/                 # Utilities
│   ├── email_service.py   # Catchmail.io integration
│   └── logger.py          # Logging setup
│
├── config/                # Configuration
│   └── settings.py        # Bot settings
│
└── models/                # Trained NN models (not in git - download separately)
    └── field_classifier_latest.pt
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/unimib-ai-bot.git
cd unimib-ai-bot
```

### 2. Create virtual environment

```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the trained model

The neural network model (~600KB) is not included in git. Download it from the releases page or train your own:

```bash
# Option A: Download pre-trained model
mkdir -p models
# Download field_classifier_latest.pt to models/

# Option B: Train your own model
python main.py --mode train-nn
```

## Usage

### Run the full automation

```bash
# With generated mock profile
python automation_bot.py

# With custom profile JSON
python automation_bot.py --profile path/to/profile.json

# Headless mode (no browser window)
python automation_bot.py --headless
```

### Test the neural network

```bash
python main.py --mode test-nn
```

### Train the neural network

```bash
# Generate synthetic training data and train
python main.py --mode train-nn
```

## How It Works

### 1. Neural Network Field Matching

The bot uses a neural network to understand what data belongs in each form field:

```
Input: "First name" (form field label)
  ↓
SentenceTransformer → Embedding (384 dimensions)
  ↓
FieldClassifierNN → Classification (119 profile keys)
  ↓
Output: "personal.first_name" (98% confidence)
```

### 2. Smart Form Filling

Once the NN identifies the field, the bot:
1. Looks up the value in the applicant profile
2. Determines the field type (text, dropdown, date, etc.)
3. Fills using the appropriate method with error recovery

### 3. Registration Flow

```
Navigate to UNIMIB → Select Program → Register Account
  → Verify Email → Fill Initial Profile → Fill All Tabs → Submit
```

## Applicant Profile

The bot uses a structured profile with the following sections:

- **personal**: name, gender, date of birth, nationality
- **passport**: passport number, issue/expiry dates
- **contact**: email, phone, address
- **education**: high school, university, grades
- **home_university**: sending institution details
- **languages**: native language, English/Italian levels
- **study_program**: program preferences
- **employment**: work history
- **visa**: visa requirements
- **additional**: emergency contacts, special needs

### Profile JSON Example

```json
{
  "personal": {
    "first_name": "Ahmed",
    "last_name": "Ben Ali",
    "gender": "Male",
    "date_of_birth": "2000-05-15",
    "nationality": "Tunisian"
  },
  "contact": {
    "phone_country_code": "+216",
    "phone_number": "51234567",
    "current_address_city": "Tunis"
  },
  "education": {
    "university_name": "University of Tunis",
    "university_degree": "Bachelor's Degree"
  }
}
```

## Configuration

Edit `config/settings.py` for customization:

```python
BASE_URL = "https://apply.unimib.it/..."
TIMEOUT = 30
HEADLESS = False
```

## Troubleshooting

### "No available programs found"
- The university may have closed applications
- Try a different application period

### "Verification email not received"
- Check the catchmail.io service status
- Increase timeout in settings

### "Element not interactable"
- The page layout may have changed
- Check screenshots in `automation_runs/` folder

## Development

### Adding new profile fields

1. Add the field to `data/applicant_profile.py`
2. Add the label to `neural_network/labels.py`
3. Add training samples to `neural_network/data_collector.py`
4. Retrain: `python main.py --mode train-nn`

### Extending form handlers

Edit `scraper/form_handler.py` to add new field type handlers.

## License

MIT License - see LICENSE file

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## Disclaimer

This bot is for educational purposes only. Use responsibly and in accordance with the university's terms of service.
