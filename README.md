# BM25 Information Retrieval System

A professional, production-ready Information Retrieval system implementing the BM25/BM25+ ranking algorithm with lemmatization, document length normalization, and comprehensive educational features.

## What's New in v2.0

- ✅ **Lemmatization** - WordNet Lemmatizer for better word matching ("running" → "run")
- ✅ **32 Documents** - Expanded corpus with categories and difficulty levels
- ✅ **BM25+ Variant** - Alternative scoring algorithm option
- ✅ **Score Breakdown** - Step-by-step calculation display
- ✅ **Search Autocomplete** - Real-time suggestions as you type
- ✅ **Pagination** - 5 results per page with navigation
- ✅ **Loading States** - Visual feedback during searches
- ✅ **Docker Support** - One-command deployment with Docker
- ✅ **Swagger Docs** - Auto-generated API documentation

## Project Structure

```
IR_PROJECT/
├── main.py              # FastAPI backend + BM25 implementation
├── requirements.txt     # Python dependencies
├── templates/
│   └── index.html       # Frontend UI
├── Dockerfile          # Container configuration
├── docker-compose.yml  # Docker Compose setup
├── tests/
│   └── test_bm25.py    # Unit tests
└── README.md           # This file
```

## Features

### Core Algorithm
- **BM25 Ranking** - Industry-standard retrieval algorithm
- **BM25+ Variant** - Alternative with +1 constant for better recall
- **Lemmatization** - WordNet Lemmatizer for accurate word matching
- **TF-IDF** - Term frequency and inverse document frequency
- **Document Length Normalization** - Configurable b parameter

### Search Features
- **Real-time Search** - Instant results with parameter adjustment
- **Autocomplete** - Suggestions as you type
- **Pagination** - 5 results per page
- **Parameter Controls** - Adjust k1 and b sliders
- **BM25+ Toggle** - Switch between variants

### Educational Features
- **Score Breakdown** - Show calculation steps for each term
- **Formula Display** - Interactive BM25/BM25+ formulas
- **IDF Values** - Display inverse document frequency
- **Parameter Explanation** - Explain k1 and b effects
- **Document Length** - Show word counts

### UI/UX
- **Modern Design** - Clean, professional interface
- **Responsive** - Works on desktop and mobile
- **Loading Spinner** - Visual feedback during search
- **Chart Visualization** - Score vs document length graph
- **Category Badges** - Programming, AI/ML, Web, etc.

## Installation

### Option 1: Local Installation

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt

# Download NLTK data (automatic on first run)
# Or manually: python -c "import nltk; nltk.download('wordnet'); nltk.download('stopwords')"

# Run the server
uvicorn main:app --host 0.0.0.0 --port 8000
```

### Option 2: Docker

```bash
# Build and run with Docker Compose
docker-compose up --build

# Or build manually
docker build -t bm25-ir-system .
docker run -p 8000:8000 bm25-ir-system
```

## Running the Application

After installation, open your browser to:

- **Main UI**: http://localhost:8000
- **Swagger API Docs**: http://localhost:8000/docs
- **ReDoc Docs**: http://localhost:8000/redoc
- **Health Check**: http://localhost:8000/health

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Home page with search UI |
| POST | `/search` | Search with BM25 |
| GET | `/documents` | Get all documents with metadata |
| GET | `/stats` | Get corpus statistics |
| GET | `/suggestions?q=<query>` | Get search autocomplete suggestions |
| GET | `/health` | Health check endpoint |
| GET | `/docs` | Swagger documentation |

## Search Request Example

```bash
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{
    "query": "python programming",
    "k1": 1.5,
    "b": 0.75,
    "use_bm25plus": false,
    "page": 1,
    "per_page": 5
  }'
```

## BM25 Formula

```
BM25: score = Σ IDF(qi) × (tf × (k1+1)) / (tf + k1 × (1 - b + b × |D|/avgdl))

BM25+: score = Σ IDF(qi) × (tf × (k1+1)) / (tf + k1 × norm) + 1
```

### Parameters
- `k1` - Term frequency saturation (default: 1.5)
- `b` - Length normalization (default: 0.75)
- `tf` - Term frequency in document
- `IDF` - Inverse document frequency
- `|D|` - Document length (word count)
- `avgdl` - Average document length

## Running Tests

```bash
# Run all tests
pytest tests/test_bm25.py -v

# Run specific test class
pytest tests/test_bm25.py::TestBM25Class -v

# Run with coverage
pytest tests/test_bm25.py --cov=main --cov-report=html
```

## Sample Queries to Try

- `python programming`
- `machine learning`
- `artificial intelligence`
- `web development`
- `database systems`
- `cloud computing`
- `mobile development`
- `security`

## Technical Details

- **Framework**: FastAPI
- **NLP**: NLTK (WordNet Lemmatizer, Stopwords)
- **Testing**: pytest, pytest-asyncio
- **Container**: Docker, Docker Compose
- **API Docs**: Swagger/OpenAPI, ReDoc

## License

Created for IR (Information Retrieval) project demonstration.